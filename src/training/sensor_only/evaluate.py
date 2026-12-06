
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)

from torch.utils.data import DataLoader, TensorDataset

from src.training.sensor_only.model import SensorOnlyModel


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "datasets" / "training" / "sensor_only"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
RESULTS_DIR = DATA_DIR / "results"

DATASET_PATH = DATA_DIR / "sensor_dataset.npz"
SPLITS_PATH = DATA_DIR / "sensor_splits.npz"
PREPROCESSING_PATH = DATA_DIR / "sensor_preprocessing.npz"

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

BATCH_SIZE = 64
SEEDS = [42, 52, 62]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATA LOADING AND MISSING VALUE HANDLING
# ============================================================

def load_test_data():

    print("\n========== LOADING TEST DATA ==========")

    for path in [DATASET_PATH, SPLITS_PATH, PREPROCESSING_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    # Load prepared dataset
    with np.load(DATASET_PATH, allow_pickle=True) as dataset:

        required_keys = {
            "X",
            "y",
            "missing_mask",
            "target_timestamps",
        }

        missing_keys = required_keys.difference(dataset.files)

        if missing_keys:
            raise KeyError(
                f"Missing dataset keys: {sorted(missing_keys)}"
            )

        X = dataset["X"].astype(np.float32)
        y = dataset["y"].astype(np.int64)
        missing_mask = dataset["missing_mask"].astype(bool)
        timestamps = dataset["target_timestamps"]

    # Load chronological split indices
    with np.load(SPLITS_PATH, allow_pickle=False) as splits:

        if "test_indices" not in splits.files:
            raise KeyError("test_indices not found.")

        test_indices = splits["test_indices"]

    # Extract Test partition
    X_test = X[test_indices].copy()
    y_test = y[test_indices].copy()
    mask_test = missing_mask[test_indices].copy()
    timestamps_test = timestamps[test_indices]

    # Load preprocessing statistics fitted on Train
    with np.load(PREPROCESSING_PATH, allow_pickle=False) as preprocessing:

        required_preprocessing = {"medians", "means", "scales"}

        missing_preprocessing = (
            required_preprocessing.difference(preprocessing.files)
        )

        if missing_preprocessing:
            raise KeyError(
                f"Missing preprocessing keys: {sorted(missing_preprocessing)}"
            )

        medians = preprocessing["medians"].astype(np.float32)

    if medians.shape != (X_test.shape[2],):
        raise ValueError(
            f"Median shape {medians.shape} does not match "
            f"feature count {X_test.shape[2]}"
        )

    # Count missing and non-finite values before treatment
    original_nan_count = int(np.isnan(X_test).sum())
    original_inf_count = int(np.isinf(X_test).sum())

    print("NaN values before treatment:", original_nan_count)
    print("Infinite values before treatment:", original_inf_count)

    # Replace all non-finite values with NaN temporarily
    X_test[~np.isfinite(X_test)] = np.nan

    # Broadcast training medians over samples and timesteps
    median_values = np.broadcast_to(
        medians.reshape(1, 1, -1),
        X_test.shape,
    )

    # Replace missing values using training medians
    X_test = np.where(
        ~np.isfinite(X_test),
        median_values,
        X_test,
    )

    # Keep the original missing mask unchanged
    if not np.isfinite(X_test).all():
        raise ValueError(
            "Non-finite values remain after median imputation."
        )

    print("NaN values after treatment:", int(np.isnan(X_test).sum()))
    print("Missing mask preserved:", mask_test.shape)

    # Validate labels
    if not np.isin(y_test, [0, 1]).all():
        raise ValueError("Unexpected target values.")

    # Convert to tensors
    X_test = torch.from_numpy(
        X_test.astype(np.float32)
    )

    y_test = torch.from_numpy(
        y_test.astype(np.float32)
    )

    mask_test = torch.from_numpy(
        mask_test.astype(bool)
    )

    print("\nTest samples:", len(X_test))
    print("X_test shape:", tuple(X_test.shape))
    print("Mask shape:", tuple(mask_test.shape))
    print("y_test shape:", tuple(y_test.shape))

    print("NORMAL:", int((y_test == 0).sum()))
    print("NON_NORMAL:", int((y_test == 1).sum()))

    print(
        "Missing positions:",
        int(mask_test.sum().item()),
    )
    timestamps_parsed = pd.to_datetime(
    timestamps_test,
    format="ISO8601",
    errors="raise",
    )

    print(
    "Target period:",
    timestamps_parsed.min(),
    "to",
    timestamps_parsed.max(),
    )


    return X_test, mask_test, y_test, timestamps_test


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_model(seed):

    print(f"\nLoading checkpoint for seed {seed}...")

    checkpoint_path = (
        CHECKPOINT_DIR / f"sensor_only_seed_{seed}_best.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    if "model_state_dict" not in checkpoint:
        raise KeyError("model_state_dict missing from checkpoint.")

    # Model constructor expects 60 original features.
    # The encoder concatenates X and missing_mask internally.
    model = SensorOnlyModel(
        input_features=60,
        hidden_size=64,
        num_layers=2,
        dropout=0.30,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    print("Checkpoint loaded successfully.")
    print(
        "Best validation PR-AUC:",
        checkpoint.get("best_validation_pr_auc"),
    )

    return model, checkpoint


# ============================================================
# PREDICTION
# ============================================================

def predict(model, X_test, mask_test):

    dataset = TensorDataset(
        X_test,
        mask_test,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    probabilities = []

    model.eval()

    with torch.no_grad():

        for batch_X, batch_mask in loader:

            batch_X = batch_X.to(DEVICE)
            batch_mask = batch_mask.to(DEVICE)

            logits = model(
                batch_X,
                batch_mask,
            )

            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if len(probabilities) != len(X_test):
        raise RuntimeError(
            "Prediction count does not match Test sample count."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction probabilities.")

    return probabilities


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    y_true = np.asarray(y_true, dtype=np.int64)

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }

    return metrics, predictions, matrix


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("SENSOR-ONLY TEST EVALUATION")
    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    X_test, mask_test, y_test, timestamps_test = load_test_data()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mlflow.set_tracking_uri(MLFLOW_URI)

    experiment = mlflow.get_experiment_by_name(
        "predictive-maintenance-sensor-only"
    )

    if experiment is None:
        raise RuntimeError(
            "Sensor-only MLflow experiment not found."
        )

    all_results = []

    for seed in SEEDS:

        print("\n" + "=" * 60)
        print(f"EVALUATING SEED: {seed}")
        print("=" * 60)

        model, checkpoint = load_model(seed)

        # Use checkpoint threshold when available
        threshold = float(
            checkpoint.get("threshold", 0.5)
        )

        if not 0 <= threshold <= 1:
            raise ValueError(
                f"Invalid checkpoint threshold: {threshold}"
            )

        probabilities = predict(
            model,
            X_test,
            mask_test,
        )

        metrics, predictions, matrix = calculate_metrics(
            y_test.numpy(),
            probabilities,
            threshold,
        )

        print("\nTEST METRICS")

        for name, value in metrics.items():
            print(f"{name}: {value}")

        print("\nClassification report:")

        print(
            classification_report(
                y_test.numpy(),
                predictions,
                labels=[0, 1],
                target_names=["NORMAL", "NON_NORMAL"],
                zero_division=0,
            )
        )

        print("\nConfusion matrix:")
        print(matrix)

        # Save individual predictions
        prediction_path = (
            RESULTS_DIR /
            f"sensor_test_predictions_seed_{seed}.csv"
        )

        pd.DataFrame({
            "target_timestamp": timestamps_test,
            "y_true": y_test.numpy(),
            "probability_non_normal": probabilities,
            "y_pred": predictions,
        }).to_csv(
            prediction_path,
            index=False,
        )

        result = {
            "seed": seed,
            "checkpoint_epoch": int(
                checkpoint.get("epoch", -1)
            ),
            "best_validation_pr_auc": float(
                checkpoint.get("best_validation_pr_auc", 0.0)
            ),
            **metrics,
        }

        all_results.append(result)

        # Separate MLflow evaluation run
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=f"sensor_bilstm_test_evaluation_seed_{seed}",
        ):

            mlflow.set_tag("run_type", "test_evaluation")
            mlflow.set_tag("model", "SensorOnly_BiLSTM")
            mlflow.set_tag("seed", str(seed))
            mlflow.set_tag(
                "test_partition",
                "2026-08-01_to_2026-09-30",
            )

            mlflow.log_params({
                "threshold": threshold,
                "test_samples": len(y_test),
                "batch_size": BATCH_SIZE,
                "checkpoint_epoch": int(
                    checkpoint.get("epoch", -1)
                ),
                "imputation": "training_medians",
            })

            mlflow.log_metrics({
                key: value
                for key, value in metrics.items()
                if key not in {
                    "tn",
                    "fp",
                    "fn",
                    "tp",
                    "threshold",
                }
            })

            mlflow.log_metrics({
                "confusion_tn": metrics["tn"],
                "confusion_fp": metrics["fp"],
                "confusion_fn": metrics["fn"],
                "confusion_tp": metrics["tp"],
            })

            mlflow.log_artifact(
                str(prediction_path)
            )

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    results_df = pd.DataFrame(all_results)

    results_csv = (
        RESULTS_DIR / "sensor_only_test_results.csv"
    )

    results_df.to_csv(
        results_csv,
        index=False,
    )

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "pr_auc",
        "roc_auc",
    ]

    summary = {
        "model": "Sensor-Only BiLSTM",
        "evaluation_partition": "TEST",
        "test_samples": len(y_test),
        "normal_samples": int((y_test == 0).sum()),
        "non_normal_samples": int((y_test == 1).sum()),
        "seeds": SEEDS,
        "metrics": {},
    }

    for metric in metric_columns:

        summary["metrics"][metric] = {
            "mean": float(results_df[metric].mean()),
            "std": float(results_df[metric].std(ddof=1)),
        }

    summary_path = (
        RESULTS_DIR / "sensor_only_test_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("AGGREGATE TEST RESULTS")
    print("=" * 60)

    for metric, values in summary["metrics"].items():

        print(
            f"{metric}: "
            f"{values['mean']:.4f} "
            f"+/- {values['std']:.4f}"
        )

    print("\nResults saved:")
    print(results_csv)
    print(summary_path)

    print("\nTEST EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
