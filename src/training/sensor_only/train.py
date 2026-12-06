
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score
)

from src.common.config_loader import get_path
from src.training.sensor_only.dataset import create_dataloaders
from src.training.sensor_only.model import (
    SensorOnlyModel,
    count_parameters
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"
# ============================================================
# CONFIGURATION
# ============================================================

SEEDS = [42, 52, 62]

EPOCHS = 100
PATIENCE = 12

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

DROPOUT = 0.30

THRESHOLD = 0.2

MODEL_NAME = "sensor_only_bilstm"

ENABLE_MLFLOW = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

def prepare_output_directories():

    output_dir = Path(
        get_path("paths.training.sensor_only")
    )

    checkpoints_dir = output_dir / "checkpoints"
    results_dir = output_dir / "results"

    checkpoints_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return (
        output_dir,
        checkpoints_dir,
        results_dir
    )


# ============================================================
# CLASS WEIGHT
# ============================================================

def calculate_positive_weight(train_loader):

    labels = train_loader.dataset.y.cpu().numpy()

    positive_count = int(
        np.sum(labels == 1)
    )

    negative_count = int(
        np.sum(labels == 0)
    )

    if positive_count == 0:
        raise ValueError(
            "Training partition has no NON_NORMAL samples."
        )

    positive_weight = (
        negative_count / positive_count
    )

    print("\n========== CLASS DISTRIBUTION ==========")

    print(f"NORMAL: {negative_count:,}")
    print(f"NON_NORMAL: {positive_count:,}")

    print(
        f"Positive class weight: {positive_weight:.4f}"
    )

    return torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=DEVICE
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for X, missing_mask, y in loader:

        X = X.to(
            DEVICE,
            non_blocking=True
        )

        missing_mask = missing_mask.to(
            DEVICE,
            non_blocking=True
        )

        y = y.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            X,
            missing_mask
        )

        loss = criterion(
            logits,
            y
        )

        loss.backward()

        # Prevent excessively large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        batch_size = len(y)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / total_samples


# ============================================================
# VALIDATION
# ============================================================

def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_probabilities = []

    with torch.no_grad():

        for X, missing_mask, y in loader:

            X = X.to(
                DEVICE,
                non_blocking=True
            )

            missing_mask = missing_mask.to(
                DEVICE,
                non_blocking=True
            )

            y = y.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(
                X,
                missing_mask
            )

            loss = criterion(
                logits,
                y
            )

            probabilities = torch.sigmoid(
                logits
            )

            batch_size = len(y)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            all_targets.extend(
                y.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    y_true = np.asarray(
        all_targets,
        dtype=np.int64
    )

    y_prob = np.asarray(
        all_probabilities,
        dtype=np.float64
    )

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "Validation must contain both target classes."
        )

    y_pred = (
        y_prob >= THRESHOLD
    ).astype(np.int64)

    metrics = {

        "loss": total_loss / total_samples,

        "pr_auc": float(
            average_precision_score(
                y_true,
                y_prob
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                y_prob
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred
            )
        )
    }

    return metrics


# ============================================================
# MLFLOW
# ============================================================


def start_mlflow_run(seed):

    if not ENABLE_MLFLOW:
        return None, None

    try:
        import mlflow

        # SQLite tracking database
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        print(
            f"MLflow Tracking URI: {mlflow.get_tracking_uri()}"
        )

        mlflow.set_experiment(
            "predictive-maintenance-sensor-only"
        )

        run = mlflow.start_run(
            run_name=f"sensor_bilstm_seed_{seed}"
        )

        mlflow.log_params({
            "model": MODEL_NAME,
            "seed": seed,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": 64,
            "hidden_size": 64,
            "num_layers": 2,
            "bidirectional": True,
            "dropout": DROPOUT,
            "threshold": THRESHOLD,
            "device": str(DEVICE),
            "loss": "BCEWithLogitsLoss",
            "optimizer": "AdamW",
            "selection_metric": "validation_pr_auc"
        })

        return mlflow, run

    except Exception as error:

        print(f"\nMLflow unavailable: {error}")
        print("Training will continue without MLflow.")

        return None, None


# ============================================================
# TRAIN ONE SEED
# ============================================================

def train_one_seed(
    seed,
    train_loader,
    validation_loader,
    checkpoints_dir,
    results_dir
):

    print("\n")
    print("=" * 60)
    print(f"TRAINING SEED: {seed}")
    print("=" * 60)

    set_seed(seed)

    model = SensorOnlyModel(
        dropout=DROPOUT
    ).to(DEVICE)

    print(
        f"\nTrainable parameters: "
        f"{count_parameters(model):,}"
    )

    positive_weight = calculate_positive_weight(
        train_loader
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4
    )

    mlflow, mlflow_run = start_mlflow_run(seed)

    best_pr_auc = -1.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    checkpoint_path = (
        checkpoints_dir
        / f"sensor_only_seed_{seed}_best.pt"
    )

    for epoch in range(1, EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        validation_metrics = evaluate(
            model,
            validation_loader,
            criterion
        )

        validation_pr_auc = (
            validation_metrics["pr_auc"]
        )

        scheduler.step(
            validation_pr_auc
        )

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_record = {

            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_metrics["loss"],
            "validation_pr_auc": validation_pr_auc,
            "validation_roc_auc": validation_metrics["roc_auc"],
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_f1": validation_metrics["f1"],
            "validation_accuracy": validation_metrics["accuracy"],
            "learning_rate": current_lr
        }

        history.append(
            epoch_record
        )

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {validation_metrics['loss']:.4f} | "
            f"Val PR-AUC: {validation_pr_auc:.4f} | "
            f"Val F1: {validation_metrics['f1']:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # ----------------------------------------------------
        # MLflow metrics
        # ----------------------------------------------------

        if mlflow is not None:

            mlflow.log_metrics({

                "train_loss": train_loss,
                "validation_loss": validation_metrics["loss"],
                "validation_pr_auc": validation_pr_auc,
                "validation_roc_auc": validation_metrics["roc_auc"],
                "validation_precision": validation_metrics["precision"],
                "validation_recall": validation_metrics["recall"],
                "validation_f1": validation_metrics["f1"],
                "validation_accuracy": validation_metrics["accuracy"],
                "learning_rate": current_lr

            }, step=epoch)

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if validation_pr_auc > best_pr_auc + 1e-6:

            best_pr_auc = validation_pr_auc
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save({

                "model_state_dict": model.state_dict(),

                "seed": seed,

                "epoch": epoch,

                "best_validation_pr_auc": best_pr_auc,

                "model_config": {
                    "input_features": 60,
                    "hidden_size": 64,
                    "num_layers": 2,
                    "dropout": DROPOUT,
                    "bidirectional": True
                },

                "threshold": THRESHOLD

            }, checkpoint_path)

            print(
                "  -> Best model checkpoint saved."
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_path = (
        results_dir
        / f"sensor_only_seed_{seed}_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # --------------------------------------------------------
    # Save seed summary
    # --------------------------------------------------------

    summary = {

        "model": MODEL_NAME,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_pr_auc": best_pr_auc,
        "epochs_completed": len(history),
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "device": str(DEVICE),
        "trainable_parameters": count_parameters(model)

    }

    summary_path = (
        results_dir
        / f"sensor_only_seed_{seed}_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # MLflow artifacts
    # --------------------------------------------------------

    if mlflow is not None:

        try:

            mlflow.log_artifact(
                str(history_path)
            )

            mlflow.log_artifact(
                str(summary_path)
            )

            mlflow.log_artifact(
                str(checkpoint_path)
            )

            mlflow.log_metric(
                "best_validation_pr_auc",
                best_pr_auc
            )

            mlflow.log_metric(
                "best_epoch",
                best_epoch
            )

        except Exception as error:

            print(
                f"MLflow artifact logging warning: {error}"
            )

        finally:

            mlflow.end_run()

    print("\n========== SEED RESULTS ==========")

    print(f"Seed: {seed}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best Validation PR-AUC: {best_pr_auc:.4f}")

    return summary


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("SENSOR-ONLY BiLSTM TRAINING")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    (
        output_dir,
        checkpoints_dir,
        results_dir
    ) = prepare_output_directories()

    # --------------------------------------------------------
    # Load shared datasets and splits
    # --------------------------------------------------------

    print("\nLoading prepared datasets...")

    (
        train_loader,
        validation_loader,
        test_loader,
        preprocessing
    ) = create_dataloaders()

    # Test loader is deliberately not used here.
    del test_loader

    # --------------------------------------------------------
    # Run all seeds
    # --------------------------------------------------------

    all_summaries = []

    for seed in SEEDS:

        summary = train_one_seed(
            seed,
            train_loader,
            validation_loader,
            checkpoints_dir,
            results_dir
        )

        all_summaries.append(
            summary
        )

    # --------------------------------------------------------
    # Aggregate results
    # --------------------------------------------------------

    scores = [
        item["best_validation_pr_auc"]
        for item in all_summaries
    ]

    aggregate = {

        "model": MODEL_NAME,

        "seeds": SEEDS,

        "selection_metric": "validation_pr_auc",

        "validation_pr_auc": {
            "individual": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores))
        },

        "best_epochs": [
            item["best_epoch"]
            for item in all_summaries
        ],

        "test_evaluated": False,

        "device": str(DEVICE)

    }

    aggregate_path = (
        results_dir
        / "sensor_only_training_summary.json"
    )

    with open(
        aggregate_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            aggregate,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n")
    print("=" * 60)
    print("SENSOR-ONLY TRAINING COMPLETED")
    print("=" * 60)

    print(
        f"\nValidation PR-AUC mean: "
        f"{np.mean(scores):.4f}"
    )

    print(
        f"Validation PR-AUC std: "
        f"{np.std(scores):.4f}"
    )

    print(
        f"\nResults directory: {results_dir}"
    )

    print(
        f"Aggregate summary: {aggregate_path}"
    )

    print(
        "\nTest partition was not used."
    )


if __name__ == "__main__":

    main()
