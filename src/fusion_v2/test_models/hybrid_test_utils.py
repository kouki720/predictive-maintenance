
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg", force=True)

import mlflow
import numpy as np
import torch
import pandas as pd

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

from mlflow.tracking import MlflowClient

from src.common.config_loader import get_path, get_value

from src.fusion_v2.training.train_simple_fusion_cnn import (
    DEVICE,
    FusionDataset,
    fusion_collate,
    find_checkpoint,
)

from src.fusion_v2.training.train_hybrid_fusion import (
    build_hybrid_model,
)


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_checkpoint_file(checkpoint_path):

    try:
        return torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

    except TypeError:
        return torch.load(
            checkpoint_path,
            map_location="cpu",
        )


# ============================================================
# RESTORE HYBRID MODEL
# ============================================================

def restore_hybrid_model(client, run, architecture):

    run_id = run.info.run_id

    print("\nRestoring:", run_id)

    # --------------------------------------------------------
    # 1. Load HybridFusion checkpoint
    # --------------------------------------------------------

    checkpoint_path = client.download_artifacts(
        run_id,
        "checkpoints/best_model.pt",
    )

    checkpoint = load_checkpoint_file(checkpoint_path)

    if "fusion_state_dict" not in checkpoint:
        raise KeyError(
            f"fusion_state_dict absent du checkpoint {run_id}"
        )

    sensor_run_id = checkpoint.get(
        "sensor_encoder_run_id"
    )

    if not sensor_run_id:
        sensor_run_id = run.data.tags.get(
            "sensor_encoder_run_id"
        )

    if not sensor_run_id:
        raise ValueError(
            f"sensor_encoder_run_id absent pour {run_id}"
        )

    # --------------------------------------------------------
    # 2. Restore sensor encoder
    # --------------------------------------------------------

    sensor_checkpoint_path = find_checkpoint(
        client,
        sensor_run_id,
    )

    sensor_checkpoint = load_checkpoint_file(
        sensor_checkpoint_path
    )

    # --------------------------------------------------------
    # 3. Reconstruct HybridFusion
    # --------------------------------------------------------

    model = build_hybrid_model(
        sensor_checkpoint,
        architecture,
    )

    fusion_state = checkpoint["fusion_state_dict"]

    # --------------------------------------------------------
    # 4. Verify trainable parameters
    # --------------------------------------------------------

    trainable_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    expected_keys = set(
        trainable_parameters.keys()
    )

    saved_keys = set(fusion_state.keys())

    if saved_keys != expected_keys:

        missing = expected_keys - saved_keys
        unexpected = saved_keys - expected_keys

        raise RuntimeError(
            "Incompatibilité du fusion_state_dict.\n"
            f"Paramètres absents : {sorted(missing)}\n"
            f"Clés inattendues : {sorted(unexpected)}"
        )

    # --------------------------------------------------------
    # 5. Verify tensor dimensions
    # --------------------------------------------------------

    for name, parameter in trainable_parameters.items():

        saved_tensor = fusion_state[name]

        if not isinstance(saved_tensor, torch.Tensor):
            raise TypeError(
                f"Le paramètre {name} n'est pas un tenseur."
            )

        if parameter.shape != saved_tensor.shape:
            raise RuntimeError(
                f"Dimension incompatible pour {name}.\n"
                f"Modèle : {tuple(parameter.shape)}\n"
                f"Checkpoint : {tuple(saved_tensor.shape)}"
            )

    # --------------------------------------------------------
    # 6. Restore trainable parameters
    # --------------------------------------------------------

    with torch.no_grad():

        for name, parameter in trainable_parameters.items():

            parameter.copy_(
                fusion_state[name].to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )

    # --------------------------------------------------------
    # 7. Final verification
    # --------------------------------------------------------

    for name, parameter in trainable_parameters.items():

        expected_tensor = fusion_state[name].to(
            device=parameter.device,
            dtype=parameter.dtype,
        )

        if not torch.equal(
            parameter.detach(),
            expected_tensor,
        ):
            raise RuntimeError(
                f"Échec de restauration : {name}"
            )

    model.to(DEVICE)
    model.eval()

    print("\nHYBRID MODEL RESTORED")
    print("------------------------------")
    print("Architecture:", architecture.upper())
    print("Sensor encoder run:", sensor_run_id)
    print("Best epoch:", checkpoint.get("best_epoch"))
    print("Fusion parameters loaded:", len(saved_keys))
    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters.values()),
    )
    print("Frozen encoders: reconstructed")
    print("Parameter verification: passed")

    return model, checkpoint


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model, loader):

    model.eval()

    criterion = torch.nn.CrossEntropyLoss()

    all_targets = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for batch in loader:

            sensor_values = batch["sensor_values"].to(DEVICE)
            feature_mask = batch["feature_mask"].to(DEVICE)

            report_texts = batch["report_texts"]
            report_masks = batch["report_masks"].to(DEVICE)

            targets = batch["targets"].to(DEVICE)

            _, logits = model(
                sensor_values=sensor_values,
                feature_mask=feature_mask,
                report_texts=report_texts,
                report_masks=report_masks,
            )

            loss = criterion(logits, targets)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            batch_size = targets.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_targets.extend(
                targets.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    if total_samples == 0:
        raise ValueError("Dataset de test vide.")

    y_true = np.asarray(
        all_targets,
        dtype=np.int64,
    )

    y_pred = np.asarray(
        all_predictions,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        all_probabilities,
        dtype=np.float64,
    )

    confusion = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    metrics = {
        "loss": float(total_loss / total_samples),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "precision_macro": float(macro_precision),

        "recall_macro": float(macro_recall),

        "f1_macro": float(macro_f1),

        "precision_class_1": float(precision[1]),

        "recall_class_1": float(recall[1]),

        "f1_class_1": float(f1[1]),

        "tn": int(confusion[0, 0]),

        "fp": int(confusion[0, 1]),

        "fn": int(confusion[1, 0]),

        "tp": int(confusion[1, 1]),

        "confusion_matrix": confusion.tolist(),

        "samples": int(total_samples),
    }

    # --------------------------------------------------------
    # ROC-AUC AND AVERAGE PRECISION
    # --------------------------------------------------------

    if len(np.unique(y_true)) == 2:

        metrics["roc_auc"] = float(
            roc_auc_score(
                y_true,
                probabilities[:, 1],
            )
        )

        metrics["average_precision"] = float(
            average_precision_score(
                y_true,
                probabilities[:, 1],
            )
        )

    else:

        metrics["roc_auc"] = None
        metrics["average_precision"] = None

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NORMAL", "ABNORMAL"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "metrics": metrics,
        "classification_report": report,
        "targets": y_true,
        "predictions": y_pred,
        "probabilities": probabilities,
    }


# ============================================================
# SAVE JSON
# ============================================================

def save_json(data, output_path):

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(result, output_path):

    probabilities = result["probabilities"]

    dataframe = pd.DataFrame({

        "y_true": result["targets"],

        "y_pred": result["predictions"],

        "probability_normal": probabilities[:, 0],

        "probability_abnormal": probabilities[:, 1],

    })

    dataframe.to_csv(
        output_path,
        index=False,
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_plot(matrix, output_path):

    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix)

    figure, axis = plt.subplots(figsize=(6, 5))

    axis.imshow(
        matrix,
        interpolation="nearest",
    )

    axis.set_title(
        "Hybrid Fusion - Test Confusion Matrix"
    )

    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")

    axis.set_xticks(
        [0, 1],
        ["NORMAL", "ABNORMAL"],
    )

    axis.set_yticks(
        [0, 1],
        ["NORMAL", "ABNORMAL"],
    )

    for row in range(2):

        for column in range(2):

            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=150,
    )

    plt.close(figure)


# ============================================================
# ROC CURVE
# ============================================================

def save_roc_plot(result, output_path):

    import matplotlib.pyplot as plt

    y_true = result["targets"]

    probabilities = result["probabilities"][:, 1]

    if len(np.unique(y_true)) < 2:
        return False

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities,
    )

    figure, axis = plt.subplots(figsize=(6, 5))

    axis.plot(
        fpr,
        tpr,
        label="Hybrid Fusion",
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    axis.set_title("Test ROC Curve")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")

    axis.legend()
    axis.grid(True)

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=150,
    )

    plt.close(figure)

    return True


# ============================================================
# PRECISION RECALL CURVE
# ============================================================

def save_precision_recall_plot(result, output_path):

    import matplotlib.pyplot as plt

    y_true = result["targets"]

    probabilities = result["probabilities"][:, 1]

    if len(np.unique(y_true)) < 2:
        return False

    precision, recall, _ = precision_recall_curve(
        y_true,
        probabilities,
    )

    figure, axis = plt.subplots(figsize=(6, 5))

    axis.plot(
        recall,
        precision,
    )

    axis.set_title("Test Precision-Recall Curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")

    axis.grid(True)

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=150,
    )

    plt.close(figure)

    return True


# ============================================================
# SAVE TEST RESULTS
# ============================================================

def save_test_results(
    result,
    checkpoint,
    run_id,
    architecture,
    output_dir,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = result["metrics"]

    save_json(
        {
            "architecture": architecture,
            "fusion_strategy": "HybridFusion",
            "selected_run_id": run_id,
            "best_epoch": checkpoint.get("best_epoch"),
            "test_metrics": metrics,
            "classification_report": result[
                "classification_report"
            ],
        },
        output_dir / "test_metrics.json",
    )

    save_predictions(
        result,
        output_dir / "test_predictions.csv",
    )

    save_confusion_plot(
        metrics["confusion_matrix"],
        output_dir / "test_confusion_matrix.png",
    )

    save_roc_plot(
        result,
        output_dir / "test_roc_curve.png",
    )

    save_precision_recall_plot(
        result,
        output_dir / "test_precision_recall_curve.png",
    )


# ============================================================
# MLFLOW
# ============================================================

def log_test_metrics(metrics):

    for name, value in metrics.items():

        if isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):

            value = float(value)

            if np.isfinite(value):

                mlflow.log_metric(
                    f"test_{name}",
                    value,
                )


# ============================================================
# SELECT BEST VALIDATION RUN
# ============================================================

def select_best_validation_run(
    client,
    experiment_id,
    architecture,
    best_config,
):

    best_run_id = best_config.get(
        "best_mlflow_run_id"
    )

    if not best_run_id:
        raise ValueError(
            "best_mlflow_run_id absent du best_config.json"
        )

    run = client.get_run(best_run_id)

    if run.info.experiment_id != experiment_id:
        raise RuntimeError(
            "Le run sélectionné n'appartient pas "
            "à l'expérience Hybrid Fusion attendue."
        )

    if run.info.status != "FINISHED":
        raise RuntimeError(
            "Le run sélectionné n'est pas terminé."
        )

    tags = run.data.tags

    if tags.get("fusion_strategy") != "hybrid":
        raise RuntimeError(
            "Le run sélectionné n'est pas Hybrid Fusion."
        )

    if tags.get("architecture") != architecture:
        raise RuntimeError(
            "Architecture du run incompatible."
        )

    if tags.get("trial.status") != "completed":
        raise RuntimeError(
            "Le trial sélectionné n'est pas terminé."
        )

    if tags.get("validation.status") != "completed":
        raise RuntimeError(
            "Le trial n'a pas de validation terminée."
        )

    print("\nSELECTED VALIDATION RUN")
    print("------------------------------")
    print("Run ID:", best_run_id)
    print("Architecture:", architecture.upper())
    print(
        "Validation F1:",
        run.data.metrics.get("validation_f1_class_1"),
    )
    print(
        "Validation Balanced Accuracy:",
        run.data.metrics.get("validation_balanced_accuracy"),
    )

    return run


# ============================================================
# MAIN TEST
# ============================================================

def run_test(architecture):

    if architecture not in ("cnn", "lstm"):
        raise ValueError(
            "Architecture doit être 'cnn' ou 'lstm'."
        )

    # --------------------------------------------------------
    # CONFIGURATION
    # --------------------------------------------------------

    tracking_uri = str(
        get_value("mlflow.tracking_uri")
    )

    experiment_name = str(
        get_value(
            f"mlflow.experiment.hybrid_fusion_{architecture}"
        )
    )

    test_path = Path(
        get_path("fusion_v2.datasets.test")
    )

    output_root = Path(
        get_path(
            f"fusion_v2.models.hybrid_fusion_{architecture}"
        )
    )

    best_config_path = output_root / "best_config.json"

    test_output_dir = (
        output_root
        / "test_runs"
        / "final_test"
    )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Dataset test introuvable : {test_path}"
        )

    if not best_config_path.exists():
        raise FileNotFoundError(
            f"Configuration du meilleur modèle introuvable : "
            f"{best_config_path}"
        )

    # --------------------------------------------------------
    # LOAD BEST CONFIG
    # --------------------------------------------------------

    with best_config_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        best_config = json.load(file)

    if best_config.get("architecture") != architecture:
        raise RuntimeError(
            "Architecture incompatible dans best_config.json."
        )

    if best_config.get("fusion_strategy") != "HybridFusion":
        raise RuntimeError(
            "Le checkpoint sélectionné n'est pas HybridFusion."
        )

    # --------------------------------------------------------
    # MLFLOW
    # --------------------------------------------------------

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        raise ValueError(
            f"Expérience MLflow introuvable : {experiment_name}"
        )

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    # --------------------------------------------------------
    # SELECT RUN USING VALIDATION ONLY
    # --------------------------------------------------------

    run = select_best_validation_run(
        client,
        experiment.experiment_id,
        architecture,
        best_config,
    )

    run_id = run.info.run_id

    # --------------------------------------------------------
    # LOAD TEST DATASET
    # --------------------------------------------------------

    dataset = FusionDataset(test_path)

    print("\n" + "=" * 65)
    print(f"HYBRID FUSION {architecture.upper()} - FINAL TEST")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Experiment:", experiment_name)
    print("Selected run:", run_id)
    print("Test dataset:", test_path)
    print("Test samples:", len(dataset))

    batch_size = int(
        run.data.params.get("batch_size", 64)
    )

    print("Batch size:", batch_size)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    # --------------------------------------------------------
    # RESTORE MODEL
    # --------------------------------------------------------

    model, checkpoint = restore_hybrid_model(
        client,
        run,
        architecture,
    )

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------

    print("\nStarting final test evaluation...")

    result = evaluate_model(
        model,
        loader,
    )

    metrics = result["metrics"]

    # --------------------------------------------------------
    # SAVE LOCAL RESULTS
    # --------------------------------------------------------

    save_test_results(
        result=result,
        checkpoint=checkpoint,
        run_id=run_id,
        architecture=architecture,
        output_dir=test_output_dir,
    )

    # --------------------------------------------------------
    # LOG RESULTS TO SELECTED MLFLOW RUN
    # --------------------------------------------------------

    with mlflow.start_run(run_id=run_id):

        log_test_metrics(metrics)

        mlflow.set_tags({
            "test.status": "completed",
            "test.architecture": architecture,
            "test.dataset": test_path.name,
        })

        mlflow.log_artifacts(
            str(test_output_dir),
            artifact_path="test",
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print(f"HYBRID FUSION {architecture.upper()} - TEST COMPLETED")
    print("=" * 65)

    print("\nTEST METRICS")

    for name, value in metrics.items():

        if name != "confusion_matrix":
            print(f"test_{name}: {value}")

    print("\nConfusion matrix:")
    print(
        np.asarray(
            metrics["confusion_matrix"]
        )
    )

    print("\nFILES")
    print("Test output:", test_output_dir)
    print("Metrics:", test_output_dir / "test_metrics.json")
    print("Predictions:", test_output_dir / "test_predictions.csv")

    print("\nMLflow Run ID:", run_id)

    return result
