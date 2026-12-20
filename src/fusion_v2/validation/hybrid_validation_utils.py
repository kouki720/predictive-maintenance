from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg", force=True)
import mlflow
import numpy as np
import torch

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

    sensor_run_id = checkpoint.get("sensor_encoder_run_id")

    if not sensor_run_id:
        sensor_run_id = run.data.tags.get(
            "sensor_encoder_run_id"
        )

    if not sensor_run_id:
        raise ValueError(
            f"sensor_encoder_run_id absent pour {run_id}"
        )

    # --------------------------------------------------------
    # 2. Restore pretrained sensor encoder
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

    expected_trainable_keys = set(
        trainable_parameters.keys()
    )

    saved_keys = set(fusion_state.keys())

    if saved_keys != expected_trainable_keys:

        missing_from_checkpoint = (
            expected_trainable_keys - saved_keys
        )

        unexpected_in_checkpoint = (
            saved_keys - expected_trainable_keys
        )

        raise RuntimeError(
            "Incompatibilité du fusion_state_dict.\n"
            f"Paramètres entraînables absents : "
            f"{sorted(missing_from_checkpoint)}\n"
            f"Clés inattendues : "
            f"{sorted(unexpected_in_checkpoint)}"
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

            saved_tensor = fusion_state[name]

            parameter.copy_(
                saved_tensor.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )

    # --------------------------------------------------------
    # 7. Final verification
    # --------------------------------------------------------

    for name, parameter in trainable_parameters.items():

        saved_tensor = fusion_state[name].to(
            device=parameter.device,
            dtype=parameter.dtype,
        )

        if not torch.equal(
            parameter.detach(),
            saved_tensor,
        ):
            raise RuntimeError(
                f"Échec de restauration du paramètre : {name}"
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

            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)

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
        raise ValueError("Dataset de validation vide.")

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_predictions, dtype=np.int64)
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

    metrics = {
        "loss": float(total_loss / total_samples),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision_macro": float(
            precision_recall_fscore_support(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )[0]
        ),
        "recall_macro": float(
            precision_recall_fscore_support(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )[1]
        ),
        "f1_macro": float(
            precision_recall_fscore_support(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )[2]
        ),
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

    # ROC-AUC and Average Precision require both classes.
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
# SAVE RESULTS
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


def save_predictions(result, output_path):

    import pandas as pd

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


def save_confusion_plot(matrix, output_path):

    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix)

    figure, axis = plt.subplots(figsize=(6, 5))

    axis.imshow(matrix, interpolation="nearest")

    axis.set_title("Hybrid Fusion - Validation Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")

    axis.set_xticks([0, 1], ["NORMAL", "ABNORMAL"])
    axis.set_yticks([0, 1], ["NORMAL", "ABNORMAL"])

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
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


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

    axis.plot(fpr, tpr, label="Hybrid Fusion")
    axis.plot([0, 1], [0, 1], linestyle="--")

    axis.set_title("Validation ROC Curve")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.legend()
    axis.grid(True)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return True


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

    axis.plot(recall, precision)

    axis.set_title("Validation Precision-Recall Curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.grid(True)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return True


def save_run_results(result, checkpoint, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = result["metrics"]

    save_json(
        {
            "best_epoch": checkpoint.get("best_epoch"),
            "validation_metrics": metrics,
            "classification_report": result[
                "classification_report"
            ],
        },
        output_dir / "validation_metrics.json",
    )

    save_predictions(
        result,
        output_dir / "validation_predictions.csv",
    )

    save_confusion_plot(
        metrics["confusion_matrix"],
        output_dir / "validation_confusion_matrix.png",
    )

    save_roc_plot(
        result,
        output_dir / "validation_roc_curve.png",
    )

    save_precision_recall_plot(
        result,
        output_dir / "validation_precision_recall_curve.png",
    )


# ============================================================
# MLFLOW
# ============================================================

def log_validation_metrics(metrics):

    for name, value in metrics.items():

        if isinstance(value, (int, float, np.integer, np.floating)):

            value = float(value)

            if np.isfinite(value):

                mlflow.log_metric(
                    f"validation_{name}",
                    value,
                )


# ============================================================
# DISCOVER COMPLETED TRIALS
# ============================================================

def discover_trials(client, experiment_id, architecture):

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        max_results=1000,
        order_by=["attributes.start_time DESC"],
    )

    trials = []

    for run in runs:

        tags = run.data.tags

        if tags.get("trial.status") != "completed":
            continue

        if tags.get("fusion_strategy") != "hybrid":
            continue

        if tags.get("architecture") != architecture:
            continue

        if run.info.status != "FINISHED":
            continue

        trials.append(run)

    return trials


# ============================================================
# MAIN VALIDATION
# ============================================================

def run_validation(architecture):

    if architecture not in ("cnn", "lstm"):
        raise ValueError("Architecture invalide.")

    from mlflow.tracking import MlflowClient

    tracking_uri = str(
        get_value("mlflow.tracking_uri")
    )

    experiment_name = str(
        get_value(
            f"mlflow.experiment.hybrid_fusion_{architecture}"
        )
    )

    validation_path = Path(
        get_path("fusion_v2.datasets.validation")
    )

    output_root = Path(
        get_path(
            f"fusion_v2.models.hybrid_fusion_{architecture}"
        )
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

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

    trials = discover_trials(
        client,
        experiment.experiment_id,
        architecture,
    )

    if not trials:
        raise RuntimeError(
            f"Aucun trial Hybrid Fusion {architecture.upper()} terminé."
        )

    print("\n" + "=" * 65)
    print(f"HYBRID FUSION {architecture.upper()} - VALIDATION")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Experiment:", experiment_name)
    print("Validation dataset:", validation_path)
    print("Completed trials:", len(trials))

    dataset = FusionDataset(validation_path)

    print("Validation samples:", len(dataset))

    summary = []

    for index, run in enumerate(trials, start=1):

        run_id = run.info.run_id

        batch_size = int(
            run.data.params.get("batch_size", 64)
        )

        print("\n" + "-" * 65)
        print(f"TRIAL {index}/{len(trials)}")
        print("Run ID:", run_id)
        print("Batch size:", batch_size)
        print("-" * 65)

        run_output_dir = (
            output_root
            / "validation_runs"
            / run_id
        )

        try:

            model, checkpoint = restore_hybrid_model(
                client,
                run,
                architecture,
            )

            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=fusion_collate,
                num_workers=0,
                pin_memory=(DEVICE.type == "cuda"),
            )

            result = evaluate_model(
                model,
                loader,
            )

            save_run_results(
                result,
                checkpoint,
                run_output_dir,
            )

            metrics = result["metrics"]

            # Reopen the existing child run to attach validation
            # results to the same trial.
            with mlflow.start_run(run_id=run_id):

                log_validation_metrics(metrics)

                mlflow.log_metric(
                    "validation_best_epoch",
                    float(checkpoint.get("best_epoch", 0)),
                )

                mlflow.set_tags({
                    "validation.status": "completed",
                    "validation.architecture": architecture,
                })

                mlflow.log_artifacts(
                    str(run_output_dir),
                    artifact_path="validation",
                )

            summary.append({
                "run_id": run_id,
                "best_epoch": checkpoint.get("best_epoch"),
                "validation_f1_class_1": metrics["f1_class_1"],
                "validation_balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "validation_accuracy": metrics["accuracy"],
                "validation_loss": metrics["loss"],
                "validation_roc_auc": metrics["roc_auc"],
                "validation_average_precision": metrics[
                    "average_precision"
                ],
                "samples": metrics["samples"],
                "status": "completed",
            })

            print("\nVALIDATION METRICS")

            for name, value in metrics.items():
                if name != "confusion_matrix":
                    print(f"{name}: {value}")

            print("Confusion matrix:")
            print(np.asarray(metrics["confusion_matrix"]))

        except Exception as error:

            print("\nVALIDATION FAILED")
            print("Run ID:", run_id)
            print("Error:", str(error))

            with mlflow.start_run(run_id=run_id):

                mlflow.set_tags({
                    "validation.status": "failed",
                    "validation.error": str(error)[:500],
                })

            summary.append({
                "run_id": run_id,
                "status": "failed",
                "error": str(error),
            })

            raise

    # --------------------------------------------------------
    # SUMMARY CSV
    # --------------------------------------------------------

    summary_path = (
        output_root / "validation_summary.csv"
    )

    fieldnames = sorted({
        key
        for row in summary
        for key in row.keys()
    })

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 65)
    print("HYBRID VALIDATION COMPLETED")
    print("=" * 65)

    print("Trials evaluated:", len(summary))
    print("Summary:", summary_path)

    return summary