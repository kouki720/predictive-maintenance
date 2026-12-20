
from pathlib import Path
from itertools import product
import csv
import json
import random

import mlflow
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from src.common.config_loader import get_path, get_value

from src.fusion_v2.models.hybrid_fusion import HybridFusion

from src.fusion_v2.training.train_simple_fusion_cnn import (
    DEVICE,
    FusionDataset,
    fusion_collate,
    select_sensor_checkpoint,
    build_sensor_encoder,
    build_report_encoder,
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
# METRICS
# ============================================================

def calculate_metrics(targets, predictions, average_loss):

    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)

    confusion = np.zeros((2, 2), dtype=np.int64)

    for target, prediction in zip(targets, predictions):
        confusion[target, prediction] += 1

    tn, fp = confusion[0]
    fn, tp = confusion[1]

    recall_0 = tn / max(tn + fp, 1)
    recall_1 = tp / max(tp + fn, 1)

    precision_1 = tp / max(tp + fp, 1)

    f1_1 = (
        2 * precision_1 * recall_1
        / max(precision_1 + recall_1, 1e-12)
    )

    return {
        "loss": float(average_loss),
        "accuracy": float(np.mean(targets == predictions)),
        "balanced_accuracy": float((recall_0 + recall_1) / 2),
        "precision_class_1": float(precision_1),
        "recall_class_1": float(recall_1),
        "f1_class_1": float(f1_1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": confusion.tolist(),
    }


def selection_score(metrics):

    return (
        metrics["f1_class_1"],
        metrics["balanced_accuracy"],
    )


# ============================================================
# MLFLOW METRICS
# ============================================================

def log_metrics(metrics, step=None, prefix=""):

    for name, value in metrics.items():

        if isinstance(value, (list, tuple)):
            continue

        if isinstance(value, (int, float, np.integer, np.floating)):

            value = float(value)

            if np.isfinite(value):

                metric_name = f"{prefix}{name}"

                if step is None:
                    mlflow.log_metric(metric_name, value)
                else:
                    mlflow.log_metric(
                        metric_name,
                        value,
                        step=step,
                    )


# ============================================================
# MODEL BUILDING
# ============================================================

def build_hybrid_model(sensor_checkpoint, architecture):

    sensor_encoder = build_sensor_encoder(
        sensor_checkpoint,
        architecture,
    )

    report_encoder = build_report_encoder()

    model = HybridFusion(
        sensor_encoder=sensor_encoder,
        report_encoder=report_encoder,
        n_classes=2,
    ).to(DEVICE)

    # Freeze pretrained sensor encoder.
    for parameter in model.sensor_encoder.parameters():
        parameter.requires_grad = False

    # Freeze pretrained report encoder.
    for parameter in model.report_encoder.parameters():
        parameter.requires_grad = False

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "Aucun paramètre Hybrid Fusion entraînable."
        )

    print("\nHYBRID MODEL")
    print("------------------------------")
    print("Architecture:", architecture.upper())
    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters),
    )
    print(
        "Frozen parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if not p.requires_grad
        ),
    )

    return model


def set_frozen_encoders_eval(model):

    model.train()

    model.sensor_encoder.eval()
    model.report_encoder.eval()


# ============================================================
# TRAIN / VALIDATION EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    gradient_clip=1.0,
):

    training = optimizer is not None

    if training:
        set_frozen_encoders_eval(model)
    else:
        model.eval()

    all_targets = []
    all_predictions = []

    total_loss = 0.0
    total_samples = 0

    for batch in loader:

        sensor_values = batch["sensor_values"].to(DEVICE)
        feature_mask = batch["feature_mask"].to(DEVICE)

        report_texts = batch["report_texts"]
        report_masks = batch["report_masks"].to(DEVICE)

        targets = batch["targets"].to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            # HybridFusion must use the same input/output
            # interface as the existing SimpleFusion model.
            _, logits = model(
                sensor_values=sensor_values,
                feature_mask=feature_mask,
                report_texts=report_texts,
                report_masks=report_masks,
            )

            loss = criterion(logits, targets)

            if training:

                loss.backward()

                trainable_parameters = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]

                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=gradient_clip,
                )

                optimizer.step()

        predictions = torch.argmax(logits, dim=1)

        batch_count = targets.size(0)

        total_loss += loss.item() * batch_count
        total_samples += batch_count

        all_targets.extend(
            targets.detach().cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().numpy().tolist()
        )

    if total_samples == 0:
        raise ValueError("Dataset vide pendant l'évaluation.")

    average_loss = total_loss / total_samples

    return calculate_metrics(
        all_targets,
        all_predictions,
        average_loss,
    )


# ============================================================
# SAVE FILES
# ============================================================

def save_history(history, output_file):

    if not history:
        raise ValueError("Historique d'entraînement vide.")

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )

        writer.writeheader()
        writer.writerows(history)


def save_json(data, output_file):

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


def save_training_plot(history, output_file):

    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].plot(
        epochs,
        [row["train_loss"] for row in history],
        label="Train",
    )
    axes[0].plot(
        epochs,
        [row["validation_loss"] for row in history],
        label="Validation",
    )
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        epochs,
        [row["train_f1_class_1"] for row in history],
        label="Train",
    )
    axes[1].plot(
        epochs,
        [row["validation_f1_class_1"] for row in history],
        label="Validation",
    )
    axes[1].set_title("F1 Class 1")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(
        epochs,
        [row["train_balanced_accuracy"] for row in history],
        label="Train",
    )
    axes[2].plot(
        epochs,
        [row["validation_balanced_accuracy"] for row in history],
        label="Validation",
    )
    axes[2].set_title("Balanced Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True)

    figure.tight_layout()
    figure.savefig(output_file, dpi=150)
    plt.close(figure)


def save_confusion_matrix(matrix, output_file, title):

    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix)

    figure, axis = plt.subplots(figsize=(6, 5))

    axis.imshow(matrix, interpolation="nearest")
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")

    axis.set_xticks([0, 1], ["NORMAL", "ABNORMAL"])
    axis.set_yticks([0, 1], ["NORMAL", "ABNORMAL"])

    for i in range(2):
        for j in range(2):
            axis.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
            )

    figure.tight_layout()
    figure.savefig(output_file, dpi=150)
    plt.close(figure)


# ============================================================
# ONE HYPERPARAMETER TRIAL
# ============================================================

def train_trial(
    architecture,
    trial_number,
    hyperparameters,
    sensor_checkpoint,
    sensor_run_id,
    train_loader,
    validation_loader,
    output_root,
    config_prefix,
):

    seed = int(get_value(f"{config_prefix}.seed"))
    set_seed(seed)

    model = build_hybrid_model(
        sensor_checkpoint,
        architecture,
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(
            get_value(f"{config_prefix}.scheduler_factor")
        ),
        patience=int(
            get_value(f"{config_prefix}.scheduler_patience")
        ),
        min_lr=float(
            get_value(f"{config_prefix}.min_learning_rate")
        ),
    )

    criterion = nn.CrossEntropyLoss()

    max_epochs = int(
        get_value(f"{config_prefix}.epochs")
    )

    patience = int(
        get_value(f"{config_prefix}.patience")
    )

    gradient_clip = float(
        get_value(f"{config_prefix}.gradient_clip")
    )

    trial_directory = (
        output_root
        / "trials"
        / f"trial_{trial_number:02d}"
    )

    trial_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    history = []

    best_score = None
    best_epoch = 0
    best_metrics = None
    best_state = None

    epochs_without_improvement = 0

    print("\n" + "=" * 65)
    print(
        f"HYBRID {architecture.upper()} "
        f"- TRIAL {trial_number}"
    )
    print("=" * 65)

    print("Hyperparameters:", hyperparameters)

    with mlflow.start_run(
        run_name=f"HybridFusion_{architecture.upper()}_Trial_{trial_number:02d}",
        nested=True,
    ) as trial_run:

        mlflow.set_tags({
            "model": f"HybridFusion_{architecture.upper()}",
            "architecture": architecture,
            "fusion_strategy": "hybrid",
            "sensor_encoder_run_id": sensor_run_id,
            "trial.status": "running",
        })

        mlflow.log_params({
            **hyperparameters,
            "seed": seed,
            "epochs_max": max_epochs,
            "patience": patience,
            "gradient_clip": gradient_clip,
            "optimizer": "AdamW",
            "scheduler": "ReduceLROnPlateau",
            "loss": "CrossEntropyLoss",
            "sensor_encoder_run_id": sensor_run_id,
            "device": str(DEVICE),
        })

        # ----------------------------------------------------
        # EPOCH LOOP
        # ----------------------------------------------------

        for epoch in range(1, max_epochs + 1):

            train_metrics = run_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                gradient_clip=gradient_clip,
            )

            validation_metrics = run_epoch(
                model=model,
                loader=validation_loader,
                criterion=criterion,
            )

            scheduler.step(
                validation_metrics["f1_class_1"]
            )

            current_lr = float(
                optimizer.param_groups[0]["lr"]
            )

            row = {
                "epoch": epoch,

                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_balanced_accuracy": train_metrics[
                    "balanced_accuracy"
                ],
                "train_precision_class_1": train_metrics[
                    "precision_class_1"
                ],
                "train_recall_class_1": train_metrics[
                    "recall_class_1"
                ],
                "train_f1_class_1": train_metrics[
                    "f1_class_1"
                ],

                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_balanced_accuracy": validation_metrics[
                    "balanced_accuracy"
                ],
                "validation_precision_class_1": validation_metrics[
                    "precision_class_1"
                ],
                "validation_recall_class_1": validation_metrics[
                    "recall_class_1"
                ],
                "validation_f1_class_1": validation_metrics[
                    "f1_class_1"
                ],

                "learning_rate": current_lr,
            }

            history.append(row)

            log_metrics(
                {
                    key: value
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch,
            )

            print(
                f"[{architecture.upper()}] "
                f"Trial {trial_number:02d} | "
                f"Epoch {epoch:03d}/{max_epochs} | "
                f"Train Loss={train_metrics['loss']:.4f} | "
                f"Val Loss={validation_metrics['loss']:.4f} | "
                f"Val F1={validation_metrics['f1_class_1']:.4f} | "
                f"Val BA={validation_metrics['balanced_accuracy']:.4f}"
            )

            # -----------------------------------------------
            # BEST MODEL
            # -----------------------------------------------

            current_score = selection_score(
                validation_metrics
            )

            improved = (
                best_score is None
                or current_score > best_score
            )

            if improved:

                best_score = current_score
                best_epoch = epoch
                best_metrics = validation_metrics.copy()

                # Save only trainable fusion parameters.
                # Pretrained encoders are reconstructed separately.
                best_state = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in model.state_dict().items()
                    if dict(model.named_parameters()).get(name) is not None
                    and dict(model.named_parameters())[name].requires_grad
                }

                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

            # -----------------------------------------------
            # EARLY STOPPING
            # -----------------------------------------------

            if epochs_without_improvement >= patience:

                print(
                    f"Early stopping à l'époque {epoch}."
                )
                break

        if best_state is None:
            raise RuntimeError(
                f"Aucun meilleur modèle obtenu pour le trial {trial_number}."
            )

        # ----------------------------------------------------
        # SAVE CHECKPOINT
        # ----------------------------------------------------

        checkpoint_path = (
            trial_directory / "best_model.pt"
        )

        checkpoint = {
            "architecture": f"HybridFusion_{architecture.upper()}",
            "fusion_strategy": "HybridFusion",
            "sensor_architecture": architecture,
            "fusion_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_metrics": best_metrics,
            "hyperparameters": hyperparameters,
            "sensor_encoder_run_id": sensor_run_id,
            "n_classes": 2,
            "sensor_embedding_dim": 128,
            "report_embedding_dim": 384,
            "fusion_embedding_dim": 512,
            "seed": seed,
        }

        torch.save(
            checkpoint,
            checkpoint_path,
        )

        # ----------------------------------------------------
        # SAVE HISTORY / METRICS / FIGURES
        # ----------------------------------------------------

        history_path = trial_directory / "history.csv"
        metrics_path = trial_directory / "metrics.json"
        plot_path = trial_directory / "training_curves.png"
        confusion_path = (
            trial_directory / "validation_confusion_matrix.png"
        )

        save_history(history, history_path)

        save_json(
            {
                "architecture": checkpoint["architecture"],
                "trial_number": trial_number,
                "mlflow_run_id": trial_run.info.run_id,
                "best_epoch": best_epoch,
                "epochs_completed": len(history),
                "hyperparameters": hyperparameters,
                "best_validation_metrics": best_metrics,
                "checkpoint": str(checkpoint_path),
            },
            metrics_path,
        )

        save_training_plot(
            history,
            plot_path,
        )

        save_confusion_matrix(
            best_metrics["confusion_matrix"],
            confusion_path,
            f"Hybrid Fusion {architecture.upper()} - Validation",
        )

        # ----------------------------------------------------
        # MLFLOW ARTIFACTS
        # ----------------------------------------------------

        mlflow.log_artifact(
            str(checkpoint_path),
            artifact_path="checkpoints",
        )

        mlflow.log_artifact(
            str(history_path),
            artifact_path="training",
        )

        mlflow.log_artifact(
            str(metrics_path),
            artifact_path="evaluation",
        )

        mlflow.log_artifact(
            str(plot_path),
            artifact_path="figures",
        )

        mlflow.log_artifact(
            str(confusion_path),
            artifact_path="evaluation",
        )

        log_metrics(
            best_metrics,
            prefix="best_validation_",
        )

        mlflow.log_metric(
            "best_epoch",
            float(best_epoch),
        )

        mlflow.set_tags({
            "trial.status": "completed",
            "best_epoch": str(best_epoch),
        })

        print("\nTRIAL COMPLETED")
        print("Best epoch:", best_epoch)
        print("Best validation F1:", best_metrics["f1_class_1"])
        print(
            "Best validation Balanced Accuracy:",
            best_metrics["balanced_accuracy"],
        )
        print("MLflow Run ID:", trial_run.info.run_id)

        return {
            "trial_number": trial_number,
            "run_id": trial_run.info.run_id,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "best_metrics": best_metrics,
            "hyperparameters": hyperparameters,
            "checkpoint_path": str(checkpoint_path),
        }


# ============================================================
# MAIN TRAINING
# ============================================================

def run_training(architecture):

    if architecture not in ("cnn", "lstm"):
        raise ValueError(
            "Architecture doit être 'cnn' ou 'lstm'."
        )

    config_prefix = f"training.hybrid_fusion_{architecture}"

    seed = int(
        get_value(f"{config_prefix}.seed")
    )

    set_seed(seed)

    tracking_uri = str(
        get_value("mlflow.tracking_uri")
    )

    experiment_name = str(
        get_value(
            f"mlflow.experiment.hybrid_fusion_{architecture}"
        )
    )

    train_path = Path(
        get_path("fusion_v2.datasets.train")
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

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    search_grid = get_value(
        f"{config_prefix}.search_grid"
    )

    for key in ("learning_rate", "batch_size", "weight_decay"):
        if not search_grid.get(key):
            raise ValueError(
                f"Grille de recherche invalide : {key}"
            )

    configurations = [
        {
            "learning_rate": float(lr),
            "batch_size": int(batch_size),
            "weight_decay": float(weight_decay),
        }
        for lr, batch_size, weight_decay in product(
            search_grid["learning_rate"],
            search_grid["batch_size"],
            search_grid["weight_decay"],
        )
    ]

    print("\n")
    print("=" * 70)
    print(f"HYBRID FUSION - {architecture.upper()}")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Train:", train_path)
    print("Validation:", validation_path)
    print("Output:", output_root)
    print("MLflow experiment:", experiment_name)
    print("Number of configurations:", len(configurations))

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    train_dataset = FusionDataset(train_path)
    validation_dataset = FusionDataset(validation_path)

    print("\nDATASETS")
    print("------------------------------")
    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    # --------------------------------------------------------
    # MLFLOW
    # --------------------------------------------------------

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)

    from mlflow.tracking import MlflowClient

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    # --------------------------------------------------------
    # SELECT PRETRAINED SENSOR ENCODER
    # --------------------------------------------------------

    sensor_checkpoint, sensor_run_id = select_sensor_checkpoint(
        client,
        architecture,
    )

    all_results = []

    # --------------------------------------------------------
    # PARENT RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=f"HybridFusion_{architecture.upper()}_GridSearch",
    ) as parent_run:

        parent_run_id = parent_run.info.run_id

        mlflow.set_tags({
            "model": f"HybridFusion_{architecture.upper()}",
            "fusion_strategy": "hybrid",
            "sensor_architecture": architecture,
            "sensor_encoder_run_id": sensor_run_id,
            "validation_dataset": validation_path.name,
            "search.status": "running",
        })

        mlflow.log_params({
            "architecture": architecture,
            "number_of_trials": len(configurations),
            "sensor_encoder_run_id": sensor_run_id,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "device": str(DEVICE),
            "selection_primary": "validation_f1_class_1",
            "selection_secondary": "validation_balanced_accuracy",
        })

        # ----------------------------------------------------
        # GRID SEARCH
        # ----------------------------------------------------

        for trial_number, hyperparameters in enumerate(
            configurations,
            start=1,
        ):

            print("\n")
            print("-" * 70)
            print(
                f"CONFIGURATION {trial_number}/{len(configurations)}"
            )
            print(hyperparameters)
            print("-" * 70)

            batch_size = hyperparameters["batch_size"]

            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=fusion_collate,
                num_workers=0,
                pin_memory=(DEVICE.type == "cuda"),
            )

            validation_loader = DataLoader(
                validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=fusion_collate,
                num_workers=0,
                pin_memory=(DEVICE.type == "cuda"),
            )

            result = train_trial(
                architecture=architecture,
                trial_number=trial_number,
                hyperparameters=hyperparameters,
                sensor_checkpoint=sensor_checkpoint,
                sensor_run_id=sensor_run_id,
                train_loader=train_loader,
                validation_loader=validation_loader,
                output_root=output_root,
                config_prefix=config_prefix,
            )

            all_results.append(result)

        if not all_results:
            raise RuntimeError(
                "Aucun résultat produit par Hybrid Fusion."
            )

        # ----------------------------------------------------
        # SELECT GLOBAL BEST TRIAL
        # ----------------------------------------------------

        best_result = max(
            all_results,
            key=lambda result: result["best_score"],
        )

        best_trial_checkpoint = torch.load(
            best_result["checkpoint_path"],
            map_location="cpu",
            weights_only=True,
        )

        final_checkpoint_path = (
            output_root / "best_model.pt"
        )

        torch.save(
            best_trial_checkpoint,
            final_checkpoint_path,
        )

        # ----------------------------------------------------
        # SAVE BEST CONFIG
        # ----------------------------------------------------

        best_config = {
            "architecture": architecture,
            "fusion_strategy": "HybridFusion",
            "best_trial_number": best_result["trial_number"],
            "best_mlflow_run_id": best_result["run_id"],
            "parent_mlflow_run_id": parent_run_id,
            "sensor_encoder_run_id": sensor_run_id,
            "best_epoch": best_result["best_epoch"],
            "selection_criterion": [
                "validation_f1_class_1",
                "validation_balanced_accuracy",
            ],
            "best_validation_metrics": best_result["best_metrics"],
            "hyperparameters": best_result["hyperparameters"],
            "checkpoint": str(final_checkpoint_path),
        }

        config_path = output_root / "best_config.json"

        save_json(
            best_config,
            config_path,
        )

        # ----------------------------------------------------
        # SAVE GRID SEARCH RESULTS
        # ----------------------------------------------------

        serializable_results = []

        for result in all_results:

            serializable_results.append({
                "trial_number": result["trial_number"],
                "run_id": result["run_id"],
                "best_epoch": result["best_epoch"],
                "best_score": [
                    float(value)
                    for value in result["best_score"]
                ],
                "best_metrics": result["best_metrics"],
                "hyperparameters": result["hyperparameters"],
                "checkpoint_path": result["checkpoint_path"],
            })

        results_path = (
            output_root / "grid_search_results.json"
        )

        save_json(
            {
                "architecture": architecture,
                "fusion_strategy": "HybridFusion",
                "parent_run_id": parent_run_id,
                "sensor_encoder_run_id": sensor_run_id,
                "number_of_trials": len(all_results),
                "best_trial_number": best_result["trial_number"],
                "best_result": best_config,
                "trials": serializable_results,
            },
            results_path,
        )

        # ----------------------------------------------------
        # LOG GLOBAL ARTIFACTS
        # ----------------------------------------------------

        mlflow.log_artifact(
            str(final_checkpoint_path),
            artifact_path="best_model",
        )

        mlflow.log_artifact(
            str(config_path),
            artifact_path="configuration",
        )

        mlflow.log_artifact(
            str(results_path),
            artifact_path="grid_search",
        )

        log_metrics(
            best_result["best_metrics"],
            prefix="best_validation_",
        )

        mlflow.log_param(
            "best_trial_number",
            best_result["trial_number"],
        )

        mlflow.set_tags({
            "search.status": "completed",
            "best_trial_number": str(
                best_result["trial_number"]
            ),
        })

        # ----------------------------------------------------
        # FINAL SUMMARY
        # ----------------------------------------------------

        print("\n")
        print("=" * 70)
        print(f"HYBRID FUSION {architecture.upper()} COMPLETED")
        print("=" * 70)

        print("Best trial:", best_result["trial_number"])
        print("Best epoch:", best_result["best_epoch"])
        print("Best hyperparameters:", best_result["hyperparameters"])

        print("\nBEST VALIDATION METRICS")

        for key, value in best_result["best_metrics"].items():
            print(f"{key}: {value}")

        print("\nFILES")
        print("Best checkpoint:", final_checkpoint_path)
        print("Best config:", config_path)
        print("Grid search:", results_path)

        print("\nParent MLflow Run ID:", parent_run_id)
        print("Best trial MLflow Run ID:", best_result["run_id"])
