
from pathlib import Path
import csv
import json
import random

import mlflow
import numpy as np
import optuna
import torch
import torch.nn as nn

from mlflow.tracking import MlflowClient
from optuna.samplers import TPESampler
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
# MLFLOW CONFIGURATION
# ============================================================

def configure_mlflow(architecture):
    tracking_uri = str(get_value("mlflow.tracking_uri"))

    mlflow.set_tracking_uri(tracking_uri)

    if not tracking_uri.startswith("sqlite:///"):
        raise ValueError(
            "Le tracking URI MLflow doit utiliser sqlite:/// "
            "pour cette configuration."
        )

    database_path = Path(tracking_uri[len("sqlite:///"):])
    project_root = database_path.parent

    mlruns_root = (
        project_root
        / "mlruns"
        / f"HybridFusion_{architecture.upper()}_OptunaTPE"
    )

    mlruns_root.mkdir(parents=True, exist_ok=True)

    artifact_location = mlruns_root.as_uri()

    base_experiment_name = str(
        get_value(
            f"mlflow.experiment.hybrid_fusion_{architecture}"
        )
    )

    experiment_name = f"{base_experiment_name}_OptunaTPE"

    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        experiment_id = client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_location,
            tags={
                "model": f"HybridFusion_{architecture.upper()}",
                "optimization": "Optuna_TPE",
                "architecture": architecture,
            },
        )

        experiment = client.get_experiment(experiment_id)

    else:
        existing_location = str(experiment.artifact_location).rstrip("/")
        expected_location = artifact_location.rstrip("/")

        if existing_location != expected_location:
            raise RuntimeError(
                "L'expérience MLflow existe déjà avec un autre "
                "emplacement d'artifacts.\n"
                f"Existant : {existing_location}\n"
                f"Attendu : {expected_location}\n"
                "Aucun changement automatique n'a été effectué."
            )

    if experiment.lifecycle_stage == "deleted":
        raise RuntimeError(
            f"L'expérience MLflow {experiment_name} est supprimée."
        )

    mlflow.set_experiment(experiment_id=experiment.experiment_id)

    print("\nMLFLOW CONFIGURATION")
    print("------------------------------")
    print("Tracking URI:", tracking_uri)
    print("Experiment:", experiment_name)
    print("Experiment ID:", experiment.experiment_id)
    print("Artifact location:", experiment.artifact_location)

    return experiment, mlruns_root


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(targets, predictions, average_loss):
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)

    if len(targets) == 0:
        raise ValueError("Aucune observation pour calculer les métriques.")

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

    for parameter in model.sensor_encoder.parameters():
        parameter.requires_grad = False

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

    return calculate_metrics(
        all_targets,
        all_predictions,
        total_loss / total_samples,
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
    with output_file.open("w", encoding="utf-8") as file:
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
# ONE OPTUNA TRIAL
# ============================================================

def train_trial(
    architecture,
    trial,
    hyperparameters,
    sensor_checkpoint,
    sensor_run_id,
    train_dataset,
    validation_dataset,
    output_root,
    config_prefix,
):
    seed = int(get_value(f"{config_prefix}.seed"))
    set_seed(seed)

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
        factor=float(get_value(f"{config_prefix}.scheduler_factor")),
        patience=int(get_value(f"{config_prefix}.scheduler_patience")),
        min_lr=float(get_value(f"{config_prefix}.min_learning_rate")),
    )

    criterion = nn.CrossEntropyLoss()

    max_epochs = int(get_value(f"{config_prefix}.epochs"))
    patience = int(get_value(f"{config_prefix}.patience"))
    gradient_clip = float(get_value(f"{config_prefix}.gradient_clip"))

    trial_number = trial.number + 1

    trial_directory = (
        output_root
        / "trials"
        / f"trial_{trial_number:02d}"
    )

    trial_directory.mkdir(parents=True, exist_ok=True)

    history = []

    best_score = None
    best_epoch = 0
    best_metrics = None
    best_state = None

    epochs_without_improvement = 0

    # Keep only trainable parameter names.
    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    print("\n" + "=" * 65)
    print(
        f"HYBRID {architecture.upper()} "
        f"- OPTUNA TRIAL {trial_number}"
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
            "optimization": "Optuna_TPE",
            "sensor_encoder_run_id": sensor_run_id,
            "trial_number": str(trial_number),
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

            scheduler.step(validation_metrics["f1_class_1"])

            current_lr = float(optimizer.param_groups[0]["lr"])

            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_balanced_accuracy": train_metrics["balanced_accuracy"],
                "train_precision_class_1": train_metrics["precision_class_1"],
                "train_recall_class_1": train_metrics["recall_class_1"],
                "train_f1_class_1": train_metrics["f1_class_1"],
                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
                "validation_precision_class_1": validation_metrics["precision_class_1"],
                "validation_recall_class_1": validation_metrics["recall_class_1"],
                "validation_f1_class_1": validation_metrics["f1_class_1"],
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
                f"[HYBRID {architecture.upper()}] "
                f"Trial {trial_number:02d} | "
                f"Epoch {epoch:03d}/{max_epochs} | "
                f"Train Loss={train_metrics['loss']:.4f} | "
                f"Val Loss={validation_metrics['loss']:.4f} | "
                f"Val F1={validation_metrics['f1_class_1']:.4f} | "
                f"Val BA={validation_metrics['balanced_accuracy']:.4f}"
            )

            current_score = selection_score(validation_metrics)

            improved = (
                best_score is None
                or current_score > best_score
            )

            if improved:
                best_score = current_score
                best_epoch = epoch
                best_metrics = validation_metrics.copy()

                state_dict = model.state_dict()

                best_state = {
                    name: state_dict[name].detach().cpu().clone()
                    for name in trainable_names
                }

                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(f"Early stopping à l'époque {epoch}.")
                break

        if best_state is None:
            raise RuntimeError(
                f"Aucun meilleur modèle obtenu pour le trial {trial_number}."
            )

        checkpoint_path = trial_directory / "best_model.pt"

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

        torch.save(checkpoint, checkpoint_path)

        history_path = trial_directory / "history.csv"
        metrics_path = trial_directory / "metrics.json"
        plot_path = trial_directory / "training_curves.png"
        confusion_path = trial_directory / "validation_confusion_matrix.png"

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

        save_training_plot(history, plot_path)

        save_confusion_matrix(
            best_metrics["confusion_matrix"],
            confusion_path,
            f"Hybrid Fusion {architecture.upper()} - Validation",
        )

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

        log_metrics(best_metrics, prefix="best_validation_")
        mlflow.log_metric("best_epoch", float(best_epoch))

        mlflow.set_tags({
            "trial.status": "completed",
            "best_epoch": str(best_epoch),
        })

        # Save information for Optuna.
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr(
            "best_validation_balanced_accuracy",
            best_metrics["balanced_accuracy"],
        )
        trial.set_user_attr(
            "best_validation_metrics",
            best_metrics,
        )
        trial.set_user_attr(
            "checkpoint_path",
            str(checkpoint_path),
        )
        trial.set_user_attr(
            "mlflow_run_id",
            trial_run.info.run_id,
        )

        print("\nTRIAL COMPLETED")
        print("Best epoch:", best_epoch)
        print("Best validation F1:", best_metrics["f1_class_1"])
        print("Best validation BA:", best_metrics["balanced_accuracy"])
        print("MLflow Run ID:", trial_run.info.run_id)

        return float(best_metrics["f1_class_1"])


# ============================================================
# OPTUNA OBJECTIVE
# ============================================================

def build_objective(
    architecture,
    search_grid,
    sensor_checkpoint,
    sensor_run_id,
    train_dataset,
    validation_dataset,
    output_root,
    config_prefix,
):
    def objective(trial):

        hyperparameters = {
            "learning_rate": trial.suggest_categorical(
                "learning_rate",
                [float(value) for value in search_grid["learning_rate"]],
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size",
                [int(value) for value in search_grid["batch_size"]],
            ),
            "weight_decay": trial.suggest_categorical(
                "weight_decay",
                [float(value) for value in search_grid["weight_decay"]],
            ),
        }

        return train_trial(
            architecture=architecture,
            trial=trial,
            hyperparameters=hyperparameters,
            sensor_checkpoint=sensor_checkpoint,
            sensor_run_id=sensor_run_id,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            output_root=output_root,
            config_prefix=config_prefix,
        )

    return objective


# ============================================================
# MAIN OPTUNA TRAINING
# ============================================================

def run_optuna(architecture):

    if architecture not in ("cnn", "lstm"):
        raise ValueError(
            "Architecture doit être 'cnn' ou 'lstm'."
        )

    config_prefix = f"training.hybrid_fusion_{architecture}"

    seed = int(get_value(f"{config_prefix}.seed"))
    set_seed(seed)

    train_path = Path(
        get_path("fusion_v2.datasets.train")
    )

    validation_path = Path(
        get_path("fusion_v2.datasets.validation")
    )

    existing_output_root = Path(
        get_path(
            f"fusion_v2.models.hybrid_fusion_{architecture}"
        )
    )

    # Isolated directory: never overwrite the Grid Search results.
    output_root = (
        existing_output_root.parent
        / "training_opt_tpe"
        / f"hybrid_fusion_{architecture}"
    )

    output_root.mkdir(parents=True, exist_ok=True)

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

    max_trials = 5

    print("\n")
    print("=" * 70)
    print(f"HYBRID FUSION - OPTUNA TPE - {architecture.upper()}")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Train:", train_path)
    print("Validation:", validation_path)
    print("Output:", output_root)
    print("Maximum trials:", max_trials)

    # --------------------------------------------------------
    # DATASETS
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

    experiment, mlruns_root = configure_mlflow(architecture)

    client = MlflowClient(
        tracking_uri=str(get_value("mlflow.tracking_uri"))
    )

    # --------------------------------------------------------
    # PRETRAINED SENSOR ENCODER
    # --------------------------------------------------------

    sensor_checkpoint, sensor_run_id = select_sensor_checkpoint(
        client,
        architecture,
    )

    print("\nSelected sensor encoder run:", sensor_run_id)

    # --------------------------------------------------------
    # OPTUNA STORAGE
    # --------------------------------------------------------

    storage_path = output_root / "optuna_study.db"

    storage_uri = f"sqlite:///{storage_path.as_posix()}"

    study_name = f"hybrid_fusion_{architecture}_tpe"

    sampler = TPESampler(
        seed=seed,
        n_startup_trials=2,
    )

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_uri,
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,
    )

    existing_trials = len(study.trials)
    remaining_trials = max_trials - existing_trials

    print("\nOPTUNA STUDY")
    print("------------------------------")
    print("Study:", study_name)
    print("Storage:", storage_path)
    print("Existing trials:", existing_trials)
    print("Remaining trials:", max(0, remaining_trials))

    if remaining_trials < 0:
        raise RuntimeError(
            f"L'étude contient déjà {existing_trials} trials, "
            f"soit plus que le budget autorisé de {max_trials}."
        )

    # --------------------------------------------------------
    # PARENT MLFLOW RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=f"HybridFusion_{architecture.upper()}_OptunaTPE",
    ) as parent_run:

        parent_run_id = parent_run.info.run_id

        mlflow.set_tags({
            "model": f"HybridFusion_{architecture.upper()}",
            "fusion_strategy": "hybrid",
            "optimization": "Optuna_TPE",
            "sensor_architecture": architecture,
            "sensor_encoder_run_id": sensor_run_id,
            "search.status": "running",
            "validation_dataset": validation_path.name,
        })

        mlflow.log_params({
            "architecture": architecture,
            "optimization_algorithm": "TPE",
            "max_trials": max_trials,
            "existing_trials": existing_trials,
            "remaining_trials": max(0, remaining_trials),
            "n_startup_trials": 2,
            "sensor_encoder_run_id": sensor_run_id,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "epochs_max": int(get_value(f"{config_prefix}.epochs")),
            "seed": seed,
            "device": str(DEVICE),
            "selection_primary": "validation_f1_class_1",
            "selection_secondary": "validation_balanced_accuracy",
        })

        # ----------------------------------------------------
        # OPTUNA SEARCH
        # ----------------------------------------------------

        if remaining_trials > 0:

            objective = build_objective(
                architecture=architecture,
                search_grid=search_grid,
                sensor_checkpoint=sensor_checkpoint,
                sensor_run_id=sensor_run_id,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                output_root=output_root,
                config_prefix=config_prefix,
            )

            study.optimize(
                objective,
                n_trials=remaining_trials,
                n_jobs=1,
                show_progress_bar=False,
            )

        completed_trials = [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]

        if not completed_trials:
            raise RuntimeError(
                "Aucun trial Optuna terminé avec succès."
            )

        # ----------------------------------------------------
        # SELECT BEST TRIAL
        # ----------------------------------------------------

        best_trial = max(
            completed_trials,
            key=lambda trial: (
                float(trial.value),
                float(
                    trial.user_attrs.get(
                        "best_validation_balanced_accuracy",
                        0.0,
                    )
                ),
            ),
        )

        best_checkpoint_path = Path(
            best_trial.user_attrs["checkpoint_path"]
        )

        if not best_checkpoint_path.exists():
            raise FileNotFoundError(best_checkpoint_path)

        final_checkpoint_path = output_root / "best_model.pt"

        best_checkpoint = torch.load(
            best_checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        torch.save(
            best_checkpoint,
            final_checkpoint_path,
        )

        best_metrics = best_trial.user_attrs["best_validation_metrics"]

        # ----------------------------------------------------
        # BEST CONFIG
        # ----------------------------------------------------

        best_config = {
            "architecture": architecture,
            "fusion_strategy": "HybridFusion",
            "optimization": "Optuna_TPE",
            "study_name": study_name,
            "best_trial_number": best_trial.number + 1,
            "best_trial_value": float(best_trial.value),
            "best_mlflow_run_id": best_trial.user_attrs.get("mlflow_run_id"),
            "parent_mlflow_run_id": parent_run_id,
            "sensor_encoder_run_id": sensor_run_id,
            "best_epoch": best_trial.user_attrs["best_epoch"],
            "selection_criterion": [
                "validation_f1_class_1",
                "validation_balanced_accuracy",
            ],
            "best_validation_metrics": best_metrics,
            "hyperparameters": best_trial.params,
            "checkpoint": str(final_checkpoint_path),
        }

        config_path = output_root / "best_config.json"
        save_json(best_config, config_path)

        # ----------------------------------------------------
        # SAVE OPTUNA RESULTS
        # ----------------------------------------------------

        trials_results = []

        for trial in study.trials:
            trials_results.append({
                "trial_number": trial.number + 1,
                "state": trial.state.name,
                "value": (
                    float(trial.value)
                    if trial.value is not None
                    else None
                ),
                "hyperparameters": trial.params,
                "best_epoch": trial.user_attrs.get("best_epoch"),
                "best_validation_balanced_accuracy": (
                    trial.user_attrs.get(
                        "best_validation_balanced_accuracy"
                    )
                ),
                "mlflow_run_id": trial.user_attrs.get("mlflow_run_id"),
                "checkpoint_path": trial.user_attrs.get("checkpoint_path"),
            })

        results_path = output_root / "optuna_trials_results.json"

        save_json(
            {
                "architecture": architecture,
                "optimization": "Optuna_TPE",
                "study_name": study_name,
                "parent_run_id": parent_run_id,
                "sensor_encoder_run_id": sensor_run_id,
                "max_trials": max_trials,
                "total_trials": len(study.trials),
                "completed_trials": len(completed_trials),
                "best_trial_number": best_trial.number + 1,
                "best_result": best_config,
                "trials": trials_results,
            },
            results_path,
        )

        # ----------------------------------------------------
        # MLFLOW GLOBAL ARTIFACTS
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
            artifact_path="optuna",
        )

        log_metrics(
            best_metrics,
            prefix="best_validation_",
        )

        mlflow.log_params({
            "best_trial_number": best_trial.number + 1,
            "best_learning_rate": best_trial.params["learning_rate"],
            "best_batch_size": best_trial.params["batch_size"],
            "best_weight_decay": best_trial.params["weight_decay"],
        })

        mlflow.set_tags({
            "search.status": "completed",
            "best_trial_number": str(best_trial.number + 1),
        })

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print("\n")
        print("=" * 70)
        print(f"HYBRID FUSION {architecture.upper()} - OPTUNA COMPLETED")
        print("=" * 70)

        print("Completed trials:", len(completed_trials))
        print("Best trial:", best_trial.number + 1)
        print("Best epoch:", best_config["best_epoch"])
        print("Best hyperparameters:", best_trial.params)

        print("\nBEST VALIDATION METRICS")

        for key, value in best_metrics.items():
            print(f"{key}: {value}")

        print("\nFILES")
        print("Best checkpoint:", final_checkpoint_path)
        print("Best config:", config_path)
        print("Optuna results:", results_path)
        print("Optuna database:", storage_path)

        print("\nMLFLOW")
        print("Experiment:", experiment.name)
        print("Parent Run ID:", parent_run_id)
        print(
            "Best trial Run ID:",
            best_trial.user_attrs.get("mlflow_run_id"),
        )
        print("Artifacts directory:", mlruns_root)
