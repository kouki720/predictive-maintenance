
from pathlib import Path
import csv
import json
import random
import sys

import mlflow
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from mlflow.tracking import MlflowClient

from src.common.config_loader import get_path, get_value

from src.fusion_v2.training.train_simple_fusion_cnn import (
    DEVICE,
    FusionDataset,
    fusion_collate,
    select_sensor_checkpoint,
)

from src.fusion_v2.training.train_hybrid_fusion import (
    build_hybrid_model,
    run_epoch,
    selection_score,
    log_metrics,
    save_history,
    save_training_plot,
    save_confusion_matrix,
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
# JSON
# ============================================================

def save_json(data, output_path):

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# LOAD PREVIOUSLY SELECTED HYPERPARAMETERS
# ============================================================

def load_best_hyperparameters(output_root):

    config_path = output_root / "best_config.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"best_config.json introuvable : {config_path}. "
            "Exécute d'abord la Grid Search HybridFusion."
        )

    with config_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        best_config = json.load(file)

    hyperparameters = best_config.get("hyperparameters")

    if not isinstance(hyperparameters, dict):
        raise ValueError(
            "La clé hyperparameters est absente de best_config.json."
        )

    required_keys = {
        "learning_rate",
        "batch_size",
        "weight_decay"
    }

    missing = required_keys - set(hyperparameters)

    if missing:
        raise ValueError(
            f"Hyperparamètres manquants : {missing}"
        )

    selected = {
        "learning_rate": float(
            hyperparameters["learning_rate"]
        ),
        "batch_size": int(
            hyperparameters["batch_size"]
        ),
        "weight_decay": float(
            hyperparameters["weight_decay"]
        ),
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss"
    }

    if (
        selected["learning_rate"] <= 0
        or selected["batch_size"] <= 0
        or selected["weight_decay"] < 0
    ):
        raise ValueError(
            "Hyperparamètres invalides dans best_config.json."
        )

    return selected


# ============================================================
# SAVE TRAINABLE FUSION PARAMETERS
# ============================================================

def get_trainable_state_dict(model):

    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    state = model.state_dict()

    return {
        name: value.detach().cpu().clone()
        for name, value in state.items()
        if name in trainable_names
    }


# ============================================================
# TRAIN ONE SEED
# ============================================================

def train_one_seed(
    architecture,
    seed,
    hyperparameters,
    sensor_checkpoint,
    sensor_run_id,
    train_dataset,
    validation_dataset,
    output_directory,
):

    config_prefix = f"training.hybrid_fusion_{architecture}"

    set_seed(seed)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = build_hybrid_model(
        sensor_checkpoint,
        architecture
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "Aucun paramètre HybridFusion entraînable."
        )

    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparameters["batch_size"],
        shuffle=True,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=hyperparameters["batch_size"],
        shuffle=False,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(
            get_value(
                f"{config_prefix}.scheduler_factor"
            )
        ),
        patience=int(
            get_value(
                f"{config_prefix}.scheduler_patience"
            )
        ),
        min_lr=float(
            get_value(
                f"{config_prefix}.min_learning_rate"
            )
        )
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

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = output_directory / "best_model.pt"
    history_path = output_directory / "history.csv"
    metrics_path = output_directory / "metrics.json"
    plot_path = output_directory / "training_curves.png"
    confusion_path = (
        output_directory / "validation_confusion_matrix.png"
    )

    history = []

    best_score = None
    best_metrics = None
    best_state = None
    best_epoch = 0

    epochs_without_improvement = 0

    # --------------------------------------------------------
    # MLFLOW CHILD RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name=f"HybridFusion_{architecture.upper()}_Seed_{seed}",
        nested=True
    ) as seed_run:

        mlflow.set_tags({
            "model": f"HybridFusion_{architecture.upper()}",
            "architecture": architecture,
            "fusion_strategy": "hybrid",
            "training.protocol": "multi_seed",
            "sensor_encoder_run_id": sensor_run_id,
            "seed.status": "running"
        })

        mlflow.log_params({
            "seed": seed,
            "architecture": architecture,
            "learning_rate": hyperparameters["learning_rate"],
            "batch_size": hyperparameters["batch_size"],
            "weight_decay": hyperparameters["weight_decay"],
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "max_epochs": max_epochs,
            "patience": patience,
            "gradient_clip": gradient_clip,
            "sensor_encoder_run_id": sensor_run_id,
            "device": str(DEVICE)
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
                gradient_clip=gradient_clip
            )

            validation_metrics = run_epoch(
                model=model,
                loader=validation_loader,
                criterion=criterion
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

                "learning_rate": current_lr
            }

            history.append(row)

            log_metrics(
                {
                    key: value
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch
            )

            # -----------------------------------------------
            # BEST EPOCH SELECTION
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
                best_metrics = validation_metrics.copy()
                best_epoch = epoch

                best_state = get_trainable_state_dict(
                    model
                )

                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

            print(
                f"[{architecture.upper()}] "
                f"Seed {seed} | "
                f"Epoch {epoch:03d}/{max_epochs} | "
                f"Train Loss={train_metrics['loss']:.4f} | "
                f"Val Loss={validation_metrics['loss']:.4f} | "
                f"Val F1={validation_metrics['f1_class_1']:.4f} | "
                f"Val BA={validation_metrics['balanced_accuracy']:.4f}"
            )

            # -----------------------------------------------
            # EARLY STOPPING
            # -----------------------------------------------

            if epochs_without_improvement >= patience:

                print(
                    f"Early stopping à l'époque {epoch} "
                    f"(seed={seed})."
                )
                break

        if best_state is None:
            raise RuntimeError(
                f"Aucun meilleur modèle obtenu pour seed {seed}."
            )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        checkpoint = {
            "architecture": f"HybridFusion_{architecture.upper()}",
            "fusion_strategy": "HybridFusion",
            "sensor_architecture": architecture,
            "fusion_state_dict": best_state,
            "sensor_encoder_run_id": sensor_run_id,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_validation_metrics": best_metrics,
            "hyperparameters": hyperparameters,
            "sensor_embedding_dim": 128,
            "report_embedding_dim": 384,
            "fusion_embedding_dim": 512,
            "n_classes": 2
        }

        torch.save(
            checkpoint,
            checkpoint_path
        )

        # ----------------------------------------------------
        # SAVE HISTORY AND FIGURES
        # ----------------------------------------------------

        save_history(
            history,
            history_path
        )

        save_training_plot(
            history,
            plot_path
        )

        save_confusion_matrix(
            best_metrics["confusion_matrix"],
            confusion_path,
            f"HybridFusion {architecture.upper()} - Seed {seed}"
        )

        result = {
            "seed": seed,
            "run_id": seed_run.info.run_id,
            "best_epoch": best_epoch,
            "epochs_trained": len(history),
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "hyperparameters": hyperparameters,
            "best_validation_metrics": best_metrics,
            "checkpoint_path": str(checkpoint_path)
        }

        save_json(
            result,
            metrics_path
        )

        # ----------------------------------------------------
        # MLFLOW ARTIFACTS
        # ----------------------------------------------------

        mlflow.log_artifact(
            str(checkpoint_path),
            "checkpoints"
        )

        mlflow.log_artifact(
            str(history_path),
            "history"
        )

        mlflow.log_artifact(
            str(metrics_path),
            "metrics"
        )

        mlflow.log_artifact(
            str(plot_path),
            "plots"
        )

        mlflow.log_artifact(
            str(confusion_path),
            "evaluation"
        )

        log_metrics(
            best_metrics,
            prefix="best_validation_"
        )

        mlflow.log_metric(
            "best_epoch",
            float(best_epoch)
        )

        mlflow.set_tag(
            "seed.status",
            "completed"
        )

    print("\nSEED COMPLETED")
    print("Seed:", seed)
    print("Best epoch:", best_epoch)
    print(
        "Validation F1:",
        best_metrics["f1_class_1"]
    )
    print(
        "Validation Balanced Accuracy:",
        best_metrics["balanced_accuracy"]
    )
    print("Checkpoint:", checkpoint_path)

    return result


# ============================================================
# MULTI-SEED SUMMARY
# ============================================================

def save_multi_seed_summary(
    architecture,
    seeds,
    results,
    hyperparameters,
    output_path
):

    metric_names = [
        "loss",
        "accuracy",
        "balanced_accuracy",
        "precision_class_1",
        "recall_class_1",
        "f1_class_1"
    ]

    summary = {
        "architecture": architecture,
        "fusion_strategy": "HybridFusion",
        "seeds": seeds,
        "number_of_seeds": len(seeds),
        "hyperparameters": hyperparameters,
        "results": results,
        "statistics": {}
    }

    for metric_name in metric_names:

        values = [
            result["best_validation_metrics"][metric_name]
            for result in results
        ]

        summary["statistics"][metric_name] = {
            "mean": float(np.mean(values)),
            "std": float(
                np.std(values, ddof=1)
                if len(values) > 1
                else 0.0
            ),
            "values": [
                float(value)
                for value in values
            ]
        }

    save_json(
        summary,
        output_path
    )

    return summary


# ============================================================
# MAIN MULTI-SEED
# ============================================================

def run_training_seeds(architecture):

    if architecture not in ("cnn", "lstm"):
        raise ValueError(
            "Architecture doit être cnn ou lstm."
        )

    config_prefix = f"training.hybrid_fusion_{architecture}"

    # --------------------------------------------------------
    # SEEDS
    # --------------------------------------------------------

    seeds = get_value(
        f"{config_prefix}.seeds"
    )

    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError(
            f"{config_prefix}.seeds doit être une liste non vide."
        )

    seeds = [int(seed) for seed in seeds]

    if len(seeds) != len(set(seeds)):
        raise ValueError(
            "La liste des seeds contient des doublons."
        )

    # --------------------------------------------------------
    # PATHS
    # --------------------------------------------------------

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

    output_directory = (
        output_root / "training_seed"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    # --------------------------------------------------------
    # HYPERPARAMETERS
    # --------------------------------------------------------

    hyperparameters = load_best_hyperparameters(
        output_root
    )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = FusionDataset(train_path)
    validation_dataset = FusionDataset(validation_path)

    print("\n" + "=" * 70)
    print(f"HYBRID FUSION MULTI-SEED - {architecture.upper()}")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Train:", train_path)
    print("Validation:", validation_path)
    print("Output:", output_directory)
    print("Seeds:", seeds)
    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    print("\nSelected hyperparameters:")
    print(json.dumps(
        hyperparameters,
        indent=4,
        ensure_ascii=False
    ))

    # --------------------------------------------------------
    # MLFLOW
    # --------------------------------------------------------

    tracking_uri = str(
        get_value("mlflow.tracking_uri")
    )

    base_experiment_name = str(
        get_value(
            f"mlflow.experiment.hybrid_fusion_{architecture}"
        )
    )

    experiment_name = (
        f"{base_experiment_name}_MultiSeed"
    )

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(
        experiment_name
    )

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    # --------------------------------------------------------
    # PRETRAINED SENSOR CHECKPOINT
    # --------------------------------------------------------

    sensor_checkpoint, sensor_run_id = (
        select_sensor_checkpoint(
            client,
            architecture
        )
    )

    all_results = []

    # --------------------------------------------------------
    # PARENT RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=f"HybridFusion_{architecture.upper()}_MultiSeed"
    ):

        mlflow.set_tags({
            "model": f"HybridFusion_{architecture.upper()}",
            "fusion_strategy": "hybrid",
            "training.protocol": "multi_seed",
            "selection_metric": "validation_f1_class_1",
            "sensor_encoder_run_id": sensor_run_id
        })

        mlflow.log_params({
            "architecture": architecture,
            "number_of_seeds": len(seeds),
            "seeds": str(seeds),
            "sensor_encoder_run_id": sensor_run_id,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "device": str(DEVICE)
        })

        mlflow.log_params(hyperparameters)

        # ----------------------------------------------------
        # TRAIN EACH SEED
        # ----------------------------------------------------

        for seed in seeds:

            print("\n" + "=" * 70)
            print(
                f"START SEED {seed} - {architecture.upper()}"
            )
            print("=" * 70)

            seed_directory = (
                output_directory / f"seed_{seed}"
            )

            result = train_one_seed(
                architecture=architecture,
                seed=seed,
                hyperparameters=hyperparameters,
                sensor_checkpoint=sensor_checkpoint,
                sensor_run_id=sensor_run_id,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                output_directory=seed_directory
            )

            all_results.append(result)

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        summary_path = (
            output_directory / "multi_seed_summary.json"
        )

        summary = save_multi_seed_summary(
            architecture=architecture,
            seeds=seeds,
            results=all_results,
            hyperparameters=hyperparameters,
            output_path=summary_path
        )

        mlflow.log_artifact(
            str(summary_path),
            "summary"
        )

        for metric_name, statistics in (
            summary["statistics"].items()
        ):

            mlflow.log_metric(
                f"mean_validation_{metric_name}",
                statistics["mean"]
            )

            mlflow.log_metric(
                f"std_validation_{metric_name}",
                statistics["std"]
            )

        # ----------------------------------------------------
        # FINAL SUMMARY
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print(
            f"HYBRID FUSION MULTI-SEED COMPLETED - "
            f"{architecture.upper()}"
        )
        print("=" * 70)

        for metric_name, statistics in (
            summary["statistics"].items()
        ):

            print(
                f"{metric_name:25s} "
                f"Mean={statistics['mean']:.6f} | "
                f"Std={statistics['std']:.6f}"
            )

        print("--------------------------------------")
        print("Seeds:", seeds)
        print("Summary:", summary_path)
        print("Output:", output_directory)
        print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    architecture = (
        sys.argv[1].lower()
        if len(sys.argv) > 1
        else "cnn"
    )

    run_training_seeds(architecture)
