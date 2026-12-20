
from pathlib import Path
import csv
import json
import pickle
import random
import itertools

import numpy as np
import torch
import torch.nn as nn
import mlflow
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

from src.common.config_loader import get_path, get_value
from src.fusion_v2.embeddings.sensor_encoder_lstm import SensorEncoder


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = get_path("fusion_v2.datasets.train")
VALIDATION_FILE = get_path("fusion_v2.datasets.validation")
TEST_FILE = get_path("fusion_v2.datasets.test")

OUTPUT_DIR = get_path("fusion_v2.models.sensor_only_lstm")

SEED = int(get_value("training.sensor_only.seed"))
EPOCHS = int(get_value("training.sensor_only.epochs"))
PATIENCE = int(get_value("training.sensor_only.patience"))

SCHEDULER_PATIENCE = int(
    get_value("training.sensor_only.scheduler_patience")
)

SEARCH_GRID = get_value("training.sensor_only.search_grid")

if not isinstance(SEARCH_GRID, dict):
    raise ValueError(
        "training.sensor_only.search_grid est invalide."
    )

for key in ("learning_rate", "batch_size", "weight_decay"):
    if not SEARCH_GRID.get(key):
        raise ValueError(
            f"Grille de recherche invalide : {key}"
        )

SEARCH_CONFIGS = [
    {
        "learning_rate": float(lr),
        "batch_size": int(batch),
        "weight_decay": float(wd),
    }
    for lr, batch, wd in itertools.product(
        SEARCH_GRID["learning_rate"],
        SEARCH_GRID["batch_size"],
        SEARCH_GRID["weight_decay"],
    )
]

SEQUENCE_LENGTH = int(
    get_value("fusion_v2.dimensions.sensor_sequence_length")
)

N_FEATURES = int(
    get_value("fusion_v2.dimensions.sensor_features")
)

EMBEDDING_DIM = int(
    get_value("fusion_v2.dimensions.sensor_embedding")
)

N_CLASSES = int(
    get_value("fusion_v2.dimensions.n_classes")
)

# Architecture LSTM
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
BIDIRECTIONAL = True

MLFLOW_TRACKING_URI = str(
    get_value("mlflow.tracking_uri")
)

MLFLOW_EXPERIMENT = str(
    get_value("mlflow.experiment.sensor_only_lstm")
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if "://" not in MLFLOW_TRACKING_URI:
    tracking_path = Path(MLFLOW_TRACKING_URI)

    if not tracking_path.is_absolute():
        tracking_path = PROJECT_ROOT / tracking_path

    MLFLOW_TRACKING_URI = str(tracking_path.resolve())


# ============================================================
# DEVICE
# ============================================================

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
# DATA LOADING
# ============================================================

def load_pickle(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}"
        )

    with path.open("rb") as file:
        data = pickle.load(file)

    if not isinstance(data, list):
        raise TypeError(
            f"Une liste d'échantillons est attendue dans {path.name}"
        )

    if not data:
        raise ValueError(
            f"Dataset vide : {path.name}"
        )

    return data


def prepare_dataset(samples, dataset_name):

    sensor_values = []
    feature_masks = []
    targets = []

    for index, sample in enumerate(samples):

        for field in (
            "sensor_values",
            "feature_mask",
            "target",
        ):
            if field not in sample:
                raise KeyError(
                    f"{dataset_name}, échantillon {index} : "
                    f"champ '{field}' absent."
                )

        values = np.asarray(
            sample["sensor_values"],
            dtype=np.float32,
        )

        mask = np.asarray(
            sample["feature_mask"],
            dtype=bool,
        )

        target = int(sample["target"])

        expected_shape = (
            SEQUENCE_LENGTH,
            N_FEATURES,
        )

        if values.shape != expected_shape:
            raise ValueError(
                f"{dataset_name}, échantillon {index} : "
                f"forme incorrecte {values.shape}, "
                f"attendue {expected_shape}."
            )

        if mask.shape != values.shape:
            raise ValueError(
                f"{dataset_name}, échantillon {index} : "
                "forme de feature_mask incorrecte."
            )

        if target not in range(N_CLASSES):
            raise ValueError(
                f"{dataset_name}, échantillon {index} : "
                f"target incorrect : {target}"
            )

        sensor_values.append(values)
        feature_masks.append(mask)
        targets.append(target)

    X = np.stack(sensor_values).astype(np.float32)
    M = np.stack(feature_masks).astype(bool)
    y = np.asarray(targets, dtype=np.int64)

    if not np.isfinite(X).all():

        count = int((~np.isfinite(X)).sum())

        print(
            f"[INFO] {dataset_name} : {count} valeurs "
            "non finies seront traitées par le LSTM SensorEncoder."
        )

    return (
        torch.from_numpy(X),
        torch.from_numpy(M),
        torch.from_numpy(y),
    )


def create_loader(
    tensors,
    batch_size,
    shuffle=False,
    generator=None,
):

    dataset = TensorDataset(*tensors)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        pin_memory=(DEVICE.type == "cuda"),
    )

    return dataset, loader


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(targets):

    counts = np.bincount(
        targets.numpy(),
        minlength=N_CLASSES,
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Une classe est absente du dataset : {counts}"
        )

    weights = counts.sum() / (
        N_CLASSES * counts
    )

    print("\nDISTRIBUTION DES CLASSES")
    print("------------------------------")
    print(f"NORMAL   (0) : {counts[0]}")
    print(f"ABNORMAL (1) : {counts[1]}")
    print(f"Poids         : {weights}")

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = np.zeros(
        (N_CLASSES, N_CLASSES),
        dtype=np.int64,
    )

    for true, pred in zip(y_true, y_pred):
        cm[int(true), int(pred)] += 1

    class_recalls = []
    class_f1s = []

    for class_id in range(N_CLASSES):

        tp = cm[class_id, class_id]
        fn = cm[class_id, :].sum() - tp
        fp = cm[:, class_id].sum() - tp

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0 else 0.0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0 else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        class_recalls.append(float(recall))
        class_f1s.append(float(f1))

    accuracy = float(np.mean(y_true == y_pred))

    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(class_recalls)),
        "macro_f1": float(np.mean(class_f1s)),
        "abnormal_precision": float(
            cm[1, 1] / cm[:, 1].sum()
            if cm[:, 1].sum() > 0 else 0.0
        ),
        "abnormal_recall": class_recalls[1],
        "confusion_matrix": cm.tolist(),
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    all_targets = []
    all_predictions = []

    with torch.no_grad():

        for values, masks, targets in loader:

            values = values.to(DEVICE)
            masks = masks.to(DEVICE)
            targets = targets.to(DEVICE)

            _, logits = model(values, masks)

            loss = criterion(logits, targets)

            total_loss += loss.item() * targets.size(0)

            predictions = torch.argmax(logits, dim=1)

            all_targets.extend(
                targets.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

    metrics = calculate_metrics(
        all_targets,
        all_predictions,
    )

    metrics["loss"] = total_loss / len(loader.dataset)

    return metrics


# ============================================================
# CSV AND JSON
# ============================================================

def save_history(history, output_file):

    if not history:
        raise ValueError(
            "Historique d'entraînement vide."
        )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys(),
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


# ============================================================
# GRAPHS
# ============================================================

def create_training_plots(history, output_dir):

    epochs = [
        row["epoch"]
        for row in history
    ]

    plot_files = []

    plots = [
        (
            "loss_curve.png",
            "train_loss",
            "val_loss",
            "Loss",
            "LSTM Sensor Encoder - Loss",
        ),
        (
            "balanced_accuracy_curve.png",
            "train_balanced_accuracy",
            "val_balanced_accuracy",
            "Balanced Accuracy",
            "LSTM Sensor Encoder - Balanced Accuracy",
        ),
        (
            "macro_f1_curve.png",
            "train_macro_f1",
            "val_macro_f1",
            "Macro F1",
            "LSTM Sensor Encoder - Macro F1",
        ),
        (
            "abnormal_recall_curve.png",
            "train_abnormal_recall",
            "val_abnormal_recall",
            "Abnormal Recall",
            "LSTM Sensor Encoder - Abnormal Recall",
        ),
    ]

    for filename, train_key, val_key, ylabel, title in plots:

        plt.figure(figsize=(10, 6))

        plt.plot(
            epochs,
            [row[train_key] for row in history],
            label="Train",
        )

        plt.plot(
            epochs,
            [row[val_key] for row in history],
            label="Validation",
        )

        plt.xlabel("Époque")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        output_file = output_dir / filename

        plt.savefig(
            output_file,
            dpi=150,
        )

        plt.close()

        plot_files.append(output_file)

    # Learning rate

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["learning_rate"] for row in history],
        label="Learning Rate",
    )

    plt.xlabel("Époque")
    plt.ylabel("Learning Rate")
    plt.title("LSTM Sensor Encoder - Learning Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    lr_file = output_dir / "learning_rate_curve.png"

    plt.savefig(
        lr_file,
        dpi=150,
    )

    plt.close()

    plot_files.append(lr_file)

    return plot_files


def create_confusion_matrix_plot(
    matrix,
    output_file,
    title,
):

    matrix = np.asarray(matrix)

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    class_names = [
        "NORMAL",
        "ABNORMAL",
    ]

    plt.xticks(
        range(N_CLASSES),
        class_names,
    )

    plt.yticks(
        range(N_CLASSES),
        class_names,
    )

    plt.xlabel("Prédiction")
    plt.ylabel("Valeur réelle")

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):

            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=150,
    )

    plt.close()


# ============================================================
# MLFLOW
# ============================================================

def configure_mlflow():

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT
    )


def log_epoch_metrics(row):

    metrics = {
        key: float(value)
        for key, value in row.items()
        if key != "epoch"
    }

    mlflow.log_metrics(
        metrics,
        step=int(row["epoch"]),
    )


# ============================================================
# MODEL FACTORY
# ============================================================

def create_model():

    return SensorEncoder(
        n_features=N_FEATURES,
        embedding_dim=EMBEDDING_DIM,
        n_classes=N_CLASSES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)


# ============================================================
# TRAINING EXPERIMENT
# ============================================================

def train_experiment(
    experiment_name,
    train_samples,
    validation_tensors,
    hyperparameters,
    variant_name,
    trial_number,
):

    print("\n")
    print("=" * 70)
    print(f"EXPERIENCE : {experiment_name}")
    print(f"VARIANT : {variant_name}")
    print(f"TRIAL : {trial_number}/{len(SEARCH_CONFIGS)}")
    print(f"ARCHITECTURE : Bidirectional LSTM")
    print(f"HYPERPARAMETERS : {hyperparameters}")
    print("=" * 70)

    set_seed(SEED)

    batch_size = hyperparameters["batch_size"]
    learning_rate = hyperparameters["learning_rate"]
    weight_decay = hyperparameters["weight_decay"]

    X_train, M_train, y_train = prepare_dataset(
        train_samples,
        experiment_name,
    )

    X_val, M_val, y_val = validation_tensors

    class_weights = calculate_class_weights(y_train)

    train_tensors = (
        X_train,
        M_train,
        y_train,
    )

    train_dataset, train_loader = create_loader(
        train_tensors,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    _, train_eval_loader = create_loader(
        train_tensors,
        batch_size=batch_size,
        shuffle=False,
    )

    validation_dataset, validation_loader = create_loader(
        (X_val, M_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )

    model = create_model()

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=SCHEDULER_PATIENCE,
    )

    experiment_dir = OUTPUT_DIR / experiment_name
    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_checkpoint = (
        experiment_dir / "best_model.pt"
    )

    history = []

    best_balanced_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    epochs_without_improvement = 0

    with mlflow.start_run(
        run_name=experiment_name
    ) as run:

        run_id = run.info.run_id

        mlflow.set_tags({
            "model": "SensorEncoder_LSTM",
            "architecture": "Bidirectional_LSTM",
            "modality": "sensor",
            "training_variant": variant_name,
            "trial_number": str(trial_number),
            "selection_metric": "validation_balanced_accuracy",
        })

        mlflow.log_params({
            "architecture": "Bidirectional_LSTM",
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "bidirectional": BIDIRECTIONAL,
            "dropout": DROPOUT,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "early_stopping_patience": PATIENCE,
            "scheduler_patience": SCHEDULER_PATIENCE,
            "sequence_length": SEQUENCE_LENGTH,
            "n_features": N_FEATURES,
            "embedding_dim": EMBEDDING_DIM,
            "n_classes": N_CLASSES,
            "optimizer": "AdamW",
            "scheduler": "ReduceLROnPlateau",
            "loss_function": "WeightedCrossEntropyLoss",
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "search_total_configurations": len(SEARCH_CONFIGS),
        })

        # ----------------------------------------------------
        # EPOCH LOOP
        # ----------------------------------------------------

        for epoch in range(1, EPOCHS + 1):

            model.train()

            running_loss = 0.0

            for values, masks, targets in train_loader:

                values = values.to(DEVICE)
                masks = masks.to(DEVICE)
                targets = targets.to(DEVICE)

                optimizer.zero_grad(
                    set_to_none=True
                )

                _, logits = model(
                    values,
                    masks,
                )

                loss = criterion(
                    logits,
                    targets,
                )

                loss.backward()

                optimizer.step()

                running_loss += (
                    loss.item() * targets.size(0)
                )

            train_loss = (
                running_loss / len(train_dataset)
            )

            train_metrics = evaluate(
                model,
                train_eval_loader,
                criterion,
            )

            val_metrics = evaluate(
                model,
                validation_loader,
                criterion,
            )

            scheduler.step(
                val_metrics["loss"]
            )

            current_lr = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_metrics["accuracy"],
                "train_balanced_accuracy": train_metrics[
                    "balanced_accuracy"
                ],
                "train_macro_f1": train_metrics["macro_f1"],
                "train_abnormal_precision": train_metrics[
                    "abnormal_precision"
                ],
                "train_abnormal_recall": train_metrics[
                    "abnormal_recall"
                ],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_accuracy": val_metrics[
                    "balanced_accuracy"
                ],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_abnormal_precision": val_metrics[
                    "abnormal_precision"
                ],
                "val_abnormal_recall": val_metrics[
                    "abnormal_recall"
                ],
                "learning_rate": current_lr,
            }

            history.append(row)

            log_epoch_metrics(row)

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Train BA: {train_metrics['balanced_accuracy']:.4f} | "
                f"Val BA: {val_metrics['balanced_accuracy']:.4f} | "
                f"Val F1: {val_metrics['macro_f1']:.4f} | "
                f"Val Recall: {val_metrics['abnormal_recall']:.4f}"
            )

            # -----------------------------------------------
            # BEST CHECKPOINT
            # -----------------------------------------------

            current_score = val_metrics[
                "balanced_accuracy"
            ]

            improved = (
                current_score > best_balanced_accuracy
                or (
                    np.isclose(
                        current_score,
                        best_balanced_accuracy,
                    )
                    and val_metrics["loss"] < best_val_loss
                )
            )

            if improved:

                best_balanced_accuracy = current_score
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch

                epochs_without_improvement = 0

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "architecture": "Bidirectional_LSTM",
                        "hidden_size": HIDDEN_SIZE,
                        "num_layers": NUM_LAYERS,
                        "bidirectional": BIDIRECTIONAL,
                        "dropout": DROPOUT,
                        "embedding_dim": EMBEDDING_DIM,
                        "n_features": N_FEATURES,
                        "sequence_length": SEQUENCE_LENGTH,
                        "n_classes": N_CLASSES,
                        "experiment": experiment_name,
                        "validation_metrics": val_metrics,
                        "class_weights": class_weights.cpu().tolist(),
                        "seed": SEED,
                        "hyperparameters": hyperparameters,
                        "variant": variant_name,
                    },
                    best_checkpoint,
                )

                print(
                    f"  -> Meilleur checkpoint sauvegardé "
                    f"(époque {epoch})"
                )

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:

                print(
                    f"\nEarly stopping à l'époque {epoch}."
                )

                break

        # ----------------------------------------------------
        # LOAD BEST CHECKPOINT
        # ----------------------------------------------------

        checkpoint = torch.load(
            best_checkpoint,
            map_location=DEVICE,
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        best_metrics = evaluate(
            model,
            validation_loader,
            criterion,
        )

        # ----------------------------------------------------
        # SAVE HISTORY AND METRICS
        # ----------------------------------------------------

        history_file = (
            experiment_dir / "history.csv"
        )

        save_history(
            history,
            history_file,
        )

        metrics_file = (
            experiment_dir / "metrics.json"
        )

        results = {
            "experiment": experiment_name,
            "run_id": run_id,
            "architecture": "Bidirectional_LSTM",
            "lstm_config": {
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "bidirectional": BIDIRECTIONAL,
                "dropout": DROPOUT,
            },
            "variant": variant_name,
            "trial_number": trial_number,
            "hyperparameters": hyperparameters,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "class_distribution": {
                "normal": int((y_train == 0).sum()),
                "abnormal": int((y_train == 1).sum()),
            },
            "class_weights": class_weights.cpu().tolist(),
            "validation_metrics": best_metrics,
            "checkpoint": str(best_checkpoint),
        }

        save_json(
            results,
            metrics_file,
        )

        # ----------------------------------------------------
        # SAVE GRAPHS
        # ----------------------------------------------------

        plot_files = create_training_plots(
            history,
            experiment_dir,
        )

        confusion_file = (
            experiment_dir / "validation_confusion_matrix.png"
        )

        create_confusion_matrix_plot(
            best_metrics["confusion_matrix"],
            confusion_file,
            f"Validation - LSTM - {experiment_name}",
        )

        # ----------------------------------------------------
        # LOG ARTIFACTS
        # ----------------------------------------------------

        mlflow.log_metric(
            "best_epoch",
            float(best_epoch),
        )

        for metric_name, metric_value in best_metrics.items():

            if metric_name != "confusion_matrix":

                mlflow.log_metric(
                    f"best_validation_{metric_name}",
                    float(metric_value),
                )

        mlflow.log_artifact(
            str(best_checkpoint)
        )

        mlflow.log_artifact(
            str(history_file)
        )

        mlflow.log_artifact(
            str(metrics_file)
        )

        mlflow.log_artifact(
            str(confusion_file)
        )

        for plot_file in plot_files:
            mlflow.log_artifact(
                str(plot_file)
            )

        print("\nEXPERIENCE TERMINEE")
        print("------------------------------")
        print(f"Architecture : Bidirectional LSTM")
        print(f"Best epoch : {best_epoch}")
        print(
            f"Validation Balanced Accuracy : "
            f"{best_metrics['balanced_accuracy']:.4f}"
        )
        print(
            f"Validation Macro F1 : "
            f"{best_metrics['macro_f1']:.4f}"
        )
        print(
            f"Validation Abnormal Recall : "
            f"{best_metrics['abnormal_recall']:.4f}"
        )
        print(
            f"Validation Loss : "
            f"{best_metrics['loss']:.4f}"
        )
        print(f"MLflow Run ID : {run_id}")

    return results


# ============================================================
# HYPERPARAMETER SEARCH
# ============================================================

def run_hyperparameter_search(
    variant_name,
    train_samples,
    validation_tensors,
):

    all_results = []

    print("\n")
    print("#" * 70)
    print(f"RECHERCHE LSTM : {variant_name}")
    print(
        f"Nombre de configurations : {len(SEARCH_CONFIGS)}"
    )
    print("#" * 70)

    for index, hyperparameters in enumerate(
        SEARCH_CONFIGS,
        start=1,
    ):

        experiment_name = (
            f"{variant_name}_trial_{index:02d}"
        )

        print("\n")
        print("-" * 70)
        print(
            f"CONFIGURATION {index}/{len(SEARCH_CONFIGS)}"
        )
        print(hyperparameters)
        print("-" * 70)

        result = train_experiment(
            experiment_name=experiment_name,
            train_samples=train_samples,
            validation_tensors=validation_tensors,
            hyperparameters=hyperparameters,
            variant_name=variant_name,
            trial_number=index,
        )

        all_results.append(result)

    if not all_results:
        raise RuntimeError(
            "Aucun résultat produit par la recherche LSTM."
        )

    # --------------------------------------------------------
    # SELECT BEST CONFIGURATION
    # --------------------------------------------------------

    best_result = max(
        all_results,
        key=lambda result: (
            result["validation_metrics"]["balanced_accuracy"],
            -result["validation_metrics"]["loss"],
        ),
    )

    search_results = {
        "architecture": "Bidirectional_LSTM",
        "variant": variant_name,
        "number_of_trials": len(all_results),
        "selection_metric": "validation_balanced_accuracy",
        "tie_breaker": "validation_loss",
        "best_result": best_result,
        "all_results": all_results,
    }

    results_file = (
        OUTPUT_DIR / f"{variant_name}_search_results.json"
    )

    save_json(
        search_results,
        results_file,
    )

    # Log global search results in the selected run.
    with mlflow.start_run(
        run_id=best_result["run_id"]
    ):
        mlflow.log_artifact(
            str(results_file)
        )

    print("\n")
    print("=" * 70)
    print(f"BEST LSTM CONFIGURATION : {variant_name}")
    print("=" * 70)
    print(f"Run : {best_result['experiment']}")
    print(
        f"Hyperparameters : {best_result['hyperparameters']}"
    )
    print(
        "Validation Balanced Accuracy : "
        f"{best_result['validation_metrics']['balanced_accuracy']:.4f}"
    )
    print(
        "Validation Macro F1 : "
        f"{best_result['validation_metrics']['macro_f1']:.4f}"
    )
    print(
        "Validation Abnormal Recall : "
        f"{best_result['validation_metrics']['abnormal_recall']:.4f}"
    )
    print(
        "Validation Loss : "
        f"{best_result['validation_metrics']['loss']:.4f}"
    )

    return best_result


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

def evaluate_best_experiment(
    best_result,
    test_tensors,
):

    experiment_name = best_result["experiment"]

    experiment_dir = (
        OUTPUT_DIR / experiment_name
    )

    checkpoint_file = (
        experiment_dir / "best_model.pt"
    )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=DEVICE,
        weights_only=True,
    )

    if checkpoint["architecture"] != "Bidirectional_LSTM":
        raise ValueError(
            "Le checkpoint chargé n'est pas un modèle LSTM."
        )

    hyperparameters = checkpoint["hyperparameters"]

    X_test, M_test, y_test = test_tensors

    test_dataset, test_loader = create_loader(
        (X_test, M_test, y_test),
        batch_size=hyperparameters["batch_size"],
        shuffle=False,
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    class_weights = torch.tensor(
        checkpoint["class_weights"],
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    # Test évalué après sélection sur Validation.
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
    )

    test_results = {
        "architecture": "Bidirectional_LSTM",
        "selected_experiment": experiment_name,
        "hyperparameters": hyperparameters,
        "lstm_config": {
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "bidirectional": BIDIRECTIONAL,
            "dropout": DROPOUT,
        },
        "best_epoch": best_result["best_epoch"],
        "test_samples": len(test_dataset),
        "test_metrics": test_metrics,
    }

    test_file = (
        experiment_dir / "test_metrics.json"
    )

    save_json(
        test_results,
        test_file,
    )

    confusion_file = (
        experiment_dir / "test_confusion_matrix.png"
    )

    create_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        confusion_file,
        f"Test - LSTM - {experiment_name}",
    )

    # Ajouter les résultats Test au run MLflow sélectionné.
    with mlflow.start_run(
        run_id=best_result["run_id"]
    ):

        for metric_name, metric_value in test_metrics.items():

            if metric_name != "confusion_matrix":

                mlflow.log_metric(
                    f"test_{metric_name}",
                    float(metric_value),
                )

        mlflow.log_artifact(
            str(test_file)
        )

        mlflow.log_artifact(
            str(confusion_file)
        )

    return test_results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("SENSOR ENCODER LSTM - HYPERPARAMETER SEARCH")
    print("=" * 70)

    print(f"Architecture : Bidirectional LSTM")
    print(f"Hidden size : {HIDDEN_SIZE}")
    print(f"Layers : {NUM_LAYERS}")
    print(f"Dropout : {DROPOUT}")
    print(f"Device : {DEVICE}")

    if DEVICE.type == "cuda":
        print(
            f"GPU : {torch.cuda.get_device_name(0)}"
        )

    print(f"Train : {TRAIN_FILE}")
    print(f"Validation : {VALIDATION_FILE}")
    print(f"Test : {TEST_FILE}")
    print(f"Output : {OUTPUT_DIR}")
    print(f"MLflow : {MLFLOW_TRACKING_URI}")
    print(f"MLflow Experiment : {MLFLOW_EXPERIMENT}")

    print("\nSEARCH GRID")
    print("------------------------------")

    for key, values in SEARCH_GRID.items():
        print(f"{key} : {values}")

    print(
        f"\nConfigurations par catégorie : "
        f"{len(SEARCH_CONFIGS)}"
    )

    print(
        f"Nombre total d'entraînements : "
        f"{len(SEARCH_CONFIGS) * 2}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_mlflow()

    # --------------------------------------------------------
    # LOAD TRAIN AND VALIDATION
    # --------------------------------------------------------

    train_samples = load_pickle(
        TRAIN_FILE
    )

    validation_samples = load_pickle(
        VALIDATION_FILE
    )

    print("\nDATASETS CHARGES")
    print("------------------------------")
    print(f"Train total : {len(train_samples)}")
    print(f"Validation : {len(validation_samples)}")

    # --------------------------------------------------------
    # AUGMENTATION AUDIT
    # --------------------------------------------------------

    if not all(
        "is_augmented" in sample
        for sample in train_samples
    ):
        raise ValueError(
            "is_augmented est absent d'au moins un échantillon "
            "du train_augmented.pkl."
        )

    original_samples = [
        sample
        for sample in train_samples
        if not bool(sample["is_augmented"])
    ]

    augmented_samples = [
        sample
        for sample in train_samples
        if bool(sample["is_augmented"])
    ]

    print("\nAUDIT AUGMENTATION")
    print("------------------------------")
    print(
        f"Échantillons originaux : {len(original_samples)}"
    )
    print(
        f"Échantillons augmentés : {len(augmented_samples)}"
    )

    if not original_samples:
        raise ValueError(
            "Aucun échantillon original trouvé."
        )

    if not augmented_samples:
        raise ValueError(
            "Aucun échantillon augmenté trouvé."
        )

    # --------------------------------------------------------
    # PREPARE VALIDATION
    # --------------------------------------------------------

    validation_tensors = prepare_dataset(
        validation_samples,
        "VALIDATION",
    )

    # --------------------------------------------------------
    # SEARCH 1 : ORIGINAL ONLY
    # --------------------------------------------------------

    best_simple = run_hyperparameter_search(
        variant_name="simple_original_only",
        train_samples=original_samples,
        validation_tensors=validation_tensors,
    )

    # --------------------------------------------------------
    # SEARCH 2 : ORIGINAL + AUGMENTED
    # --------------------------------------------------------

    best_augmented = run_hyperparameter_search(
        variant_name="augmented_original_plus_augmented",
        train_samples=train_samples,
        validation_tensors=validation_tensors,
    )

    # --------------------------------------------------------
    # SAVE SELECTED MODELS
    # --------------------------------------------------------

    selected_models = {
        "architecture": "Bidirectional_LSTM",
        "best_simple": best_simple,
        "best_augmented": best_augmented,
    }

    selected_file = (
        OUTPUT_DIR / "selected_models.json"
    )

    save_json(
        selected_models,
        selected_file,
    )

    # --------------------------------------------------------
    # LOAD TEST ONLY AFTER BOTH SELECTIONS
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("SELECTION LSTM TERMINEE")
    print("=" * 70)

    print(
        f"Best Simple : {best_simple['experiment']}"
    )

    print(
        f"Best Augmented : {best_augmented['experiment']}"
    )

    print(
        "\nChargement du jeu Test pour l'évaluation finale..."
    )

    test_samples = load_pickle(
        TEST_FILE
    )

    test_tensors = prepare_dataset(
        test_samples,
        "TEST",
    )

    # --------------------------------------------------------
    # FINAL TEST : SIMPLE
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST FINAL - BEST LSTM SIMPLE MODEL")
    print("=" * 70)

    simple_test = evaluate_best_experiment(
        best_simple,
        test_tensors,
    )

    # --------------------------------------------------------
    # FINAL TEST : AUGMENTED
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST FINAL - BEST LSTM AUGMENTED MODEL")
    print("=" * 70)

    augmented_test = evaluate_best_experiment(
        best_augmented,
        test_tensors,
    )

    # --------------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------------

    final_comparison = {
        "architecture": "Bidirectional_LSTM",
        "best_simple": {
            "selected_experiment": best_simple,
            "test_results": simple_test,
        },
        "best_augmented": {
            "selected_experiment": best_augmented,
            "test_results": augmented_test,
        },
    }

    comparison_file = (
        OUTPUT_DIR / "final_hyperparameter_comparison.json"
    )

    save_json(
        final_comparison,
        comparison_file,
    )

    # Log final comparison in both selected MLflow runs.
    for selected_result in (
        best_simple,
        best_augmented,
    ):

        with mlflow.start_run(
            run_id=selected_result["run_id"]
        ):
            mlflow.log_artifact(
                str(comparison_file)
            )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("COMPARAISON FINALE DES DEUX MEILLEURS MODELES LSTM")
    print("=" * 70)

    for name, selected_result, test_result in [
        ("SIMPLE", best_simple, simple_test),
        ("AUGMENTED", best_augmented, augmented_test),
    ]:

        metrics = test_result["test_metrics"]

        print(f"\n{name}")
        print(
            f"Experiment : {selected_result['experiment']}"
        )
        print(
            f"Hyperparameters : {selected_result['hyperparameters']}"
        )
        print(
            f"Best epoch : {selected_result['best_epoch']}"
        )

        print(
            f"Test Accuracy : {metrics['accuracy']:.4f}"
        )

        print(
            f"Test Balanced Accuracy : "
            f"{metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Test Macro F1 : {metrics['macro_f1']:.4f}"
        )

        print(
            f"Test Abnormal Recall : "
            f"{metrics['abnormal_recall']:.4f}"
        )

    print("\nFICHIERS RESULTATS")
    print("------------------------------")

    print(
        OUTPUT_DIR / "simple_original_only_search_results.json"
    )

    print(
        OUTPUT_DIR / "augmented_original_plus_augmented_search_results.json"
    )

    print(
        OUTPUT_DIR / "selected_models.json"
    )

    print(comparison_file)

    print("\nLSTM HYPERPARAMETER SEARCH FINISHED")


if __name__ == "__main__":
    main()
