
from pathlib import Path
import json
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
import mlflow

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

SELECTED_MODELS_FILE = OUTPUT_DIR / "selected_models.json"

SEED_LIST = get_value("training.sensor_only.seeds")

if not isinstance(SEED_LIST, list) or len(SEED_LIST) < 3:
    raise ValueError(
        "training.sensor_only.seeds doit contenir au moins 3 seeds."
    )

SEED_LIST = [int(seed) for seed in SEED_LIST]

if len(set(SEED_LIST)) != len(SEED_LIST):
    raise ValueError("Les seeds doivent être uniques.")

EPOCHS = int(get_value("training.sensor_only.epochs"))
PATIENCE = int(get_value("training.sensor_only.patience"))

SCHEDULER_PATIENCE = int(
    get_value("training.sensor_only.scheduler_patience")
)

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

# Architecture LSTM : identique à la recherche initiale.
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

# Répertoire spécifique aux expériences multi-seeds.
SEED_OUTPUT_DIR = OUTPUT_DIR / "training_seed"

# Expérience MLflow distincte de la recherche initiale.
MULTI_SEED_EXPERIMENT = f"{MLFLOW_EXPERIMENT}_MultiSeed"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

METRIC_NAMES = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "abnormal_precision",
    "abnormal_recall",
    "loss",
]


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

def save_json(data, output_file):

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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


def load_json(input_file):

    if not input_file.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {input_file}"
        )

    with input_file.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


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
            f"Une liste d'échantillons est attendue dans {path.name}."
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
                f"target incorrect : {target}."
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
            f"[INFO] {dataset_name} : {count} valeurs non finies."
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
            f"Une classe est absente du dataset : {counts}."
        )

    weights = counts.sum() / (
        N_CLASSES * counts
    )

    print("\nDISTRIBUTION DES CLASSES")
    print("------------------------------")

    for class_id, count in enumerate(counts):
        print(f"Classe {class_id} : {count}")

    print(f"Poids : {weights}")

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

    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(np.mean(class_recalls)),
        "macro_f1": float(np.mean(class_f1s)),
        "abnormal_precision": float(
            cm[1, 1] / cm[:, 1].sum()
            if cm[:, 1].sum() > 0 else 0.0
        ),
        "abnormal_recall": float(class_recalls[1]),
        "confusion_matrix": cm.tolist(),
    }


# ============================================================
# MODEL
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

            total_loss += (
                loss.item() * targets.size(0)
            )

            predictions = torch.argmax(
                logits,
                dim=1,
            )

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

    metrics["loss"] = (
        total_loss / len(loader.dataset)
    )

    return metrics


# ============================================================
# MLFLOW
# ============================================================

def configure_mlflow():

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        MULTI_SEED_EXPERIMENT
    )


# ============================================================
# TRAIN ONE SEED
# ============================================================

def train_one_seed(
    variant_name,
    train_samples,
    validation_tensors,
    hyperparameters,
    seed,
    parent_run_id,
):

    print("\n")
    print("=" * 70)
    print(f"LSTM MULTI-SEED : {variant_name}")
    print(f"SEED : {seed}")
    print(f"HYPERPARAMETERS : {hyperparameters}")
    print("=" * 70)

    set_seed(seed)

    batch_size = int(
        hyperparameters["batch_size"]
    )

    learning_rate = float(
        hyperparameters["learning_rate"]
    )

    weight_decay = float(
        hyperparameters["weight_decay"]
    )

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    X_train, M_train, y_train = prepare_dataset(
        train_samples,
        f"TRAIN_{variant_name}",
    )

    X_val, M_val, y_val = validation_tensors

    class_weights = calculate_class_weights(
        y_train
    )

    train_tensors = (
        X_train,
        M_train,
        y_train,
    )

    train_dataset, train_loader = create_loader(
        train_tensors,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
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

    # --------------------------------------------------------
    # MODEL AND OPTIMIZER
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    seed_dir = (
        SEED_OUTPUT_DIR
        / variant_name
        / f"seed_{seed}"
    )

    seed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_checkpoint = seed_dir / "best_model.pt"
    metrics_file = seed_dir / "metrics.json"

    best_balanced_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    epochs_without_improvement = 0
    history = []

    run_name = f"{variant_name}_seed_{seed}"

    # --------------------------------------------------------
    # MLFLOW RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name=run_name,
        nested=True,
    ) as run:

        run_id = run.info.run_id

        mlflow.set_tags({
            "model": "SensorEncoder_LSTM",
            "architecture": "Bidirectional_LSTM",
            "modality": "sensor",
            "training_variant": variant_name,
            "seed": str(seed),
            "experiment_type": "multi_seed",
            "selection_metric": "validation_balanced_accuracy",
        })

        mlflow.log_params({
            "architecture": "Bidirectional_LSTM",
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "bidirectional": BIDIRECTIONAL,
            "dropout": DROPOUT,
            "seed": seed,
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
            "source": "selected_models.json",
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
                "train_balanced_accuracy": train_metrics["balanced_accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "train_abnormal_precision": train_metrics["abnormal_precision"],
                "train_abnormal_recall": train_metrics["abnormal_recall"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_abnormal_precision": val_metrics["abnormal_precision"],
                "val_abnormal_recall": val_metrics["abnormal_recall"],
                "learning_rate": current_lr,
            }

            history.append(row)

            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch,
            )

            print(
                f"Seed {seed} | "
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val BA: {val_metrics['balanced_accuracy']:.4f} | "
                f"Val F1: {val_metrics['macro_f1']:.4f} | "
                f"Val Recall: {val_metrics['abnormal_recall']:.4f}"
            )

            # -----------------------------------------------
            # CHECKPOINT SELECTION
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
                        "experiment": run_name,
                        "validation_metrics": val_metrics,
                        "class_weights": class_weights.cpu().tolist(),
                        "seed": seed,
                        "hyperparameters": hyperparameters,
                        "variant": variant_name,
                    },
                    best_checkpoint,
                )

                print(
                    f"  -> Meilleur checkpoint sauvegardé "
                    f"(époque {epoch})."
                )

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:

                print(
                    f"\nEarly stopping à l'époque {epoch}."
                )

                break

        # ----------------------------------------------------
        # RELOAD BEST CHECKPOINT
        # ----------------------------------------------------

        checkpoint = torch.load(
            best_checkpoint,
            map_location=DEVICE,
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        best_validation_metrics = evaluate(
            model,
            validation_loader,
            criterion,
        )

        # ----------------------------------------------------
        # SAVE TRAINING METRICS
        # ----------------------------------------------------

        results = {
            "architecture": "Bidirectional_LSTM",
            "variant": variant_name,
            "seed": seed,
            "run_id": run_id,
            "hyperparameters": hyperparameters,
            "lstm_config": {
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "bidirectional": BIDIRECTIONAL,
                "dropout": DROPOUT,
            },
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "class_distribution": {
                "normal": int((y_train == 0).sum()),
                "abnormal": int((y_train == 1).sum()),
            },
            "class_weights": class_weights.cpu().tolist(),
            "validation_metrics": best_validation_metrics,
            "test_metrics": None,
            "checkpoint": str(best_checkpoint),
        }

        save_json(
            results,
            metrics_file,
        )

        # Historique CSV
        history_file = seed_dir / "history.csv"

        if history:

            import csv

            with history_file.open(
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

        mlflow.log_metric(
            "best_epoch",
            float(best_epoch),
        )

        for metric_name, metric_value in best_validation_metrics.items():

            if metric_name != "confusion_matrix":

                mlflow.log_metric(
                    f"best_validation_{metric_name}",
                    float(metric_value),
                )

        mlflow.log_artifact(
            str(best_checkpoint)
        )

        mlflow.log_artifact(
            str(metrics_file)
        )

        mlflow.log_artifact(
            str(history_file)
        )

        print("\nENTRAINEMENT TERMINE")
        print(f"Seed : {seed}")
        print(f"Best epoch : {best_epoch}")
        print(
            f"Validation BA : "
            f"{best_validation_metrics['balanced_accuracy']:.4f}"
        )
        print(f"MLflow Run ID : {run_id}")

    return {
        "variant": variant_name,
        "seed": seed,
        "run_id": run_id,
        "hyperparameters": hyperparameters,
        "best_epoch": best_epoch,
        "checkpoint": str(best_checkpoint),
        "metrics_file": str(metrics_file),
        "class_weights": class_weights.cpu().tolist(),
    }


# ============================================================
# TEST EVALUATION
# ============================================================

def evaluate_seed_on_test(
    training_result,
    test_tensors,
):

    variant_name = training_result["variant"]
    seed = training_result["seed"]

    checkpoint_file = Path(
        training_result["checkpoint"]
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

    hyperparameters = training_result["hyperparameters"]

    X_test, M_test, y_test = test_tensors

    test_dataset, test_loader = create_loader(
        (X_test, M_test, y_test),
        batch_size=int(hyperparameters["batch_size"]),
        shuffle=False,
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    class_weights = torch.tensor(
        training_result["class_weights"],
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    # Test utilisé uniquement après la sélection du checkpoint.
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
    )

    metrics_file = Path(
        training_result["metrics_file"]
    )

    results = load_json(metrics_file)

    results["test_samples"] = len(test_dataset)
    results["test_metrics"] = test_metrics

    save_json(
        results,
        metrics_file,
    )

    # --------------------------------------------------------
    # MLFLOW TEST METRICS
    # --------------------------------------------------------

    with mlflow.start_run(
        run_id=training_result["run_id"]
    ):

        for metric_name, metric_value in test_metrics.items():

            if metric_name != "confusion_matrix":

                mlflow.log_metric(
                    f"test_{metric_name}",
                    float(metric_value),
                )

        mlflow.log_artifact(
            str(metrics_file)
        )

    print("\nTEST TERMINE")
    print(f"Variant : {variant_name}")
    print(f"Seed : {seed}")
    print(
        f"Test Accuracy : {test_metrics['accuracy']:.4f}"
    )
    print(
        f"Test Balanced Accuracy : "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"Test Macro F1 : {test_metrics['macro_f1']:.4f}"
    )
    print(
        f"Test Abnormal Recall : "
        f"{test_metrics['abnormal_recall']:.4f}"
    )

    return test_metrics


# ============================================================
# MULTI-SEED SUMMARY
# ============================================================

def calculate_seed_summary(results):

    summary = {}

    for variant_name in (
        "simple_original_only",
        "augmented_original_plus_augmented",
    ):

        variant_results = [
            result
            for result in results
            if result["variant"] == variant_name
        ]

        summary[variant_name] = {
            "number_of_seeds": len(variant_results),
            "seeds": [
                result["seed"]
                for result in variant_results
            ],
            "metrics": {},
        }

        for metric_name in METRIC_NAMES:

            values = [
                result["test_metrics"][metric_name]
                for result in variant_results
            ]

            summary[variant_name]["metrics"][metric_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "individual_values": [
                    float(value)
                    for value in values
                ],
            }

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("SENSOR ENCODER LSTM - MULTI-SEED TRAINING")
    print("=" * 70)

    print(f"Architecture : Bidirectional LSTM")
    print(f"Hidden size : {HIDDEN_SIZE}")
    print(f"Layers : {NUM_LAYERS}")
    print(f"Dropout : {DROPOUT}")
    print(f"Device : {DEVICE}")
    print(f"Seeds : {SEED_LIST}")

    if DEVICE.type == "cuda":
        print(
            f"GPU : {torch.cuda.get_device_name(0)}"
        )

    print(f"Train : {TRAIN_FILE}")
    print(f"Validation : {VALIDATION_FILE}")
    print(f"Test : {TEST_FILE}")
    print(f"Selected models : {SELECTED_MODELS_FILE}")
    print(f"Output : {SEED_OUTPUT_DIR}")
    print(f"MLflow : {MLFLOW_TRACKING_URI}")
    print(f"MLflow experiment : {MULTI_SEED_EXPERIMENT}")

    # --------------------------------------------------------
    # CHECK SELECTED HYPERPARAMETERS
    # --------------------------------------------------------

    selected_models = load_json(
        SELECTED_MODELS_FILE
    )

    if selected_models.get("architecture") != "Bidirectional_LSTM":
        raise ValueError(
            "selected_models.json ne correspond pas au modèle LSTM."
        )

    variants = {
        "simple_original_only": selected_models.get("best_simple"),
        "augmented_original_plus_augmented": selected_models.get("best_augmented"),
    }

    for variant_name, selected in variants.items():

        if not isinstance(selected, dict):
            raise ValueError(
                f"Résultat absent pour {variant_name} dans selected_models.json."
            )

        hyperparameters = selected.get("hyperparameters")

        if not isinstance(hyperparameters, dict):
            raise ValueError(
                f"Hyperparamètres absents pour {variant_name}."
            )

        for key in (
            "learning_rate",
            "batch_size",
            "weight_decay",
        ):

            if key not in hyperparameters:
                raise ValueError(
                    f"Hyperparamètre '{key}' absent pour {variant_name}."
                )

    print("\nHYPERPARAMETRES SELECTIONNES")
    print("------------------------------")

    for variant_name, selected in variants.items():

        print(f"\n{variant_name}")
        print(selected["hyperparameters"])

    # --------------------------------------------------------
    # OUTPUT AND MLFLOW
    # --------------------------------------------------------

    SEED_OUTPUT_DIR.mkdir(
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
            "du dataset train."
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
    print(f"Échantillons originaux : {len(original_samples)}")
    print(f"Échantillons augmentés : {len(augmented_samples)}")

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
    # MLFLOW PARENT RUN
    # --------------------------------------------------------

    all_training_results = []

    with mlflow.start_run(
        run_name="SensorEncoder_LSTM_MultiSeed"
    ) as parent_run:

        parent_run_id = parent_run.info.run_id

        mlflow.set_tags({
            "model": "SensorEncoder_LSTM",
            "experiment_type": "multi_seed",
            "architecture": "Bidirectional_LSTM",
            "number_of_seeds": str(len(SEED_LIST)),
            "number_of_variants": "2",
        })

        mlflow.log_params({
            "seeds": str(SEED_LIST),
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "scheduler_patience": SCHEDULER_PATIENCE,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "bidirectional": BIDIRECTIONAL,
        })

        # ----------------------------------------------------
        # VARIANT 1 : ORIGINAL ONLY
        # ----------------------------------------------------

        for seed in SEED_LIST:

            result = train_one_seed(
                variant_name="simple_original_only",
                train_samples=original_samples,
                validation_tensors=validation_tensors,
                hyperparameters=variants[
                    "simple_original_only"
                ]["hyperparameters"],
                seed=seed,
                parent_run_id=parent_run_id,
            )

            all_training_results.append(result)

        # ----------------------------------------------------
        # VARIANT 2 : ORIGINAL + AUGMENTED
        # ----------------------------------------------------

        for seed in SEED_LIST:

            result = train_one_seed(
                variant_name="augmented_original_plus_augmented",
                train_samples=train_samples,
                validation_tensors=validation_tensors,
                hyperparameters=variants[
                    "augmented_original_plus_augmented"
                ]["hyperparameters"],
                seed=seed,
                parent_run_id=parent_run_id,
            )

            all_training_results.append(result)

    # --------------------------------------------------------
    # LOAD TEST AFTER ALL TRAINING RUNS
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("LES SIX ENTRAINEMENTS SONT TERMINES")
    print("=" * 70)

    print(
        "Chargement du jeu Test pour les évaluations finales..."
    )

    test_samples = load_pickle(
        TEST_FILE
    )

    test_tensors = prepare_dataset(
        test_samples,
        "TEST",
    )

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    final_results = []

    for training_result in all_training_results:

        test_metrics = evaluate_seed_on_test(
            training_result,
            test_tensors,
        )

        final_results.append({
            **training_result,
            "test_metrics": test_metrics,
        })

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    seed_summary = calculate_seed_summary(
        final_results
    )

    summary_data = {
        "architecture": "Bidirectional_LSTM",
        "experiment_type": "multi_seed",
        "seeds": SEED_LIST,
        "number_of_seeds": len(SEED_LIST),
        "number_of_variants": 2,
        "number_of_trainings": len(final_results),
        "selection_metric": "validation_balanced_accuracy",
        "test_usage": "Final evaluation only, not used for checkpoint selection.",
        "lstm_config": {
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "bidirectional": BIDIRECTIONAL,
            "dropout": DROPOUT,
        },
        "results": final_results,
        "summary": seed_summary,
    }

    summary_file = (
        SEED_OUTPUT_DIR / "multi_seed_summary.json"
    )

    save_json(
        summary_data,
        summary_file,
    )

    # --------------------------------------------------------
    # LOG SUMMARY IN PARENT RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        run_id=parent_run_id
    ):

        for variant_name, variant_summary in seed_summary.items():

            for metric_name, values in variant_summary["metrics"].items():

                mlflow.log_metric(
                    f"{variant_name}_{metric_name}_mean",
                    values["mean"],
                )

                mlflow.log_metric(
                    f"{variant_name}_{metric_name}_std",
                    values["std"],
                )

        mlflow.log_artifact(
            str(summary_file)
        )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("RESULTATS MULTI-SEED - LSTM")
    print("=" * 70)

    for variant_name, variant_summary in seed_summary.items():

        print(f"\n{variant_name}")
        print("-" * 60)

        for metric_name, values in variant_summary["metrics"].items():

            print(
                f"{metric_name:25s} "
                f"Mean = {values['mean']:.4f} | "
                f"Std = {values['std']:.4f}"
            )

    print("\nFICHIERS RESULTATS")
    print("------------------------------")
    print(f"Répertoire : {SEED_OUTPUT_DIR}")
    print(f"Résumé : {summary_file}")

    print("\nLSTM MULTI-SEED TRAINING FINISHED")


if __name__ == "__main__":
    main()
