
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
from src.fusion_v2.embeddings.sensor_encoder import SensorEncoder


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = get_path("fusion_v2.datasets.train")
VALIDATION_FILE = get_path("fusion_v2.datasets.validation")
TEST_FILE = get_path("fusion_v2.datasets.test")

OUTPUT_DIR = get_path("fusion_v2.models.sensor_only")

SELECTED_MODELS_FILE = OUTPUT_DIR / "selected_models.json"

SEED_LIST = get_value("training.sensor_only.seeds")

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

MLFLOW_TRACKING_URI = str(
    get_value("mlflow.tracking_uri")
)

MLFLOW_EXPERIMENT = str(
    get_value("mlflow.experiment.sensor_only")
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if not isinstance(SEED_LIST, list) or not SEED_LIST:
    raise ValueError(
        "training.sensor_only.seeds doit être une liste non vide."
    )

SEED_LIST = [int(seed) for seed in SEED_LIST]

if len(SEED_LIST) != len(set(SEED_LIST)):
    raise ValueError("La liste des graines contient des doublons.")

# Résolution du chemin MLflow.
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
# OUTPUT
# ============================================================

SEED_OUTPUT_DIR = OUTPUT_DIR / "training_seed"


# ============================================================
# VARIANTS
# ============================================================

VARIANTS = {
    "simple_original_only": "best_simple",
    "augmented_original_plus_augmented": "best_augmented",
}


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

    if not isinstance(data, list) or not data:
        raise ValueError(
            f"Dataset invalide ou vide : {path.name}"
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
                f"forme {values.shape}, attendue {expected_shape}."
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
            f"Une classe est absente du train : {counts}"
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

    return {
        "accuracy": float(np.mean(y_true == y_pred)),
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
# MLFLOW
# ============================================================

def configure_mlflow():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(
        f"{MLFLOW_EXPERIMENT}_MultiSeed"
    )


# ============================================================
# TRAIN ONE SEED
# ============================================================

def train_one_seed(
    seed,
    variant_name,
    train_samples,
    validation_tensors,
    hyperparameters,
):

    set_seed(seed)

    batch_size = int(hyperparameters["batch_size"])
    learning_rate = float(hyperparameters["learning_rate"])
    weight_decay = float(hyperparameters["weight_decay"])

    experiment_name = f"{variant_name}_seed_{seed}"

    experiment_dir = (
        SEED_OUTPUT_DIR
        / variant_name
        / f"seed_{seed}"
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_checkpoint = experiment_dir / "best_model.pt"

    print("\n")
    print("=" * 70)
    print(f"TRAINING : {experiment_name}")
    print(f"SEED : {seed}")
    print(f"HYPERPARAMETERS : {hyperparameters}")
    print("=" * 70)

    # Préparation des données.
    X_train, M_train, y_train = prepare_dataset(
        train_samples,
        experiment_name,
    )

    X_val, M_val, y_val = validation_tensors

    class_weights = calculate_class_weights(y_train)

    train_dataset, train_loader = create_loader(
        (X_train, M_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    validation_dataset, validation_loader = create_loader(
        (X_val, M_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )

    # Modèle.
    model = SensorEncoder(
        n_features=N_FEATURES,
        embedding_dim=EMBEDDING_DIM,
        n_classes=N_CLASSES,
    ).to(DEVICE)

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

    best_balanced_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    epochs_without_improvement = 0

    # Run enfant MLflow.
    with mlflow.start_run(
        run_name=experiment_name,
        nested=True,
    ) as run:

        run_id = run.info.run_id

        mlflow.set_tags({
            "model": "SensorEncoder",
            "modality": "sensor",
            "training_variant": variant_name,
            "seed": str(seed),
            "selection_metric": "validation_balanced_accuracy",
            "parent_experiment": "SensorEncoder_MultiSeed",
        })

        mlflow.log_params({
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

                optimizer.zero_grad(set_to_none=True)

                _, logits = model(values, masks)

                loss = criterion(logits, targets)

                loss.backward()
                optimizer.step()

                running_loss += (
                    loss.item() * targets.size(0)
                )

            train_loss = running_loss / len(train_dataset)

            val_metrics = evaluate(
                model,
                validation_loader,
                criterion,
            )

            scheduler.step(val_metrics["loss"])

            current_lr = optimizer.param_groups[0]["lr"]

            mlflow.log_metrics(
                {
                    "train_loss": float(train_loss),
                    "val_loss": float(val_metrics["loss"]),
                    "val_accuracy": float(val_metrics["accuracy"]),
                    "val_balanced_accuracy": float(
                        val_metrics["balanced_accuracy"]
                    ),
                    "val_macro_f1": float(
                        val_metrics["macro_f1"]
                    ),
                    "val_abnormal_precision": float(
                        val_metrics["abnormal_precision"]
                    ),
                    "val_abnormal_recall": float(
                        val_metrics["abnormal_recall"]
                    ),
                    "learning_rate": float(current_lr),
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val BA: {val_metrics['balanced_accuracy']:.4f} | "
                f"Val F1: {val_metrics['macro_f1']:.4f} | "
                f"Val Recall: {val_metrics['abnormal_recall']:.4f}"
            )

            # Sélection uniquement sur Validation.
            current_score = val_metrics["balanced_accuracy"]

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
                        "embedding_dim": EMBEDDING_DIM,
                        "n_features": N_FEATURES,
                        "sequence_length": SEQUENCE_LENGTH,
                        "n_classes": N_CLASSES,
                        "experiment": experiment_name,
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

        best_validation_metrics = evaluate(
            model,
            validation_loader,
            criterion,
        )

        # ----------------------------------------------------
        # FINAL TEST
        # ----------------------------------------------------

        X_test, M_test, y_test = TEST_TENSORS

        test_dataset, test_loader = create_loader(
            (X_test, M_test, y_test),
            batch_size=batch_size,
            shuffle=False,
        )

        test_metrics = evaluate(
            model,
            test_loader,
            criterion,
        )

        # ----------------------------------------------------
        # SAVE METRICS
        # ----------------------------------------------------

        results = {
            "architecture": "SensorEncoder",
            "variant": variant_name,
            "seed": seed,
            "run_id": run_id,
            "hyperparameters": hyperparameters,
            "best_epoch": best_epoch,
            "epochs_completed": epoch,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "test_samples": len(test_dataset),
            "class_distribution": {
                "normal": int((y_train == 0).sum()),
                "abnormal": int((y_train == 1).sum()),
            },
            "class_weights": class_weights.cpu().tolist(),
            "validation_metrics": best_validation_metrics,
            "test_metrics": test_metrics,
            "checkpoint": str(best_checkpoint),
        }

        metrics_file = experiment_dir / "metrics.json"

        save_json(
            results,
            metrics_file,
        )

        # MLflow : métriques finales et artefacts.
        mlflow.log_metric(
            "best_epoch",
            float(best_epoch),
        )

        for name, value in best_validation_metrics.items():

            if name != "confusion_matrix":
                mlflow.log_metric(
                    f"best_validation_{name}",
                    float(value),
                )

        for name, value in test_metrics.items():

            if name != "confusion_matrix":
                mlflow.log_metric(
                    f"test_{name}",
                    float(value),
                )

        mlflow.log_artifact(str(best_checkpoint))
        mlflow.log_artifact(str(metrics_file))

        print("\nRESULTAT FINAL")
        print("------------------------------")
        print(f"Seed : {seed}")
        print(f"Best epoch : {best_epoch}")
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
        print(f"Run ID : {run_id}")

    return results


# ============================================================
# SUMMARY
# ============================================================

def build_summary(all_results):

    summary = {
        "architecture": "SensorEncoder",
        "seeds": SEED_LIST,
        "number_of_seeds": len(SEED_LIST),
        "variants": {},
    }

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "abnormal_precision",
        "abnormal_recall",
        "loss",
    ]

    for variant_name, results in all_results.items():

        variant_summary = {
            "runs": results,
            "statistics": {},
        }

        for metric_name in metric_names:

            values = [
                result["test_metrics"][metric_name]
                for result in results
            ]

            variant_summary["statistics"][metric_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1))
                if len(values) > 1 else 0.0,
                "values": values,
            }

        summary["variants"][variant_name] = variant_summary

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    global TEST_TENSORS

    print("\n")
    print("=" * 70)
    print("SENSOR ENCODER - MULTI-SEED TRAINING")
    print("=" * 70)

    print(f"Device : {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU : {torch.cuda.get_device_name(0)}")

    print(f"Seeds : {SEED_LIST}")
    print(f"Epochs : {EPOCHS}")
    print(f"Output : {SEED_OUTPUT_DIR}")

    # Vérification des fichiers.
    if not SELECTED_MODELS_FILE.is_file():
        raise FileNotFoundError(
            "selected_models.json introuvable. "
            "Exécute d'abord la recherche d'hyperparamètres."
        )

    SEED_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_mlflow()

    # --------------------------------------------------------
    # LOAD SELECTED HYPERPARAMETERS
    # --------------------------------------------------------

    selected_models = load_json(
        SELECTED_MODELS_FILE
    )

    for variant_name, selected_key in VARIANTS.items():

        if selected_key not in selected_models:
            raise KeyError(
                f"Clé '{selected_key}' absente de selected_models.json."
            )

        selected_result = selected_models[selected_key]

        if "hyperparameters" not in selected_result:
            raise KeyError(
                f"Hyperparamètres absents pour {variant_name}."
            )

        hyperparameters = selected_result["hyperparameters"]

        for key in (
            "learning_rate",
            "batch_size",
            "weight_decay",
        ):

            if key not in hyperparameters:
                raise KeyError(
                    f"Hyperparamètre '{key}' absent pour {variant_name}."
                )

        print(f"\n{variant_name}")
        print(f"Selected experiment : {selected_result['experiment']}")
        print(f"Hyperparameters : {hyperparameters}")

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    print("\nChargement des datasets...")

    train_samples = load_pickle(TRAIN_FILE)
    validation_samples = load_pickle(VALIDATION_FILE)
    test_samples = load_pickle(TEST_FILE)

    if not all(
        "is_augmented" in sample
        for sample in train_samples
    ):
        raise ValueError(
            "is_augmented absent d'au moins un échantillon du train."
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

    if not original_samples:
        raise ValueError("Aucun échantillon original.")

    if not augmented_samples:
        raise ValueError("Aucun échantillon augmenté.")

    print(f"Train total : {len(train_samples)}")
    print(f"Original : {len(original_samples)}")
    print(f"Augmented : {len(augmented_samples)}")
    print(f"Validation : {len(validation_samples)}")
    print(f"Test : {len(test_samples)}")

    validation_tensors = prepare_dataset(
        validation_samples,
        "VALIDATION",
    )

    TEST_TENSORS = prepare_dataset(
        test_samples,
        "TEST",
    )

    # --------------------------------------------------------
    # MULTI-SEED PARENT RUN
    # --------------------------------------------------------

    all_results = {
        variant_name: []
        for variant_name in VARIANTS
    }

    with mlflow.start_run(
        run_name="SensorEncoder_MultiSeed"
    ) as parent_run:

        mlflow.set_tags({
            "model": "SensorEncoder",
            "experiment_type": "multi_seed",
            "seeds": ",".join(map(str, SEED_LIST)),
            "number_of_seeds": str(len(SEED_LIST)),
        })

        mlflow.log_param(
            "seeds",
            ",".join(map(str, SEED_LIST)),
        )

        # ----------------------------------------------------
        # VARIANT LOOP
        # ----------------------------------------------------

        for variant_name, selected_key in VARIANTS.items():

            selected_result = selected_models[selected_key]
            hyperparameters = selected_result["hyperparameters"]

            if variant_name == "simple_original_only":
                variant_train_samples = original_samples
            else:
                variant_train_samples = train_samples

            print("\n")
            print("#" * 70)
            print(f"VARIANT : {variant_name}")
            print(f"Seeds : {SEED_LIST}")
            print(f"Hyperparameters : {hyperparameters}")
            print("#" * 70)

            # ------------------------------------------------
            # SEED LOOP
            # ------------------------------------------------

            for seed in SEED_LIST:

                result = train_one_seed(
                    seed=seed,
                    variant_name=variant_name,
                    train_samples=variant_train_samples,
                    validation_tensors=validation_tensors,
                    hyperparameters=hyperparameters,
                )

                all_results[variant_name].append(result)

        # ----------------------------------------------------
        # SAVE GLOBAL SUMMARY
        # ----------------------------------------------------

        summary = build_summary(all_results)

        summary_file = (
            SEED_OUTPUT_DIR / "multi_seed_summary.json"
        )

        save_json(
            summary,
            summary_file,
        )

        mlflow.log_artifact(
            str(summary_file)
        )

        # Moyennes et écarts-types dans le run parent.
        for variant_name, variant_data in summary["variants"].items():

            for metric_name, stats in variant_data["statistics"].items():

                mlflow.log_metric(
                    f"{variant_name}_{metric_name}_mean",
                    stats["mean"],
                )

                mlflow.log_metric(
                    f"{variant_name}_{metric_name}_std",
                    stats["std"],
                )

        print("\n")
        print("=" * 70)
        print("MULTI-SEED TRAINING FINISHED")
        print("=" * 70)

        print(f"Parent MLflow Run ID : {parent_run.info.run_id}")

        for variant_name, variant_data in summary["variants"].items():

            print(f"\n{variant_name}")

            for metric_name, stats in variant_data["statistics"].items():

                print(
                    f"{metric_name}: "
                    f"{stats['mean']:.4f} "
                    f"+/- {stats['std']:.4f}"
                )

        print(f"\nSummary : {summary_file}")


if __name__ == "__main__":
    main()
