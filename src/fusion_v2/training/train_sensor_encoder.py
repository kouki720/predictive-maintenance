
from pathlib import Path
import csv
import json
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.fusion_v2.embeddings.sensor_encoder import SensorEncoder


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "augmented"
    / "train_augmented.pkl"
)

VALIDATION_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "augmented"
    / "validation_scaled.pkl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "fusion_v2"
    / "sensor_encoder"
)

SEED = 42

EPOCHS = 80
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 12

EMBEDDING_DIM = 128
N_FEATURES = 20
N_CLASSES = 2


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATA LOADING
# ============================================================

def load_pickle(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    with open(path, "rb") as file:
        data = pickle.load(file)

    if not isinstance(data, list):
        raise TypeError(
            f"Expected a list of samples in {path.name}"
        )

    if not data:
        raise ValueError(
            f"Dataset is empty: {path.name}"
        )

    return data


def prepare_dataset(samples, dataset_name):

    sensor_values = []
    feature_masks = []
    targets = []

    for index, sample in enumerate(samples):

        required_fields = [
            "sensor_values",
            "feature_mask",
            "target",
        ]

        for field in required_fields:
            if field not in sample:
                raise KeyError(
                    f"{dataset_name}, sample {index}: "
                    f"missing field '{field}'"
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

        if values.shape != (24, N_FEATURES):
            raise ValueError(
                f"{dataset_name}, sample {index}: "
                f"invalid sensor shape {values.shape}"
            )

        if mask.shape != values.shape:
            raise ValueError(
                f"{dataset_name}, sample {index}: "
                "feature_mask shape mismatch"
            )

        if target not in (0, 1):
            raise ValueError(
                f"{dataset_name}, sample {index}: "
                f"invalid target {target}"
            )

        sensor_values.append(values)
        feature_masks.append(mask)
        targets.append(target)

    X = np.stack(sensor_values).astype(np.float32)
    M = np.stack(feature_masks).astype(bool)
    y = np.asarray(targets, dtype=np.int64)

    if not np.isfinite(X).all():
        non_finite = int((~np.isfinite(X)).sum())

        print(
            f"[INFO] {dataset_name}: "
            f"{non_finite} non-finite values detected. "
            "They will be handled by SensorEncoder."
        )

    return (
        torch.from_numpy(X),
        torch.from_numpy(M),
        torch.from_numpy(y),
    )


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
            f"At least one class is missing: {counts}"
        )

    total = counts.sum()

    weights = total / (
        N_CLASSES * counts
    )

    print("\nCLASS DISTRIBUTION")
    print("------------------------------")
    print(f"NORMAL   (0): {counts[0]}")
    print(f"ABNORMAL (1): {counts[1]}")
    print(f"Weights: {weights}")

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
            if (tp + fn) > 0
            else 0.0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        class_recalls.append(float(recall))
        class_f1s.append(float(f1))

    accuracy = (
        float(np.mean(y_true == y_pred))
    )

    balanced_accuracy = float(
        np.mean(class_recalls)
    )

    macro_f1 = float(
        np.mean(class_f1s)
    )

    abnormal_precision = float(
        cm[1, 1] / cm[:, 1].sum()
        if cm[:, 1].sum() > 0
        else 0.0
    )

    abnormal_recall = class_recalls[1]

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "abnormal_precision": abnormal_precision,
        "abnormal_recall": abnormal_recall,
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

            _, logits = model(
                values,
                masks,
            )

            loss = criterion(
                logits,
                targets,
            )

            total_loss += loss.item() * targets.size(0)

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
# TRAINING
# ============================================================

def train_experiment(
    experiment_name,
    train_samples,
    validation_tensors,
):

    print("\n")
    print("=" * 60)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 60)

    set_seed()

    X_train, M_train, y_train = prepare_dataset(
        train_samples,
        experiment_name,
    )

    X_val, M_val, y_val = validation_tensors

    print("\nDATASET SHAPES")
    print("------------------------------")
    print(f"Train:      {tuple(X_train.shape)}")
    print(f"Validation: {tuple(X_val.shape)}")

    class_weights = calculate_class_weights(
        y_train
    )

    train_dataset = TensorDataset(
        X_train,
        M_train,
        y_train,
    )

    validation_dataset = TensorDataset(
        X_val,
        M_val,
        y_val,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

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
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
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

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for values, masks, targets in train_loader:

            values = values.to(DEVICE)
            masks = masks.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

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

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Balanced Acc: "
            f"{val_metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {val_metrics['macro_f1']:.4f} | "
            f"Abnormal Recall: "
            f"{val_metrics['abnormal_recall']:.4f}"
        )

        # ----------------------------------------------------
        # BEST CHECKPOINT
        # Primary criterion: balanced accuracy.
        # Tie-breaker: lower validation loss.
        # ----------------------------------------------------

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
                    "embedding_dim": EMBEDDING_DIM,
                    "n_features": N_FEATURES,
                    "n_classes": N_CLASSES,
                    "experiment": experiment_name,
                    "validation_metrics": val_metrics,
                    "seed": SEED,
                },
                best_checkpoint,
            )

            print(
                f"  -> Best checkpoint saved "
                f"(epoch {epoch})"
            )

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history_file = experiment_dir / "history.csv"

    with open(
        history_file,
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

    # ========================================================
    # SAVE BEST METRICS
    # ========================================================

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

    results = {
        "experiment": experiment_name,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "class_distribution": {
            "normal": int((y_train == 0).sum()),
            "abnormal": int((y_train == 1).sum()),
        },
        "validation_metrics": best_metrics,
        "checkpoint": str(best_checkpoint),
    }

    metrics_file = experiment_dir / "metrics.json"

    with open(
        metrics_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nEXPERIMENT COMPLETED")
    print("------------------------------")
    print(f"Best epoch: {best_epoch}")
    print(
        f"Balanced accuracy: "
        f"{best_metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"Macro F1: "
        f"{best_metrics['macro_f1']:.4f}"
    )
    print(
        f"Abnormal recall: "
        f"{best_metrics['abnormal_recall']:.4f}"
    )
    print(f"Checkpoint: {best_checkpoint}")

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== SENSOR ENCODER TRAINING ==========")

    print(f"Device: {DEVICE}")
    print(f"Train file: {TRAIN_FILE}")
    print(f"Validation file: {VALIDATION_FILE}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    train_samples = load_pickle(
        TRAIN_FILE
    )

    validation_samples = load_pickle(
        VALIDATION_FILE
    )

    print("\nLOADED DATA")
    print("------------------------------")
    print(f"Train total: {len(train_samples)}")
    print(f"Validation:  {len(validation_samples)}")

    # --------------------------------------------------------
    # CHECK AUGMENTATION METADATA
    # --------------------------------------------------------

    if not all(
        "is_augmented" in sample
        for sample in train_samples
    ):
        raise ValueError(
            "is_augmented is missing from at least one "
            "training sample. Check train_augmented.pkl."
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

    print("\nAUGMENTATION AUDIT")
    print("------------------------------")
    print(f"Original samples:  {len(original_samples)}")
    print(f"Augmented samples: {len(augmented_samples)}")

    if not original_samples:
        raise ValueError(
            "No original training samples found."
        )

    if not augmented_samples:
        raise ValueError(
            "No augmented training samples found."
        )

    # --------------------------------------------------------
    # VALIDATION IS PREPARED ONCE
    # --------------------------------------------------------

    validation_tensors = prepare_dataset(
        validation_samples,
        "VALIDATION",
    )

    # --------------------------------------------------------
    # EXPERIMENT 1: ORIGINAL DATA ONLY
    # --------------------------------------------------------

    original_results = train_experiment(
        experiment_name="original_only",
        train_samples=original_samples,
        validation_tensors=validation_tensors,
    )

    # --------------------------------------------------------
    # EXPERIMENT 2: ORIGINAL + AUGMENTED
    # --------------------------------------------------------

    augmented_results = train_experiment(
        experiment_name="original_plus_augmented",
        train_samples=train_samples,
        validation_tensors=validation_tensors,
    )

    # ========================================================
    # COMPARISON
    # ========================================================

    comparison = {
        "original_only": original_results,
        "original_plus_augmented": augmented_results,
    }

    comparison_file = (
        OUTPUT_DIR / "experiment_comparison.json"
    )

    with open(
        comparison_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n")
    print("=" * 60)
    print("FINAL EXPERIMENT COMPARISON")
    print("=" * 60)

    for result in [
        original_results,
        augmented_results,
    ]:

        metrics = result["validation_metrics"]

        print(f"\n{result['experiment']}")

        print(
            f"  Balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"  Macro F1: "
            f"{metrics['macro_f1']:.4f}"
        )

        print(
            f"  Abnormal recall: "
            f"{metrics['abnormal_recall']:.4f}"
        )

        print(
            f"  Validation loss: "
            f"{metrics['loss']:.4f}"
        )

    print("\nComparison saved:")
    print(comparison_file)

    print("\nTRAINING FINISHED")


if __name__ == "__main__":
    main()
