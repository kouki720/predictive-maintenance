from pathlib import Path
import csv
import json
import pickle
import random
import itertools

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import mlflow

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from src.common.config_loader import get_path, get_value
from src.fusion_v2.embeddings.report_encoder import ReportEncoder


# ============================================================
# CONFIGURATION
# ============================================================

SEED = int(get_value("training.report_only.seed"))
EPOCHS = int(get_value("training.report_only.epochs"))
PATIENCE = int(get_value("training.report_only.patience"))

OVERLAP = int(get_value("training.report_only.overlap"))

EMBEDDING_BATCH_SIZE = int(
    get_value("training.report_only.embedding_batch_size")
)

SEARCH_GRID = get_value(
    "training.report_only.search_grid"
)

if not isinstance(SEARCH_GRID, dict):
    raise ValueError(
        "training.report_only.search_grid est invalide."
    )

for key in ("learning_rate", "batch_size", "weight_decay"):
    if not SEARCH_GRID.get(key):
        raise ValueError(
            f"Grille de recherche invalide : {key}"
        )

LEARNING_RATES = [
    float(value)
    for value in SEARCH_GRID["learning_rate"]
]

BATCH_SIZES = [
    int(value)
    for value in SEARCH_GRID["batch_size"]
]

WEIGHT_DECAYS = [
    float(value)
    for value in SEARCH_GRID["weight_decay"]
]

CONFIGURATIONS = list(
    itertools.product(
        LEARNING_RATES,
        BATCH_SIZES,
        WEIGHT_DECAYS,
    )
)

TRAIN_FILE = Path(
    get_path("fusion_v2.datasets.train")
)

VALIDATION_FILE = Path(
    get_path("fusion_v2.datasets.validation")
)

MODEL_DIR = Path(
    get_path("fusion_v2.models.report_only")
)

TRIALS_DIR = MODEL_DIR / "trials"

BEST_MODEL_FILE = MODEL_DIR / "best_model.pt"

SEARCH_RESULTS_FILE = (
    MODEL_DIR / "search_results.json"
)

TRACKING_URI = str(
    get_value("mlflow.tracking_uri")
)

EXPERIMENT_NAME = str(
    get_value("mlflow.experiment.report_only")
)

N_CLASSES = int(
    get_value("fusion_v2.dimensions.n_classes")
)

EMBEDDING_DIM = int(
    get_value("fusion_v2.dimensions.report_embedding")
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

TRIALS_DIR.mkdir(
    parents=True,
    exist_ok=True,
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
# DATASET LOADING
# ============================================================

def load_dataset(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    with open(path, "rb") as file:
        dataset = pickle.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            f"Expected a non-empty list in {path}"
        )

    required_fields = {
        "report_text",
        "report_mask",
        "target",
    }

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            raise TypeError(
                f"Sample {index} is not a dictionary."
            )

        missing = required_fields - set(sample.keys())

        if missing:
            raise KeyError(
                f"Sample {index} missing fields: {missing}"
            )

        if sample["target"] is None:
            raise ValueError(
                f"Missing target at sample {index}"
            )

        target = int(sample["target"])

        if target not in range(N_CLASSES):
            raise ValueError(
                f"Invalid target {target} at sample {index}"
            )

        if sample["report_mask"] not in (
            0, 1, False, True
        ):
            raise ValueError(
                f"Invalid report_mask at sample {index}"
            )

    print(
        f"Loaded {len(dataset)} samples from {path}"
    )

    return dataset


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def extract_embeddings(
    dataset,
    encoder,
    split_name,
):

    print(
        f"\n========== {split_name}: EMBEDDING EXTRACTION =========="
    )

    texts = []
    masks = []
    targets = []

    for sample in dataset:

        text = sample["report_text"]

        if text is None:
            text = ""

        if not isinstance(text, str):
            text = str(text)

        texts.append(text)
        masks.append(int(sample["report_mask"]))
        targets.append(int(sample["target"]))

    cache = {}
    embeddings = []

    for index, (text, mask) in enumerate(
        zip(texts, masks)
    ):

        key = (mask, text)

        if key not in cache:

            cache[key] = encoder.encode_one(
                text=text,
                report_mask=mask,
            )

        embeddings.append(cache[key])

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(texts)} samples"
            )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    if embeddings.shape != (
        len(dataset),
        EMBEDDING_DIM,
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            f"Non-finite embeddings detected in {split_name}."
        )

    print(
        "Embeddings shape:",
        embeddings.shape,
    )

    print(
        "Unique report/mask combinations:",
        len(cache),
    )

    print(
        "Missing reports:",
        masks.count(0),
    )

    return embeddings, targets


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(targets):

    counts = np.bincount(
        targets,
        minlength=N_CLASSES,
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Training dataset must contain both classes. "
            f"Counts: {counts.tolist()}"
        )

    weights = len(targets) / (
        N_CLASSES * counts.astype(np.float64)
    )

    print("\nTRAINING CLASS DISTRIBUTION")

    for class_id, count in enumerate(counts):

        print(
            f"Class {class_id}: {count} samples "
            f"({count / len(targets) * 100:.2f}%)"
        )

    print(
        "Class weights:",
        weights.tolist(),
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
):

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=list(range(N_CLASSES)),
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),

        "precision_class_1": float(
            precision_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "recall_class_1": float(
            recall_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "f1_class_1": float(
            f1_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        # CORRECTION : ajout de la matrice de confusion
        "confusion_matrix": cm.tolist(),
    }

    if len(np.unique(y_true)) == 2:

        metrics["roc_auc"] = float(
            roc_auc_score(
                y_true,
                probabilities[:, 1],
            )
        )

        metrics["pr_auc"] = float(
            average_precision_score(
                y_true,
                probabilities[:, 1],
            )
        )

    return metrics


# ============================================================
# MLFLOW METRICS
# ============================================================

def log_finite_metrics(
    metrics,
    step=None,
    prefix="",
):

    for name, value in metrics.items():

        if value is None:
            continue

        # Ne pas logger les matrices/listes
        if isinstance(value, (list, tuple)):
            continue

        if isinstance(
            value,
            (
                int,
                float,
                np.integer,
                np.floating,
            ),
        ):

            value = float(value)

            if np.isfinite(value):

                metric_name = f"{prefix}{name}"

                if step is None:

                    mlflow.log_metric(
                        metric_name,
                        value,
                    )

                else:

                    mlflow.log_metric(
                        metric_name,
                        value,
                        step=step,
                    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_classifier(
    classifier,
    embeddings,
    targets,
    criterion,
    batch_size,
):

    classifier.eval()

    dataset = TensorDataset(
        torch.tensor(
            embeddings,
            dtype=torch.float32,
        ),
        torch.tensor(
            targets,
            dtype=torch.long,
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_probabilities = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for batch_embeddings, batch_targets in loader:

            batch_embeddings = batch_embeddings.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            logits = classifier(batch_embeddings)

            loss = criterion(
                logits,
                batch_targets,
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            batch_count = len(batch_targets)

            total_loss += (
                loss.item() * batch_count
            )

            total_samples += batch_count

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    probabilities = np.concatenate(
        all_probabilities,
        axis=0,
    )

    metrics = calculate_metrics(
        targets,
        probabilities,
    )

    metrics["loss"] = float(
        total_loss / total_samples
    )

    return metrics


# ============================================================
# SELECTION CRITERION
# ============================================================

def selection_score(metrics):

    # Primary: F1 class 1
    # Secondary: Balanced Accuracy
    # Tertiary: PR-AUC

    return (
        float(metrics["f1_class_1"]),
        float(metrics["balanced_accuracy"]),
        float(metrics.get("pr_auc", 0.0)),
    )


# ============================================================
# SAVE HISTORY CSV
# ============================================================

def save_history(
    history,
    output_file,
):

    if not history:
        raise ValueError(
            "Training history is empty."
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


# ============================================================
# SAVE JSON
# ============================================================

def save_json(
    data,
    output_file,
):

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
# TRAINING PLOTS
# ============================================================

def create_training_plots(
    history,
    output_dir,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    epochs = [
        row["epoch"]
        for row in history
    ]

    plot_files = []

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_loss"] for row in history],
        label="Train Loss",
    )

    plt.plot(
        epochs,
        [row["validation_loss"] for row in history],
        label="Validation Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ReportEncoder - Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "loss_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_accuracy"] for row in history],
        label="Train Accuracy",
    )

    plt.plot(
        epochs,
        [row["validation_accuracy"] for row in history],
        label="Validation Accuracy",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("ReportEncoder - Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "accuracy_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # BALANCED ACCURACY
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_balanced_accuracy"] for row in history],
        label="Train Balanced Accuracy",
    )

    plt.plot(
        epochs,
        [row["validation_balanced_accuracy"] for row in history],
        label="Validation Balanced Accuracy",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Balanced Accuracy")
    plt.title("ReportEncoder - Balanced Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = (
        output_dir / "balanced_accuracy_curve.png"
    )

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # F1 CLASS 1
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_f1_class_1"] for row in history],
        label="Train F1 Class 1",
    )

    plt.plot(
        epochs,
        [row["validation_f1_class_1"] for row in history],
        label="Validation F1 Class 1",
    )

    plt.xlabel("Epoch")
    plt.ylabel("F1 Class 1")
    plt.title("ReportEncoder - F1 Class 1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "f1_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # PRECISION CLASS 1
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_precision_class_1"] for row in history],
        label="Train Precision",
    )

    plt.plot(
        epochs,
        [row["validation_precision_class_1"] for row in history],
        label="Validation Precision",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.title("ReportEncoder - Precision Class 1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "precision_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # RECALL CLASS 1
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_recall_class_1"] for row in history],
        label="Train Recall",
    )

    plt.plot(
        epochs,
        [row["validation_recall_class_1"] for row in history],
        label="Validation Recall",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Recall")
    plt.title("ReportEncoder - Recall Class 1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "recall_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # ROC AUC
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_roc_auc"] for row in history],
        label="Train ROC-AUC",
    )

    plt.plot(
        epochs,
        [row["validation_roc_auc"] for row in history],
        label="Validation ROC-AUC",
    )

    plt.xlabel("Epoch")
    plt.ylabel("ROC-AUC")
    plt.title("ReportEncoder - ROC-AUC")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "roc_auc_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # PR AUC
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["train_pr_auc"] for row in history],
        label="Train PR-AUC",
    )

    plt.plot(
        epochs,
        [row["validation_pr_auc"] for row in history],
        label="Validation PR-AUC",
    )

    plt.xlabel("Epoch")
    plt.ylabel("PR-AUC")
    plt.title("ReportEncoder - PR-AUC")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "pr_auc_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    # --------------------------------------------------------
    # LEARNING RATE
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["learning_rate"] for row in history],
        label="Learning Rate",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("ReportEncoder - Learning Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = (
        output_dir / "learning_rate_curve.png"
    )

    plt.savefig(output_file, dpi=150)
    plt.close()

    plot_files.append(output_file)

    return plot_files


# ============================================================
# CONFUSION MATRIX PLOT
# ============================================================

def create_confusion_matrix_plot(
    matrix,
    output_file,
    title,
):

    matrix = np.asarray(matrix)

    plt.figure(figsize=(6, 5))

    plt.imshow(
        matrix,
        interpolation="nearest",
    )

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

    plt.xlabel("Predicted label")
    plt.ylabel("True label")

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
# ONE HYPERPARAMETER TRIAL
# ============================================================

def train_trial(
    X_train,
    y_train,
    X_validation,
    y_validation,
    class_weights,
    learning_rate,
    batch_size,
    weight_decay,
    trial_number,
    parent_run_id,
):

    set_seed(SEED)

    config = {
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
    }

    trial_name = f"trial_{trial_number:02d}"

    trial_dir = TRIALS_DIR / trial_name

    trial_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 65)
    print(f"TRIAL {trial_number}/{len(CONFIGURATIONS)}")
    print("=" * 65)

    print("Configuration:", config)
    print("Output directory:", trial_dir)

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_dataset = TensorDataset(
        torch.tensor(
            X_train,
            dtype=torch.float32,
        ),
        torch.tensor(
            y_train,
            dtype=torch.long,
        ),
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    # --------------------------------------------------------
    # CLASSIFIER
    # --------------------------------------------------------

    classifier = nn.Linear(
        EMBEDDING_DIM,
        N_CLASSES,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, PATIENCE // 3),
    )

    # --------------------------------------------------------
    # TRAINING STATE
    # --------------------------------------------------------

    history = []

    best_trial_score = None
    best_trial_epoch = 0

    best_trial_state = None
    best_trial_metrics = None

    epochs_without_improvement = 0

    # --------------------------------------------------------
    # MLFLOW NESTED RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name=f"ReportEncoder_Trial_{trial_number:02d}",
        nested=True,
    ) as trial_run:

        trial_run_id = trial_run.info.run_id

        mlflow.log_params({
            "trial_number": trial_number,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "epochs_max": EPOCHS,
            "patience": PATIENCE,
            "seed": SEED,
            "optimizer": "AdamW",
            "loss": "WeightedCrossEntropyLoss",
            "selection_primary": "f1_class_1",
            "selection_secondary": "balanced_accuracy",
            "selection_tertiary": "pr_auc",
            "embedding_dim": EMBEDDING_DIM,
            "train_samples": len(y_train),
            "validation_samples": len(y_validation),
        })

        mlflow.set_tags({
            "architecture": "ReportEncoder",
            "modality": "report_only",
            "trial.status": "running",
            "parent_run_id": parent_run_id,
        })

        # ====================================================
        # EPOCH LOOP
        # ====================================================

        for epoch in range(1, EPOCHS + 1):

            classifier.train()

            total_train_loss = 0.0
            total_train_samples = 0

            # -----------------------------------------------
            # TRAINING
            # -----------------------------------------------

            for batch_embeddings, batch_targets in train_loader:

                batch_embeddings = batch_embeddings.to(DEVICE)
                batch_targets = batch_targets.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)

                logits = classifier(batch_embeddings)

                loss = criterion(
                    logits,
                    batch_targets,
                )

                loss.backward()
                optimizer.step()

                batch_count = len(batch_targets)

                total_train_loss += (
                    loss.item() * batch_count
                )

                total_train_samples += batch_count

            train_loss = (
                total_train_loss / total_train_samples
            )

            # -----------------------------------------------
            # TRAIN METRICS
            # -----------------------------------------------

            train_metrics = evaluate_classifier(
                classifier=classifier,
                embeddings=X_train,
                targets=y_train,
                criterion=criterion,
                batch_size=batch_size,
            )

            # -----------------------------------------------
            # VALIDATION METRICS
            # -----------------------------------------------

            validation_metrics = evaluate_classifier(
                classifier=classifier,
                embeddings=X_validation,
                targets=y_validation,
                criterion=criterion,
                batch_size=batch_size,
            )

            scheduler.step(
                validation_metrics["balanced_accuracy"]
            )

            current_lr = float(
                optimizer.param_groups[0]["lr"]
            )

            # -----------------------------------------------
            # HISTORY
            # -----------------------------------------------

            row = {
                "epoch": epoch,

                "train_loss": train_loss,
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
                "train_roc_auc": train_metrics.get(
                    "roc_auc",
                    0.0,
                ),
                "train_pr_auc": train_metrics.get(
                    "pr_auc",
                    0.0,
                ),

                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics[
                    "accuracy"
                ],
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
                "validation_roc_auc": validation_metrics.get(
                    "roc_auc",
                    0.0,
                ),
                "validation_pr_auc": validation_metrics.get(
                    "pr_auc",
                    0.0,
                ),

                "learning_rate": current_lr,
            }

            history.append(row)

            # -----------------------------------------------
            # MLFLOW EPOCH METRICS
            # -----------------------------------------------

            log_finite_metrics(
                {
                    key: value
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch,
            )

            # -----------------------------------------------
            # CONSOLE
            # -----------------------------------------------

            print(
                f"\nEpoch {epoch:03d}/{EPOCHS}"
            )

            print(
                f"Train Loss: {train_loss:.5f} | "
                f"Validation Loss: "
                f"{validation_metrics['loss']:.5f}"
            )

            print(
                f"Train BA: "
                f"{train_metrics['balanced_accuracy']:.4f} | "
                f"Validation BA: "
                f"{validation_metrics['balanced_accuracy']:.4f}"
            )

            print(
                f"Train F1: "
                f"{train_metrics['f1_class_1']:.4f} | "
                f"Validation F1: "
                f"{validation_metrics['f1_class_1']:.4f}"
            )

            print(
                f"Validation Precision: "
                f"{validation_metrics['precision_class_1']:.4f} | "
                f"Validation Recall: "
                f"{validation_metrics['recall_class_1']:.4f}"
            )

            print(
                f"Validation PR-AUC: "
                f"{validation_metrics.get('pr_auc', 0.0):.4f} | "
                f"LR: {current_lr:.7f}"
            )

            # -----------------------------------------------
            # MODEL SELECTION
            # -----------------------------------------------

            current_score = selection_score(
                validation_metrics
            )

            improved = (
                best_trial_score is None
                or current_score > best_trial_score
            )

            if improved:

                best_trial_score = current_score

                best_trial_epoch = epoch

                best_trial_metrics = (
                    validation_metrics.copy()
                )

                best_trial_state = {
                    key: value.detach().cpu().clone()
                    for key, value in classifier.state_dict().items()
                }

                epochs_without_improvement = 0

                print(
                    "  -> New best model for this trial."
                )

            else:

                epochs_without_improvement += 1

            # -----------------------------------------------
            # EARLY STOPPING
            # -----------------------------------------------

            if epochs_without_improvement >= PATIENCE:

                print(
                    "\nEarly stopping triggered."
                )

                break

        # ====================================================
        # SAVE BEST TRIAL CHECKPOINT
        # ====================================================

        if best_trial_state is None:
            raise RuntimeError(
                f"Trial {trial_number} did not produce a model."
            )

        trial_checkpoint_file = (
            trial_dir / "best_model.pt"
        )

        trial_checkpoint = {
            "architecture": "ReportEncoder",
            "model_name": ReportEncoder.MODEL_NAME,

            "embedding_dim": EMBEDDING_DIM,
            "n_classes": N_CLASSES,
            "overlap": OVERLAP,

            "classifier_state_dict": best_trial_state,

            "best_epoch": best_trial_epoch,

            "best_validation_metrics": best_trial_metrics,

            "hyperparameters": config,

            "trial_number": trial_number,

            "seed": SEED,
        }

        torch.save(
            trial_checkpoint,
            trial_checkpoint_file,
        )

        # ====================================================
        # SAVE HISTORY
        # ====================================================

        history_file = trial_dir / "history.csv"

        save_history(
            history,
            history_file,
        )

        # ====================================================
        # SAVE METRICS JSON
        # ====================================================

        metrics_file = trial_dir / "metrics.json"

        metrics_results = {
            "architecture": "ReportEncoder",
            "trial_number": trial_number,
            "mlflow_run_id": trial_run_id,

            "hyperparameters": config,

            "best_epoch": best_trial_epoch,
            "epochs_completed": len(history),

            "train_samples": len(y_train),
            "validation_samples": len(y_validation),

            "selection_criterion": [
                "f1_class_1",
                "balanced_accuracy",
                "pr_auc",
            ],

            "best_validation_metrics": best_trial_metrics,

            "checkpoint": str(trial_checkpoint_file),
        }

        save_json(
            metrics_results,
            metrics_file,
        )

        # ====================================================
        # SAVE TRAINING FIGURES
        # ====================================================

        plot_files = create_training_plots(
            history,
            trial_dir,
        )

        # ====================================================
        # CONFUSION MATRIX
        # ====================================================

        confusion_file = (
            trial_dir / "validation_confusion_matrix.png"
        )

        # CORRECTION : vérification que la clé existe
        confusion_matrix_data = best_trial_metrics.get(
            "confusion_matrix"
        )

        if confusion_matrix_data is None:
            raise KeyError(
                "confusion_matrix is missing from "
                "best_trial_metrics. "
                "Check calculate_metrics()."
            )

        create_confusion_matrix_plot(
            confusion_matrix_data,
            confusion_file,
            f"Validation - ReportEncoder Trial {trial_number}",
        )

        # ====================================================
        # MLFLOW BEST METRICS
        # ====================================================

        log_finite_metrics(
            {
                f"best_validation_{key}": value
                for key, value in best_trial_metrics.items()
            }
        )

        mlflow.log_metric(
            "best_epoch",
            float(best_trial_epoch),
        )

        mlflow.log_metric(
            "epochs_completed",
            float(len(history)),
        )

        # ====================================================
        # MLFLOW ARTIFACTS
        # ====================================================

        mlflow.log_artifact(
            str(trial_checkpoint_file),
            artifact_path="checkpoints",
        )

        mlflow.log_artifact(
            str(history_file),
            artifact_path="training",
        )

        mlflow.log_artifact(
            str(metrics_file),
            artifact_path="evaluation",
        )

        mlflow.log_artifact(
            str(confusion_file),
            artifact_path="evaluation",
        )

        for plot_file in plot_files:

            mlflow.log_artifact(
                str(plot_file),
                artifact_path="figures",
            )

        mlflow.set_tags({
            "trial.status": "completed",
            "best_epoch": str(best_trial_epoch),
            "best_f1_class_1": str(
                best_trial_metrics["f1_class_1"]
            ),
        })

        # ====================================================
        # TRIAL SUMMARY
        # ====================================================

        print("\nTRIAL COMPLETED")
        print("-" * 50)

        print(
            "Best epoch:",
            best_trial_epoch,
        )

        print(
            "Best selection score:",
            best_trial_score,
        )

        print(
            "Best validation F1:",
            best_trial_metrics["f1_class_1"],
        )

        print(
            "Best validation Balanced Accuracy:",
            best_trial_metrics["balanced_accuracy"],
        )

        print(
            "Best validation PR-AUC:",
            best_trial_metrics.get("pr_auc"),
        )

        print(
            "MLflow Run ID:",
            trial_run_id,
        )

        return {
            "trial_number": trial_number,

            "config": config,

            "score": best_trial_score,

            "best_epoch": best_trial_epoch,

            "metrics": best_trial_metrics,

            "classifier_state_dict": best_trial_state,

            "mlflow_run_id": trial_run_id,

            "trial_dir": str(trial_dir),
        }


# ============================================================
# MAIN TRAINING
# ============================================================

def train():

    print("\n")
    print("=" * 70)
    print("REPORT ENCODER - HYPERPARAMETER SEARCH")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Train:", TRAIN_FILE)
    print("Validation:", VALIDATION_FILE)
    print("Model directory:", MODEL_DIR)

    print(
        "Number of configurations:",
        len(CONFIGURATIONS),
    )

    # --------------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------------

    train_dataset = load_dataset(
        TRAIN_FILE
    )

    validation_dataset = load_dataset(
        VALIDATION_FILE
    )

    # --------------------------------------------------------
    # 2. CHECK CLASS DISTRIBUTION
    # --------------------------------------------------------

    y_train_check = np.asarray(
        [
            int(sample["target"])
            for sample in train_dataset
        ],
        dtype=np.int64,
    )

    y_validation_check = np.asarray(
        [
            int(sample["target"])
            for sample in validation_dataset
        ],
        dtype=np.int64,
    )

    if len(np.unique(y_train_check)) != N_CLASSES:
        raise ValueError(
            "Training split does not contain all classes."
        )

    if len(np.unique(y_validation_check)) != N_CLASSES:
        raise ValueError(
            "Validation split does not contain all classes."
        )

    # --------------------------------------------------------
    # 3. INITIALIZE REPORT ENCODER
    # --------------------------------------------------------

    set_seed(SEED)

    encoder = ReportEncoder(
        device=str(DEVICE),
        overlap=OVERLAP,
        batch_size=EMBEDDING_BATCH_SIZE,
        n_classes=N_CLASSES,
    )

    if encoder.embedding_dim != EMBEDDING_DIM:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIM}, "
            f"got {encoder.embedding_dim}"
        )

    # MiniLM remains frozen.
    for parameter in encoder.model.parameters():
        parameter.requires_grad = False

    encoder.model.eval()

    # --------------------------------------------------------
    # 4. PRECOMPUTE EMBEDDINGS ONCE
    # --------------------------------------------------------

    X_train, y_train = extract_embeddings(
        train_dataset,
        encoder,
        "TRAIN",
    )

    X_validation, y_validation = extract_embeddings(
        validation_dataset,
        encoder,
        "VALIDATION",
    )

    # --------------------------------------------------------
    # 5. CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights = calculate_class_weights(
        y_train
    )

    # --------------------------------------------------------
    # 6. MLFLOW
    # --------------------------------------------------------

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    experiment = mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    best_global = None
    all_results = []

    # --------------------------------------------------------
    # 7. PARENT RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="ReportEncoder_Hyperparameter_Search",
    ) as parent_run:

        parent_run_id = parent_run.info.run_id

        mlflow.log_params({
            "architecture": "ReportEncoder",
            "text_model": ReportEncoder.MODEL_NAME,

            "embedding_dim": EMBEDDING_DIM,
            "n_classes": N_CLASSES,

            "overlap": OVERLAP,
            "embedding_batch_size": EMBEDDING_BATCH_SIZE,

            "epochs_max": EPOCHS,
            "patience": PATIENCE,
            "seed": SEED,

            "optimizer": "AdamW",
            "loss": "WeightedCrossEntropyLoss",

            "selection_primary": "f1_class_1",
            "selection_secondary": "balanced_accuracy",
            "selection_tertiary": "pr_auc",

            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),

            "unique_learning_rates": len(LEARNING_RATES),
            "unique_batch_sizes": len(BATCH_SIZES),
            "unique_weight_decays": len(WEIGHT_DECAYS),

            "total_configurations": len(CONFIGURATIONS),

            "minilm_trainable": False,
        })

        mlflow.set_tags({
            "architecture": "ReportEncoder",
            "modality": "report_only",
            "search.status": "running",
            "validation.dataset": VALIDATION_FILE.name,
        })

        # ====================================================
        # HYPERPARAMETER SEARCH
        # ====================================================

        for trial_number, (
            learning_rate,
            batch_size,
            weight_decay,
        ) in enumerate(
            CONFIGURATIONS,
            start=1,
        ):

            trial_result = train_trial(
                X_train=X_train,
                y_train=y_train,

                X_validation=X_validation,
                y_validation=y_validation,

                class_weights=class_weights,

                learning_rate=learning_rate,
                batch_size=batch_size,
                weight_decay=weight_decay,

                trial_number=trial_number,
                parent_run_id=parent_run_id,
            )

            all_results.append(
                trial_result
            )

            if (
                best_global is None
                or trial_result["score"] > best_global["score"]
            ):

                best_global = trial_result

                print("\n")
                print("<========== NEW GLOBAL BEST ==========>")

                print(
                    "Trial:",
                    trial_number,
                )

                print(
                    "Configuration:",
                    trial_result["config"],
                )

                print(
                    "Metrics:",
                    trial_result["metrics"],
                )

        if best_global is None:
            raise RuntimeError(
                "Hyperparameter search produced no model."
            )

        # ====================================================
        # SAVE GLOBAL BEST CHECKPOINT
        # ====================================================

        checkpoint = {
            "architecture": "ReportEncoder",
            "model_name": ReportEncoder.MODEL_NAME,

            "embedding_dim": EMBEDDING_DIM,
            "n_classes": N_CLASSES,

            "overlap": OVERLAP,
            "embedding_batch_size": EMBEDDING_BATCH_SIZE,

            "classifier_state_dict":
                best_global["classifier_state_dict"],

            "best_epoch": best_global["best_epoch"],

            "best_validation_metrics":
                best_global["metrics"],

            "best_hyperparameters":
                best_global["config"],

            "best_trial_number":
                best_global["trial_number"],

            "selection_criterion": [
                "f1_class_1",
                "balanced_accuracy",
                "pr_auc",
            ],

            "mlflow_run_id": parent_run_id,

            "best_trial_mlflow_run_id":
                best_global["mlflow_run_id"],
        }

        torch.save(
            checkpoint,
            BEST_MODEL_FILE,
        )

        # ====================================================
        # SAVE GLOBAL SEARCH RESULTS
        # ====================================================

        serializable_trials = []

        for result in all_results:

            serializable_trials.append({
                "trial_number": result["trial_number"],
                "config": result["config"],
                "score": [float(x) for x in result["score"]],
                "best_epoch": result["best_epoch"],
                "metrics": result["metrics"],
                "mlflow_run_id": result["mlflow_run_id"],
                "trial_dir": result["trial_dir"],
            })

        search_results = {
            "architecture": "ReportEncoder",

            "parent_run_id": parent_run_id,

            "total_configurations": len(all_results),

            "selection_criterion": [
                "f1_class_1",
                "balanced_accuracy",
                "pr_auc",
            ],

            "best_trial_number":
                best_global["trial_number"],

            "best_epoch":
                best_global["best_epoch"],

            "best_hyperparameters":
                best_global["config"],

            "best_validation_metrics":
                best_global["metrics"],

            "best_trial_mlflow_run_id":
                best_global["mlflow_run_id"],

            "trials": serializable_trials,
        }

        save_json(
            search_results,
            SEARCH_RESULTS_FILE,
        )

        # ====================================================
        # LOG GLOBAL ARTIFACTS
        # ====================================================

        mlflow.log_artifact(
            str(BEST_MODEL_FILE),
            artifact_path="best_model",
        )

        mlflow.log_artifact(
            str(SEARCH_RESULTS_FILE),
            artifact_path="search_results",
        )

        # ----------------------------------------------------
        # BEST GLOBAL PARAMETERS
        # ----------------------------------------------------

        mlflow.log_params({
            "best_learning_rate":
                best_global["config"]["learning_rate"],

            "best_batch_size":
                best_global["config"]["batch_size"],

            "best_weight_decay":
                best_global["config"]["weight_decay"],

            "best_trial_number":
                best_global["trial_number"],
        })

        log_finite_metrics(
            {
                f"best_validation_{key}": value
                for key, value in best_global["metrics"].items()
            }
        )

        mlflow.set_tags({
            "search.status": "completed",
            "best_model": "best_model.pt",
            "best_trial_number": str(
                best_global["trial_number"]
            ),
        })

        # ====================================================
        # FINAL SUMMARY
        # ====================================================

        print("\n")
        print("=" * 70)
        print("REPORT ENCODER HYPERPARAMETER SEARCH COMPLETED")
        print("=" * 70)

        print(
            "Total configurations:",
            len(CONFIGURATIONS),
        )

        print(
            "Best trial:",
            best_global["trial_number"],
        )

        print(
            "Best epoch:",
            best_global["best_epoch"],
        )

        print(
            "Best hyperparameters:",
            best_global["config"],
        )

        print("\nBEST VALIDATION METRICS")

        for key, value in best_global["metrics"].items():
            print(f"{key}: {value}")

        print(
            "\nParent MLflow Run ID:",
            parent_run_id,
        )

        print(
            "Best checkpoint:",
            BEST_MODEL_FILE,
        )

        print(
            "Search results:",
            SEARCH_RESULTS_FILE,
        )

        print(
            "Trials directory:",
            TRIALS_DIR,
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train()