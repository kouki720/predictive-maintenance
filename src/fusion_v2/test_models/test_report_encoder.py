
from pathlib import Path
import pickle

import numpy as np
import torch

import mlflow
from mlflow.tracking import MlflowClient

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

TEST_FILE = Path(
    get_path("fusion_v2.datasets.test")
)

MODEL_DIR = Path(
    get_path("fusion_v2.models.report_only")
)

CHECKPOINT_FILE = MODEL_DIR / "best_model.pt"

TRACKING_URI = get_value("mlflow.tracking_uri")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 64


# ============================================================
# LOAD TEST DATASET
# ============================================================

def load_test_dataset(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {path}"
        )

    with open(path, "rb") as file:
        dataset = pickle.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            f"Invalid or empty dataset: {path}"
        )

    required_fields = {
        "report_text",
        "report_mask",
        "target",
    }

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            raise TypeError(
                f"Invalid sample at index {index}"
            )

        missing = required_fields - set(sample.keys())

        if missing:
            raise KeyError(
                f"Sample {index} missing fields: {missing}"
            )

        target = int(sample["target"])
        mask = int(sample["report_mask"])

        if target not in (0, 1):
            raise ValueError(
                f"Invalid target at sample {index}: {target}"
            )

        if mask not in (0, 1):
            raise ValueError(
                f"Invalid report_mask at sample {index}: {mask}"
            )

    print("\n========== TEST DATASET ==========")
    print("Dataset:", path)
    print("Samples loaded:", len(dataset))
    print(
        "Class distribution:",
        np.bincount(
            [int(sample["target"]) for sample in dataset],
            minlength=2
        ).tolist()
    )
    print("=================================")

    return dataset


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def extract_embeddings(dataset, encoder):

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

    # --------------------------------------------------------
    # CACHE UNIQUE TEXT / MASK COMBINATIONS
    # --------------------------------------------------------

    unique_items = []
    cache_indices = {}
    sample_indices = []

    for text, mask in zip(texts, masks):

        key = (mask, text)

        if key not in cache_indices:

            cache_indices[key] = len(unique_items)
            unique_items.append(key)

        sample_indices.append(cache_indices[key])

    print(
        "Unique report/mask combinations:",
        len(unique_items)
    )

    unique_texts = [
        item[1] for item in unique_items
    ]

    unique_masks = [
        item[0] for item in unique_items
    ]

    # --------------------------------------------------------
    # ENCODE UNIQUE REPORTS
    # --------------------------------------------------------

    embeddings = encoder.encode_batch(
        texts=unique_texts,
        report_masks=unique_masks,
    )

    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        len(unique_items),
        encoder.embedding_dim,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Invalid unique embeddings shape: "
            f"{embeddings.shape}, expected {expected_shape}"
        )

    # --------------------------------------------------------
    # RESTORE ORIGINAL SAMPLE ORDER
    # --------------------------------------------------------

    X = embeddings[
        np.asarray(sample_indices, dtype=np.int64)
    ]

    y = np.asarray(
        targets,
        dtype=np.int64,
    )

    if X.shape != (
        len(dataset),
        encoder.embedding_dim,
    ):
        raise ValueError(
            f"Invalid final embedding shape: {X.shape}"
        )

    print("Embeddings shape:", X.shape)
    print("Labels shape:", y.shape)

    return X, y


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "test_accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "test_balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),

        "test_precision_class_1": float(
            precision_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "test_recall_class_1": float(
            recall_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "test_f1_class_1": float(
            f1_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "test_tn": int(tn),
        "test_fp": int(fp),
        "test_fn": int(fn),
        "test_tp": int(tp),
    }

    if len(np.unique(y_true)) == 2:

        metrics["test_roc_auc"] = float(
            roc_auc_score(
                y_true,
                probabilities[:, 1],
            )
        )

        metrics["test_pr_auc"] = float(
            average_precision_score(
                y_true,
                probabilities[:, 1],
            )
        )

    return metrics


# ============================================================
# EVALUATION
# ============================================================

def evaluate(classifier, X, y):

    classifier.eval()

    all_probabilities = []

    with torch.no_grad():

        for start in range(0, len(X), BATCH_SIZE):

            batch = torch.tensor(
                X[start:start + BATCH_SIZE],
                dtype=torch.float32,
                device=DEVICE,
            )

            logits = classifier(batch)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    if not all_probabilities:
        raise ValueError(
            "No predictions generated."
        )

    probabilities = np.concatenate(
        all_probabilities,
        axis=0,
    )

    return calculate_metrics(
        y,
        probabilities,
    )


# ============================================================
# MLFLOW LOGGING
# ============================================================

def log_metrics_to_mlflow(checkpoint, metrics):

    run_id = checkpoint.get("mlflow_run_id")

    if not run_id:
        raise ValueError(
            "mlflow_run_id missing from ReportEncoder checkpoint. "
            "Cannot associate test metrics with the original run."
        )

    if not TRACKING_URI:
        raise ValueError(
            "mlflow.tracking_uri is missing from params.yaml"
        )

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":
        raise RuntimeError(
            f"MLflow run is not FINISHED: {run.info.status}"
        )

    for metric_name, metric_value in metrics.items():

        client.log_metric(
            run_id,
            metric_name,
            float(metric_value),
        )

    client.set_tag(
        run_id,
        "test.status",
        "completed",
    )

    client.set_tag(
        run_id,
        "test.dataset",
        TEST_FILE.name,
    )

    client.set_tag(
        run_id,
        "test.architecture",
        "ReportEncoder",
    )

    client.set_tag(
        run_id,
        "test.device",
        str(DEVICE),
    )

    print("\nMetrics logged to MLflow.")
    print("Run ID:", run_id)


# ============================================================
# TEST REPORT ENCODER
# ============================================================

def test_report_encoder():

    print("\n========================================")
    print("FUSION V2 - REPORT ENCODER TEST")
    print("========================================")

    print("Device:", DEVICE)
    print("Test dataset:", TEST_FILE)
    print("Checkpoint:", CHECKPOINT_FILE)

    # --------------------------------------------------------
    # 1. CHECK CHECKPOINT
    # --------------------------------------------------------

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_FILE}"
        )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
        weights_only=True,
    )

    required_checkpoint_fields = {
        "architecture",
        "best_epoch",
        "model_name",
        "overlap",
        "embedding_batch_size",
        "n_classes",
        "classifier_state_dict",
        "mlflow_run_id",
    }

    missing_fields = (
        required_checkpoint_fields - set(checkpoint.keys())
    )

    if missing_fields:
        raise KeyError(
            f"Checkpoint missing fields: {missing_fields}"
        )

    if checkpoint["architecture"] != "ReportEncoder":
        raise ValueError(
            "Checkpoint architecture is not ReportEncoder."
        )

    print("Best epoch:", checkpoint["best_epoch"])
    print("Model:", checkpoint["model_name"])

    # --------------------------------------------------------
    # 2. INITIALIZE REPORT ENCODER
    # --------------------------------------------------------

    encoder = ReportEncoder(
        model_name=checkpoint["model_name"],
        device=str(DEVICE),
        overlap=int(checkpoint["overlap"]),
        batch_size=int(checkpoint["embedding_batch_size"]),
        n_classes=int(checkpoint["n_classes"]),
    )

    encoder.classifier.to(DEVICE)

    encoder.classifier.load_state_dict(
        checkpoint["classifier_state_dict"]
    )

    encoder.classifier.eval()

    # --------------------------------------------------------
    # 3. FREEZE MINILM
    # --------------------------------------------------------

    for parameter in encoder.model.parameters():
        parameter.requires_grad = False

    encoder.model.eval()

    # --------------------------------------------------------
    # 4. LOAD TEST DATASET
    # --------------------------------------------------------

    dataset = load_test_dataset(TEST_FILE)

    # --------------------------------------------------------
    # 5. EXTRACT EMBEDDINGS
    # --------------------------------------------------------

    X, y = extract_embeddings(
        dataset,
        encoder,
    )

    # --------------------------------------------------------
    # 6. EVALUATE
    # --------------------------------------------------------

    metrics = evaluate(
        encoder.classifier,
        X,
        y,
    )

    # --------------------------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== TEST RESULTS ==========\n")

    print("Samples:", len(dataset))
    print("Positive samples:", int(np.sum(y == 1)))
    print("Negative samples:", int(np.sum(y == 0)))

    for metric_name, metric_value in metrics.items():

        if isinstance(metric_value, float):
            print(
                f"{metric_name}: {metric_value:.6f}"
            )
        else:
            print(
                f"{metric_name}: {metric_value}"
            )

    # --------------------------------------------------------
    # 8. LOG RESULTS TO ORIGINAL MLFLOW RUN
    # --------------------------------------------------------

    log_metrics_to_mlflow(
        checkpoint=checkpoint,
        metrics=metrics,
    )

    print("\n========================================")
    print("REPORT ENCODER TEST COMPLETED")
    print("========================================")

    return metrics


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    try:
        test_report_encoder()

    except Exception as error:

        print("\nTEST FAILED:", error)

        raise
