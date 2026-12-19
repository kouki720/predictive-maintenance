
from pathlib import Path
import json

import numpy as np
import torch

from src.fusion_v2.embeddings.sensor_encoder import SensorEncoder


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "models"
    / "fusion_v2"
    / "sensor_encoder"
)

VALIDATION_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "augmented"
    / "validation_scaled.pkl"
)

EXPERIMENTS = [
    "original_only",
    "original_plus_augmented",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPECTED_KEYS = {
    "epoch",
    "model_state_dict",
    "optimizer_state_dict",
    "embedding_dim",
    "n_features",
    "n_classes",
    "experiment",
    "validation_metrics",
    "seed",
}


# ============================================================
# UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def load_checkpoint(path):

    if not path.exists():
        raise FileNotFoundError(path)

    # Only load checkpoints produced by this trusted
    # training script.
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


def count_parameters(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


# ============================================================
# CHECKPOINT AUDIT
# ============================================================

def audit_checkpoint(experiment):

    print_section(f"AUDIT: {experiment}")

    experiment_dir = CHECKPOINT_DIR / experiment

    checkpoint_path = (
        experiment_dir / "best_model.pt"
    )

    metrics_path = (
        experiment_dir / "metrics.json"
    )

    # --------------------------------------------------------
    # 1. FILE EXISTENCE
    # --------------------------------------------------------

    if not checkpoint_path.exists():
        print("[FAIL] Checkpoint missing")
        return None

    print("[OK] Checkpoint exists")
    print(f"Path: {checkpoint_path}")

    print(
        f"Size: "
        f"{checkpoint_path.stat().st_size / 1024:.2f} KB"
    )

    # --------------------------------------------------------
    # 2. LOAD CHECKPOINT
    # --------------------------------------------------------

    try:
        checkpoint = load_checkpoint(
            checkpoint_path
        )

        print("[OK] Checkpoint loaded")

    except Exception as error:

        print(f"[FAIL] Loading error: {error}")
        return None

    # --------------------------------------------------------
    # 3. REQUIRED KEYS
    # --------------------------------------------------------

    missing_keys = (
        EXPECTED_KEYS - set(checkpoint.keys())
    )

    unexpected_keys = (
        set(checkpoint.keys()) - EXPECTED_KEYS
    )

    print("\nCHECKPOINT STRUCTURE")

    print(f"Available keys: {list(checkpoint.keys())}")

    if missing_keys:
        print(f"[WARNING] Missing keys: {missing_keys}")
    else:
        print("[OK] All expected keys present")

    if unexpected_keys:
        print(f"[INFO] Additional keys: {unexpected_keys}")

    # --------------------------------------------------------
    # 4. METADATA
    # --------------------------------------------------------

    print("\nMETADATA")

    print(f"Experiment: {checkpoint['experiment']}")
    print(f"Epoch: {checkpoint['epoch']}")
    print(f"Seed: {checkpoint['seed']}")
    print(f"Features: {checkpoint['n_features']}")
    print(f"Embedding: {checkpoint['embedding_dim']}")
    print(f"Classes: {checkpoint['n_classes']}")

    # --------------------------------------------------------
    # 5. ARCHITECTURE COMPATIBILITY
    # --------------------------------------------------------

    model = SensorEncoder(
        n_features=checkpoint["n_features"],
        embedding_dim=checkpoint["embedding_dim"],
        n_classes=checkpoint["n_classes"],
    )

    try:

        incompatible = model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        print("\n[OK] Architecture compatibility")

    except Exception as error:

        print(f"\n[FAIL] Architecture mismatch: {error}")
        return None

    # --------------------------------------------------------
    # 6. PARAMETER INTEGRITY
    # --------------------------------------------------------

    total_params, trainable_params = count_parameters(
        model
    )

    non_finite_tensors = []
    total_non_finite = 0

    for name, tensor in model.state_dict().items():

        if torch.is_floating_point(tensor):

            invalid = int(
                (~torch.isfinite(tensor)).sum().item()
            )

            if invalid:
                non_finite_tensors.append(name)
                total_non_finite += invalid

    print("\nMODEL PARAMETERS")

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print(f"Non-finite values: {total_non_finite}")

    if non_finite_tensors:
        print(f"[FAIL] Invalid tensors: {non_finite_tensors}")
    else:
        print("[OK] All model parameters are finite")

    # --------------------------------------------------------
    # 7. VALIDATION METRICS
    # --------------------------------------------------------

    print("\nSAVED VALIDATION METRICS")

    metrics = checkpoint["validation_metrics"]

    for key, value in metrics.items():
        print(f"{key}: {value}")

    # --------------------------------------------------------
    # 8. METRICS JSON CONSISTENCY
    # --------------------------------------------------------

    if metrics_path.exists():

        with open(
            metrics_path,
            "r",
            encoding="utf-8",
        ) as file:

            external_metrics = json.load(file)

        consistent_epoch = (
            external_metrics["best_epoch"]
            == checkpoint["epoch"]
        )

        consistent_experiment = (
            external_metrics["experiment"]
            == checkpoint["experiment"]
        )

        print("\nMETRICS JSON CONSISTENCY")

        print(
            f"Epoch consistency: {consistent_epoch}"
        )

        print(
            f"Experiment consistency: "
            f"{consistent_experiment}"
        )

    else:

        print("\n[WARNING] metrics.json missing")

    # --------------------------------------------------------
    # 9. INFERENCE TEST
    # --------------------------------------------------------

    model = model.to(DEVICE)
    model.eval()

    dummy_values = torch.zeros(
        1, 24, 20,
        dtype=torch.float32,
        device=DEVICE,
    )

    dummy_mask = torch.ones(
        1, 24, 20,
        dtype=torch.bool,
        device=DEVICE,
    )

    try:

        with torch.no_grad():

            embedding, logits = model(
                dummy_values,
                dummy_mask,
            )

        valid_output = (
            embedding.shape == (1, 128)
            and logits.shape == (1, 2)
            and torch.isfinite(embedding).all()
            and torch.isfinite(logits).all()
        )

        print("\nINFERENCE TEST")

        print(f"Embedding shape: {tuple(embedding.shape)}")
        print(f"Logits shape: {tuple(logits.shape)}")
        print(f"Output finite: {bool(valid_output)}")

        print(
            "[OK] Inference successful"
            if valid_output
            else "[FAIL] Invalid inference output"
        )

    except Exception as error:

        print(f"[FAIL] Inference error: {error}")

    return {
        "experiment": experiment,
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint["epoch"],
        "parameters": total_params,
        "non_finite_parameters": total_non_finite,
        "validation_metrics": metrics,
        "missing_keys": list(missing_keys),
        "architecture_valid": not missing_keys,
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
    }


# ============================================================
# COMPARISON
# ============================================================

def compare_checkpoints(results):

    print_section("CHECKPOINT COMPARISON")

    valid_results = [
        result
        for result in results
        if result is not None
    ]

    for result in valid_results:

        metrics = result["validation_metrics"]

        print(f"\n{result['experiment']}")

        print(f"Epoch: {result['epoch']}")

        print(
            f"Balanced Accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Macro F1: "
            f"{metrics['macro_f1']:.4f}"
        )

        print(
            f"Abnormal Recall: "
            f"{metrics['abnormal_recall']:.4f}"
        )

    if len(valid_results) == 2:

        state_a = load_checkpoint(
            Path(valid_results[0]["checkpoint"])
        )["model_state_dict"]

        state_b = load_checkpoint(
            Path(valid_results[1]["checkpoint"])
        )["model_state_dict"]

        differences = []

        for key in state_a:

            if torch.is_floating_point(state_a[key]):

                difference = (
                    state_a[key] - state_b[key]
                ).abs().mean().item()

                differences.append(difference)

        print("\nWEIGHT DIFFERENCE")

        print(
            f"Mean absolute difference: "
            f"{np.mean(differences):.8f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print_section("SENSOR ENCODER CHECKPOINT AUDIT")

    print(f"Device: {DEVICE}")

    results = []

    for experiment in EXPERIMENTS:

        result = audit_checkpoint(
            experiment
        )

        results.append(result)

    compare_checkpoints(results)

    report_path = (
        CHECKPOINT_DIR
        / "checkpoint_audit.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print_section("AUDIT FINISHED")

    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
