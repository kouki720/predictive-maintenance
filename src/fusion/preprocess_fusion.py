
import json
from pathlib import Path

import numpy as np

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

FUSION_DIR = Path(get_path("paths.fusion.root"))

INPUT_FILE = FUSION_DIR / "sensor_sequences.npz"
OUTPUT_FILE = FUSION_DIR / "preprocessed_sequences.npz"
MANIFEST_FILE = FUSION_DIR / "preprocessing_manifest.json"


# ============================================================
# PREPROCESSING
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("MULTIMODAL FUSION - SENSOR PREPROCESSING")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    # --------------------------------------------------------
    # 1. Load fusion dataset
    # --------------------------------------------------------

    print("\n[1/5] Loading sensor sequences...")

    with np.load(INPUT_FILE, allow_pickle=False) as data:

        required = [
            "X",
            "lengths",
            "report_ids",
            "report_starts",
            "report_ends",
            "feature_names",
        ]

        missing_keys = [
            key for key in required if key not in data.files
        ]

        if missing_keys:
            raise ValueError(
                f"Missing arrays in NPZ: {missing_keys}"
            )

        X_original = data["X"].astype(np.float32)
        lengths = data["lengths"].astype(np.int32)
        report_ids = data["report_ids"]
        report_starts = data["report_starts"]
        report_ends = data["report_ends"]
        feature_names = data["feature_names"]

    if X_original.ndim != 3:
        raise ValueError("X must have 3 dimensions: (reports, time, features)")

    n_reports, max_length, n_features = X_original.shape

    if len(lengths) != n_reports:
        raise ValueError("Invalid lengths array")

    if np.any(lengths <= 0) or np.any(lengths > max_length):
        raise ValueError("Invalid sequence lengths")

    print(f"Reports: {n_reports}")
    print(f"Maximum sequence length: {max_length}")
    print(f"Features: {n_features}")

    # --------------------------------------------------------
    # 2. Create masks
    # --------------------------------------------------------

    print("\n[2/5] Creating missing-value and temporal masks...")

    X = X_original.copy()

    # True = actual hour, False = padding
    sequence_mask = (
        np.arange(max_length)[None, :] < lengths[:, None]
    )

    # True = missing or non-finite value in an actual hour
    missing_mask = np.zeros(X.shape, dtype=bool)

    for i in range(n_reports):

        real_length = int(lengths[i])

        actual_values = X[i, :real_length]

        missing_mask[i, :real_length] = ~np.isfinite(
            actual_values
        )

    missing_total = int(missing_mask.sum())

    print(f"Missing values detected: {missing_total}")

    # --------------------------------------------------------
    # 3. Impute missing values
    # --------------------------------------------------------

    print("\n[3/5] Imputing missing values with feature medians...")

    feature_medians = np.zeros(n_features, dtype=np.float32)

    for j in range(n_features):

        valid_values = []

        for i in range(n_reports):

            real_length = int(lengths[i])

            feature_values = X[i, :real_length, j]

            finite_values = feature_values[
                np.isfinite(feature_values)
            ]

            if finite_values.size:
                valid_values.append(finite_values)

        if valid_values:

            feature_medians[j] = np.median(
                np.concatenate(valid_values)
            )

        else:

            # Fallback only if a feature is entirely missing
            feature_medians[j] = 0.0

        # Replace missing values only inside real sequences
        for i in range(n_reports):

            real_length = int(lengths[i])

            feature_values = X[i, :real_length, j]

            invalid = ~np.isfinite(feature_values)

            feature_values[invalid] = feature_medians[j]

            X[i, :real_length, j] = feature_values

    # Padding remains zero and is not treated as real data
    for i in range(n_reports):

        real_length = int(lengths[i])

        X[i, real_length:, :] = 0.0

        missing_mask[i, real_length:, :] = False

    # --------------------------------------------------------
    # 4. Validate
    # --------------------------------------------------------

    print("\n[4/5] Validating preprocessed sequences...")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values remain in X")

    if not np.all(X[~sequence_mask] == 0):
        raise ValueError("Padding must contain only zeros")

    if np.any(missing_mask & ~sequence_mask[:, :, None]):
        raise ValueError("Missing mask incorrectly marks padding")

    print("NaN remaining: 0")
    print("Infinite values remaining: 0")
    print("Padding validation: OK")
    print("Sequence mask validation: OK")

    # --------------------------------------------------------
    # 5. Save outputs
    # --------------------------------------------------------

    print("\n[5/5] Saving preprocessed dataset...")

    FUSION_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_FILE,
        X=X,
        missing_mask=missing_mask,
        sequence_mask=sequence_mask,
        lengths=lengths,
        report_ids=report_ids,
        report_starts=report_starts,
        report_ends=report_ends,
        feature_names=feature_names,
        feature_medians=feature_medians,
    )

    manifest = {
        "dataset": "preprocessed_sensor_sequences",
        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "number_of_reports": int(n_reports),
        "maximum_sequence_length": int(max_length),
        "number_of_features": int(n_features),
        "original_shape": list(X_original.shape),
        "missing_values_detected": missing_total,
        "missing_values_remaining": int(
            np.sum(~np.isfinite(X))
        ),
        "imputation_method": "feature_median",
        "padding_value": 0.0,
        "missing_mask": "True indicates an imputed value",
        "sequence_mask": "True indicates a real hour",
        "normalization": "Not applied",
    }

    with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)

    print(f"\nPreprocessed dataset: {OUTPUT_FILE}")
    print(f"Manifest: {MANIFEST_FILE}")

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Final tensor shape: {X.shape}")
    print(f"Missing values imputed: {missing_total}")
    print(f"Reports preserved: {n_reports}")
    print(f"Features preserved: {n_features}")


if __name__ == "__main__":
    main()
