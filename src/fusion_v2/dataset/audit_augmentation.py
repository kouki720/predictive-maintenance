
from pathlib import Path
import pickle
import json

import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "splits"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "augmented"
)


# ============================================================
# LOAD
# ============================================================

def load_pickle(path):

    with open(path, "rb") as file:
        return pickle.load(file)


# ============================================================
# AUDIT
# ============================================================

def main():

    print("\n========== FUSION V2 AUGMENTATION AUDIT ==========\n")

    original_train = load_pickle(SPLIT_DIR / "train.pkl")

    augmented_train = load_pickle(
        OUTPUT_DIR / "train_augmented.pkl"
    )

    validation = load_pickle(
        OUTPUT_DIR / "validation_scaled.pkl"
    )

    test = load_pickle(
        OUTPUT_DIR / "test_scaled.pkl"
    )

    with open(
        OUTPUT_DIR / "augmentation_metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    errors = []

    # --------------------------------------------------------
    # 1. SAMPLE COUNTS
    # --------------------------------------------------------

    print("1. SAMPLE COUNTS")

    original_count = len(original_train)
    augmented_count = len(augmented_train)

    synthetic_count = sum(
        sample.get("is_augmented", False)
        for sample in augmented_train
    )

    print("Original train:", original_count)
    print("Final train:", augmented_count)
    print("Synthetic:", synthetic_count)
    print("Validation:", len(validation))
    print("Test:", len(test))

    if augmented_count != original_count + synthetic_count:
        errors.append("Incorrect synthetic sample accounting.")

    # --------------------------------------------------------
    # 2. CLASS DISTRIBUTION
    # --------------------------------------------------------

    print("\n2. CLASS DISTRIBUTION")

    for name, dataset in [
        ("TRAIN", augmented_train),
        ("VALIDATION", validation),
        ("TEST", test)
    ]:

        labels = np.array([
            sample["target"] for sample in dataset
        ])

        normal = int(np.sum(labels == 0))
        abnormal = int(np.sum(labels == 1))

        print(
            f"{name}: NORMAL={normal}, "
            f"ABNORMAL={abnormal}"
        )

    # --------------------------------------------------------
    # 3. SYNTHETIC SAMPLE INTEGRITY
    # --------------------------------------------------------

    print("\n3. SYNTHETIC SAMPLE INTEGRITY")

    synthetic_samples = [
        sample for sample in augmented_train
        if sample.get("is_augmented", False)
    ]

    for sample in synthetic_samples:

        if sample["target"] != 1:
            errors.append("Synthetic sample has incorrect target.")

        values = np.asarray(sample["sensor_values"])
        mask = np.asarray(sample["feature_mask"])

        if values.shape != (24, 20):
            errors.append("Invalid synthetic sensor shape.")

        if not np.array_equal(mask, np.isfinite(values)):
            errors.append("Synthetic feature mask mismatch.")

        if not np.isfinite(values[mask]).all():
            errors.append("Non-finite available sensor value.")

    print("Synthetic samples checked:", len(synthetic_samples))

    # --------------------------------------------------------
    # 4. REPORT INTEGRITY
    # --------------------------------------------------------

    print("\n4. REPORT INTEGRITY")

    report_errors = 0

    for sample in synthetic_samples:

        original_id = sample.get("augmentation_id")

        if original_id is None:
            report_errors += 1

    print("Missing augmentation IDs:", report_errors)

    if report_errors:
        errors.append("Some synthetic samples have no augmentation ID.")

    # --------------------------------------------------------
    # 5. VALUE DISTRIBUTION
    # --------------------------------------------------------

    print("\n5. SENSOR VALUE DISTRIBUTION")

    for name, dataset in [
        ("ORIGINAL TRAIN", original_train),
        ("AUGMENTED TRAIN", augmented_train)
    ]:

        arrays = [
            np.asarray(s["sensor_values"])[
                np.asarray(s["feature_mask"], dtype=bool)
            ]
            for s in dataset
        ]

        values = np.concatenate(arrays)

        print(f"\n{name}")
        print("Minimum:", float(np.min(values)))
        print("Maximum:", float(np.max(values)))
        print("Mean:", float(np.mean(values)))
        print("Std:", float(np.std(values)))

        print(
            "NaN / Inf:",
            int(np.sum(~np.isfinite(values)))
        )

    # --------------------------------------------------------
    # 6. FINAL RESULT
    # --------------------------------------------------------

    print("\n========== AUDIT RESULT ==========")

    if errors:
        print("AUDIT FAILED")

        for error in errors:
            print("-", error)

    else:
        print("STRUCTURAL AUDIT PASSED")

    print("\nWarnings:")
    print("- Verify whether StandardScaler was applied twice.")
    print("- Compare original and augmented sensor distributions.")
    print("- Verify report and timestamp preservation against source samples.")
    print("- Check temporal overlap and physical sensor constraints.")


if __name__ == "__main__":
    main()
