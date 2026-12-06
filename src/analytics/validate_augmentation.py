
import json
from datetime import datetime

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_FILE = get_path("paths.datasets.sensor_selected")
AUGMENTED_FILE = get_path(
    "paths.quality.augmented_sensor_dataset"
)
REPORT_FILE = get_path(
    "paths.quality.augmentation_validation_report"
)

TIMESTAMP_COLUMN = "timestamp"
STATUS_COLUMN = "machine_status"

NOISE_LEVEL = 0.01

# Tolerances
MAX_MEAN_SHIFT = 0.05
MAX_STD_CHANGE = 0.03
MAX_CORRELATION_DIFF = 0.02

results = []


# ============================================================
# HELPERS
# ============================================================

def add_check(name, passed, details):
    results.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
        "details": details
    })


def load_datasets():

    if not ORIGINAL_FILE.is_file():
        raise FileNotFoundError(ORIGINAL_FILE)

    if not AUGMENTED_FILE.is_file():
        raise FileNotFoundError(AUGMENTED_FILE)

    original = pd.read_csv(ORIGINAL_FILE)
    augmented = pd.read_csv(AUGMENTED_FILE)

    return original, augmented


def get_sensor_columns(df):

    excluded = {
        TIMESTAMP_COLUMN,
        STATUS_COLUMN
    }

    return [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in excluded
    ]


# ============================================================
# 1. STRUCTURAL INTEGRITY
# ============================================================

def validate_structure(original, augmented):

    add_check(
        "same_row_count",
        len(original) == len(augmented),
        {
            "original": len(original),
            "augmented": len(augmented)
        }
    )

    add_check(
        "same_columns",
        list(original.columns) == list(augmented.columns),
        {
            "original": list(original.columns),
            "augmented": list(augmented.columns)
        }
    )


# ============================================================
# 2. TIMESTAMP AND STATUS
# ============================================================

def validate_timestamps_and_status(original, augmented):

    timestamps_equal = original[TIMESTAMP_COLUMN].equals(
        augmented[TIMESTAMP_COLUMN]
    )

    add_check(
        "timestamps_unchanged",
        timestamps_equal,
        {"identical": timestamps_equal}
    )

    statuses_equal = original[STATUS_COLUMN].equals(
        augmented[STATUS_COLUMN]
    )

    add_check(
        "machine_status_unchanged",
        statuses_equal,
        {
            "identical": statuses_equal,
            "original_counts": original[STATUS_COLUMN].value_counts().to_dict(),
            "augmented_counts": augmented[STATUS_COLUMN].value_counts().to_dict()
        }
    )


# ============================================================
# 3. MISSING VALUES
# ============================================================

def validate_missing_values(original, augmented):

    same_missing_pattern = original.isna().equals(
        augmented.isna()
    )

    add_check(
        "missing_values_unchanged",
        same_missing_pattern,
        {
            "original_missing": int(original.isna().sum().sum()),
            "augmented_missing": int(augmented.isna().sum().sum())
        }
    )


# ============================================================
# 4. STATISTICAL COMPARISON
# ============================================================

def validate_statistics(original, augmented, sensor_columns):

    details = {}

    max_mean_shift = 0.0
    max_std_change = 0.0

    for column in sensor_columns:

        original_values = original[column].dropna()
        augmented_values = augmented[column].dropna()

        if original_values.empty or augmented_values.empty:
            continue

        original_mean = original_values.mean()
        augmented_mean = augmented_values.mean()

        original_std = original_values.std()
        augmented_std = augmented_values.std()

        scale = max(abs(original_std), 1e-12)

        mean_shift = abs(
            augmented_mean - original_mean
        ) / scale

        std_change = abs(
            augmented_std - original_std
        ) / scale

        max_mean_shift = max(max_mean_shift, mean_shift)
        max_std_change = max(max_std_change, std_change)

        details[column] = {
            "original_mean": float(original_mean),
            "augmented_mean": float(augmented_mean),
            "original_std": float(original_std),
            "augmented_std": float(augmented_std),
            "mean_shift_in_std": float(mean_shift),
            "std_change_in_std": float(std_change)
        }

    add_check(
        "mean_preservation",
        max_mean_shift <= MAX_MEAN_SHIFT,
        {
            "maximum_shift": float(max_mean_shift),
            "threshold": MAX_MEAN_SHIFT
        }
    )

    add_check(
        "standard_deviation_preservation",
        max_std_change <= MAX_STD_CHANGE,
        {
            "maximum_change": float(max_std_change),
            "threshold": MAX_STD_CHANGE
        }
    )

    return details


# ============================================================
# 5. CORRELATION PRESERVATION
# ============================================================

def validate_correlations(original, augmented, sensor_columns):

    original_corr = original[sensor_columns].corr()
    augmented_corr = augmented[sensor_columns].corr()

    differences = (
        original_corr - augmented_corr
    ).abs().to_numpy()

    valid = differences[np.isfinite(differences)]

    max_difference = (
        float(valid.max()) if valid.size else 0.0
    )

    add_check(
        "correlation_preservation",
        max_difference <= MAX_CORRELATION_DIFF,
        {
            "maximum_difference": max_difference,
            "threshold": MAX_CORRELATION_DIFF
        }
    )


# ============================================================
# 6. INFINITE VALUES
# ============================================================

def validate_infinite_values(augmented, sensor_columns):

    infinite_count = int(
        np.isinf(
            augmented[sensor_columns].to_numpy(dtype=float)
        ).sum()
    )

    add_check(
        "no_infinite_values",
        infinite_count == 0,
        {"infinite_values": infinite_count}
    )


# ============================================================
# MAIN
# ============================================================

def main():

    global results
    results = []

    print("\n========== AUGMENTATION VALIDATION ==========\n")

    original, augmented = load_datasets()

    if not set(original.columns).issubset(augmented.columns):
        raise ValueError("Dataset columns do not match.")

    sensor_columns = get_sensor_columns(original)

    if len(sensor_columns) != 20:
        raise ValueError(
            f"Expected 20 sensor columns, found {len(sensor_columns)}"
        )

    validate_structure(original, augmented)
    validate_timestamps_and_status(original, augmented)
    validate_missing_values(original, augmented)

    statistics = validate_statistics(
        original, augmented, sensor_columns
    )

    validate_correlations(
        original, augmented, sensor_columns
    )

    validate_infinite_values(
        augmented, sensor_columns
    )

    passed = sum(
        item["status"] == "PASS" for item in results
    )
    failed = len(results) - passed

    report = {
        "project": "predictive-maintenance",
        "validation_date": datetime.now().isoformat(),
        "noise_level": NOISE_LEVEL,
        "sensor_count": len(sensor_columns),
        "original_file": str(ORIGINAL_FILE),
        "augmented_file": str(AUGMENTED_FILE),
        "summary": {
            "total_tests": len(results),
            "passed": passed,
            "failed": failed,
            "overall_status": "PASS" if failed == 0 else "FAIL"
        },
        "tests": results,
        "sensor_statistics": statistics
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    for item in results:
        print(f"[{item['status']}] {item['test']}")

    print("\n============================================")
    print(f"Passed : {passed}")
    print(f"Failed : {failed}")
    print(f"Status : {report['summary']['overall_status']}")
    print(f"Report : {REPORT_FILE}")
    print("============================================\n")


if __name__ == "__main__":
    main()
