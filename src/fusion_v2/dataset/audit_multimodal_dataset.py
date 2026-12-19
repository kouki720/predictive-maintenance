
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "multimodal_dataset.pkl"
)


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 24
EXPECTED_SENSOR_FEATURES = 20

REQUIRED_FIELDS = {
    "timestamp",
    "target_timestamp",
    "input_start_timestamp",
    "input_end_timestamp",
    "sensor_values",
    "feature_mask",
    "report_id",
    "report_text",
    "report_mask",
    "report_period_start",
    "report_period_end",
    "target",
}


# ============================================================
# HELPERS
# ============================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def check(condition, success_message, error_message):
    if condition:
        print(f"[OK] {success_message}")
        return True

    print(f"[ERROR] {error_message}")
    return False


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print_section("MULTIMODAL DATASET AUDIT")

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    print("Dataset:", DATASET_FILE)
    print("File size:", f"{DATASET_FILE.stat().st_size:,}", "bytes")

    with open(DATASET_FILE, "rb") as file:
        dataset = pickle.load(file)

    if not isinstance(dataset, list):
        raise TypeError(
            "Expected the dataset to be a list of samples."
        )

    if not dataset:
        raise ValueError("Dataset is empty.")

    print("Samples loaded:", len(dataset))

    return dataset


# ============================================================
# STRUCTURE AUDIT
# ============================================================

def audit_structure(dataset):

    print_section("1. STRUCTURE AUDIT")

    errors = 0

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            print(f"[ERROR] Sample {index}: expected dictionary.")
            errors += 1
            continue

        missing_fields = REQUIRED_FIELDS - set(sample.keys())

        if missing_fields:
            print(
                f"[ERROR] Sample {index}: missing fields "
                f"{sorted(missing_fields)}"
            )
            errors += 1

    if errors == 0:
        print("[OK] All samples contain the required fields.")
    else:
        print("[ERROR] Structural errors:", errors)

    print("Fields:", sorted(dataset[0].keys()))

    return errors


# ============================================================
# SENSOR AUDIT
# ============================================================

def audit_sensor_data(dataset):

    print_section("2. SENSOR DATA AUDIT")

    errors = 0
    total_missing = 0
    total_values = 0

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            continue

        if not {"sensor_values", "feature_mask"}.issubset(sample):
            continue

        values = np.asarray(sample["sensor_values"])
        mask = np.asarray(sample["feature_mask"])

        if values.shape != (
            WINDOW_SIZE,
            EXPECTED_SENSOR_FEATURES
        ):
            print(
                f"[ERROR] Sample {index}: invalid sensor shape "
                f"{values.shape}"
            )
            errors += 1
            continue

        if mask.shape != values.shape:
            print(
                f"[ERROR] Sample {index}: mask shape "
                f"{mask.shape} differs from sensor shape {values.shape}"
            )
            errors += 1
            continue

        if not np.issubdtype(values.dtype, np.number):
            print(
                f"[ERROR] Sample {index}: sensor values are not numeric."
            )
            errors += 1
            continue

        if mask.dtype != np.bool_:
            print(
                f"[ERROR] Sample {index}: feature_mask is not boolean."
            )
            errors += 1

        expected_mask = np.isfinite(values)

        if not np.array_equal(mask, expected_mask):
            print(
                f"[ERROR] Sample {index}: feature_mask "
                "does not match finite sensor values."
            )
            errors += 1

        total_missing += int((~np.isfinite(values)).sum())
        total_values += values.size

    print("Expected sensor shape:", (WINDOW_SIZE, EXPECTED_SENSOR_FEATURES))
    print("Total sensor values:", f"{total_values:,}")
    print("Missing sensor values:", f"{total_missing:,}")

    if total_values:
        missing_percentage = (
            total_missing / total_values
        ) * 100

        print(
            "Missing percentage:",
            f"{missing_percentage:.2f}%"
        )

    if errors == 0:
        print("[OK] Sensor shapes and feature masks are consistent.")
    else:
        print("[ERROR] Sensor audit errors:", errors)

    return errors


# ============================================================
# TARGET AUDIT
# ============================================================

def audit_targets(dataset):

    print_section("3. TARGET AUDIT")

    errors = 0
    targets = []

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict) or "target" not in sample:
            continue

        target = sample["target"]

        if pd.isna(target):
            print(f"[ERROR] Sample {index}: missing target.")
            errors += 1
            continue

        if target not in (0, 1):
            print(
                f"[ERROR] Sample {index}: invalid target {target}."
            )
            errors += 1
            continue

        targets.append(int(target))

    if targets:
        target_counts = pd.Series(
            targets,
            name="target"
        ).value_counts().sort_index()

        print("\nTarget distribution:")

        for target, count in target_counts.items():
            percentage = count / len(targets) * 100

            print(
                f"Target {target}: {count} "
                f"({percentage:.2f}%)"
            )

    if errors == 0:
        print("\n[OK] All targets are binary and non-missing.")
    else:
        print("\n[ERROR] Target audit errors:", errors)

    return errors


# ============================================================
# TEMPORAL AUDIT
# ============================================================

def audit_timestamps(dataset):

    print_section("4. TEMPORAL AUDIT")

    errors = 0
    previous_target_timestamp = None

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            continue

        try:
            input_start = pd.Timestamp(
                sample["input_start_timestamp"]
            )

            input_end = pd.Timestamp(
                sample["input_end_timestamp"]
            )

            timestamp = pd.Timestamp(
                sample["timestamp"]
            )

            target_timestamp = pd.Timestamp(
                sample["target_timestamp"]
            )

        except (KeyError, TypeError, ValueError):
            print(
                f"[ERROR] Sample {index}: invalid or missing timestamps."
            )
            errors += 1
            continue

        if timestamp != input_end:
            print(
                f"[ERROR] Sample {index}: timestamp "
                "does not match input_end_timestamp."
            )
            errors += 1

        expected_end = input_start + pd.Timedelta(
            hours=WINDOW_SIZE - 1
        )

        if input_end != expected_end:
            print(
                f"[ERROR] Sample {index}: input window "
                "does not cover exactly 24 hourly positions."
            )
            errors += 1

        if target_timestamp != (
            input_end + pd.Timedelta(hours=1)
        ):
            print(
                f"[ERROR] Sample {index}: target is not "
                "the hour immediately after the input."
            )
            errors += 1

        if (
            previous_target_timestamp is not None
            and target_timestamp <= previous_target_timestamp
        ):
            print(
                f"[ERROR] Sample {index}: target timestamps "
                "are not strictly increasing."
            )
            errors += 1

        previous_target_timestamp = target_timestamp

    print("Samples checked:", len(dataset))

    if errors == 0:
        print("[OK] Temporal relationships are consistent.")
    else:
        print("[ERROR] Temporal audit errors:", errors)

    return errors


# ============================================================
# REPORT AUDIT
# ============================================================

def audit_reports(dataset):

    print_section("5. REPORT AUDIT")

    errors = 0
    samples_with_report = 0
    samples_without_report = 0

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            continue

        report_mask = sample.get("report_mask")
        report_id = sample.get("report_id")
        report_text = sample.get("report_text")
        period_start = sample.get("report_period_start")
        period_end = sample.get("report_period_end")

        if report_mask not in (0, 1):
            print(
                f"[ERROR] Sample {index}: invalid report_mask."
            )
            errors += 1
            continue

        if report_mask == 0:

            samples_without_report += 1

            if report_id is not None or report_text != "":
                print(
                    f"[ERROR] Sample {index}: inconsistent "
                    "empty report fields."
                )
                errors += 1

            if period_start is not None or period_end is not None:
                print(
                    f"[ERROR] Sample {index}: report period "
                    "must be None when report_mask is 0."
                )
                errors += 1

        else:

            samples_with_report += 1

            if not report_id:
                print(
                    f"[ERROR] Sample {index}: report ID is missing."
                )
                errors += 1

            if not isinstance(report_text, str) or not report_text.strip():
                print(
                    f"[ERROR] Sample {index}: report text is empty."
                )
                errors += 1

            try:
                start = pd.Timestamp(period_start)
                end = pd.Timestamp(period_end)
                cutoff = pd.Timestamp(sample["timestamp"])

                if pd.isna(start) or pd.isna(end):
                    raise ValueError("Invalid report period")

                if end < start:
                    raise ValueError("Report period end before start")

                # The report must not cover a period beyond
                # the prediction cutoff.
                if end.normalize() >= cutoff.normalize():
                    print(
                        f"[WARNING] Sample {index}: report period "
                        f"ends on {end.date()}, cutoff is "
                        f"{cutoff.date()}. Check period semantics."
                    )

            except (TypeError, ValueError, KeyError):
                print(
                    f"[ERROR] Sample {index}: invalid report dates."
                )
                errors += 1

    print("Samples with report:", samples_with_report)
    print("Samples without report:", samples_without_report)

    if errors == 0:
        print("[OK] Report fields are structurally consistent.")
    else:
        print("[ERROR] Report audit errors:", errors)

    print(
        "[INFO] Report period warnings require checking "
        "the meaning of period.end in the source JSON."
    )

    return errors


# ============================================================
# GLOBAL AUDIT
# ============================================================

def run_audit():

    dataset = load_dataset()

    total_errors = 0

    total_errors += audit_structure(dataset)
    total_errors += audit_sensor_data(dataset)
    total_errors += audit_targets(dataset)
    total_errors += audit_timestamps(dataset)
    total_errors += audit_reports(dataset)

    print_section("FINAL AUDIT RESULT")

    print("Total samples:", len(dataset))
    print("Total errors:", total_errors)

    if total_errors == 0:
        print("[OK] No structural or consistency errors detected.")
    else:
        print("[ERROR] Audit failed. Review the messages above.")

    print("\nAudit completed.")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    run_audit()
