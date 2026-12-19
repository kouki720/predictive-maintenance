
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from src.fusion_v2.dataset.modality_loader import load_modalities


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_FILE = (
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
TARGET_COLUMN = "target"


# ============================================================
# REPORT ALIGNMENT
# ============================================================

def get_latest_available_report(
    reports_dataframe,
    prediction_cutoff
):
    """
    Select the most recent report available before the prediction cutoff.
    """

    available_reports = reports_dataframe[
        reports_dataframe["available_at"] <= prediction_cutoff
    ]

    if available_reports.empty:
        return None

    return available_reports.sort_values(
        ["available_at", "period_end", "report_id"],
        kind="stable"
    ).iloc[-1]


# ============================================================
# MULTIMODAL DATASET
# ============================================================

def build_multimodal_dataset():

    print("\n========== MULTIMODAL DATASET CONSTRUCTION ==========\n")

    modalities = load_modalities()

    sensor_data = modalities["sensor_data"]
    sensor_features = modalities["sensor_features"]
    timestamp_column = modalities["timestamp_column"]
    reports_data = modalities["reports_data"]

    if len(sensor_data) <= WINDOW_SIZE:
        raise ValueError(
            f"Not enough hourly sensor records. "
            f"Required: more than {WINDOW_SIZE}, "
            f"found: {len(sensor_data)}."
        )

    samples = []

    skipped_incomplete_windows = 0
    skipped_missing_targets = 0

    # The target hour starts immediately after the 24-hour input window.
    for target_index in range(WINDOW_SIZE, len(sensor_data)):

        input_start_index = target_index - WINDOW_SIZE

        input_window = sensor_data.iloc[
            input_start_index:target_index
        ].copy()

        target_row = sensor_data.iloc[target_index]

        # ----------------------------------------------------
        # 1. CHECK THE 24-HOUR WINDOW
        # ----------------------------------------------------

        expected_timestamps = pd.date_range(
            start=input_window[timestamp_column].iloc[0],
            periods=WINDOW_SIZE,
            freq="1h"
        )

        actual_timestamps = (
            input_window[timestamp_column]
            .reset_index(drop=True)
            .to_numpy()
        )

        if not np.array_equal(
            actual_timestamps,
            expected_timestamps.to_numpy()
        ):
            skipped_incomplete_windows += 1
            continue

        # ----------------------------------------------------
        # 2. GET INPUT AND TARGET TIMESTAMPS
        # ----------------------------------------------------

        input_start_timestamp = (
            input_window[timestamp_column].iloc[0]
        )

        input_end_timestamp = (
            input_window[timestamp_column].iloc[-1]
        )

        target_timestamp = target_row[timestamp_column]

        if target_timestamp != (
            input_end_timestamp + pd.Timedelta(hours=1)
        ):
            skipped_incomplete_windows += 1
            continue

        # ----------------------------------------------------
        # 3. GET THE SENSOR INPUT
        # ----------------------------------------------------

        sensor_values = input_window[
            sensor_features
        ].to_numpy(dtype=np.float32)

        # True means the sensor value exists.
        # Missing measurements remain NaN in sensor_values.
        feature_mask = np.isfinite(sensor_values)

        # ----------------------------------------------------
        # 4. GET THE TARGET
        # ----------------------------------------------------

        target_value = target_row[TARGET_COLUMN]

        if pd.isna(target_value):
            skipped_missing_targets += 1
            continue

        target_value = int(target_value)

        if target_value not in (0, 1):
            raise ValueError(
                f"Invalid target value: {target_value}"
            )

        # ----------------------------------------------------
        # 5. SELECT THE REPORT
        # ----------------------------------------------------

        # The report must be aligned with the end of the
        # sensor input window, not the future target hour.
        report = get_latest_available_report(
            reports_data,
            input_end_timestamp
        )

        if report is None:
            report_id = None
            report_text = ""
            report_mask = 0
            report_period_start = None
            report_period_end = None

        else:
            report_id = report["report_id"]
            report_text = report["text"]
            report_mask = 1
            report_period_start = report["period_start"]
            report_period_end = report["period_end"]

        # ----------------------------------------------------
        # 6. BUILD ONE MULTIMODAL SAMPLE
        # ----------------------------------------------------

        sample = {
            # Prediction reference time: end of sensor history.
            "timestamp": input_end_timestamp,

            # The hour whose state must be predicted.
            "target_timestamp": target_timestamp,

            "input_start_timestamp": input_start_timestamp,
            "input_end_timestamp": input_end_timestamp,

            # Sensor modality: 24 hours × 20 features.
            "sensor_values": sensor_values,
            "feature_mask": feature_mask,

            # PDF report modality: existing prepared text.
            "report_id": report_id,
            "report_text": report_text,
            "report_mask": report_mask,
            "report_period_start": report_period_start,
            "report_period_end": report_period_end,

            # Binary label for the target hour.
            "target": target_value,
        }

        samples.append(sample)

    # ========================================================
    # VALIDATION
    # ========================================================

    if not samples:
        raise ValueError(
            "No multimodal samples were generated. "
            "Check the hourly sensor data and timestamps."
        )

    targets = np.array(
        [sample["target"] for sample in samples],
        dtype=np.int64
    )

    report_masks = np.array(
        [sample["report_mask"] for sample in samples],
        dtype=np.int8
    )

    print("\n========== DATASET SUMMARY ==========\n")

    print("Hourly sensor records:", len(sensor_data))
    print("Sensor features:", len(sensor_features))
    print("Input window:", WINDOW_SIZE, "hours")
    print("PDF reports loaded:", len(reports_data))
    print("Multimodal samples:", len(samples))

    print(
        "Samples with a report:",
        int(report_masks.sum())
    )

    print(
        "Samples without a report:",
        int((report_masks == 0).sum())
    )

    print("\nTarget distribution:")
    unique_targets, target_counts = np.unique(
        targets,
        return_counts=True
    )

    for target_value, count in zip(
        unique_targets,
        target_counts
    ):
        print(f"Target {target_value}: {count}")

    print("\nSkipped incomplete windows:", skipped_incomplete_windows)
    print("Skipped missing targets:", skipped_missing_targets)

    # ========================================================
    # SAVE DATASET
    # ========================================================

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "wb") as file:
        pickle.dump(
            samples,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print("\nDataset saved successfully:")
    print(OUTPUT_FILE)

    return samples


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    dataset = build_multimodal_dataset()

    print("\nMultimodal dataset construction completed.")
