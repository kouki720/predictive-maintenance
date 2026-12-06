
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

SENSOR_FILE = Path(
    get_path("paths.datasets.sensor_temporal")
)

REPORT_FILE = Path(
    get_path("paths.reports.reports_extracted")
)

OUTPUT_DIR = Path(
    get_path("paths.fusion.root")
)

SEQUENCE_FILE = Path(
    get_path("paths.fusion.sensor_sequences")
)

REPORT_TEXT_FILE = Path(
    get_path("paths.fusion.report_text")
)

MANIFEST_FILE = Path(
    get_path("paths.fusion.manifest")
)

START_DATE = pd.Timestamp("2026-04-01")
END_DATE = pd.Timestamp("2026-11-01")

EXPECTED_REPORTS = 31
EXPECTED_SENSORS = 20
EXPECTED_HOURLY_SAMPLES = 168
EXPECTED_ROWS_PER_HOUR = 60

# Correction décidée pour le projet.
REPORT_PERIOD_OVERRIDES = {
    "RPT-MNT-P23": {
        "start": "2026-09-02"
    }
}


# ============================================================
# LOAD SENSOR DATA
# ============================================================

def load_sensor_data():

    print("\n[1/6] Loading sensor dataset...")

    if not SENSOR_FILE.exists():
        raise FileNotFoundError(SENSOR_FILE)

    df = pd.read_csv(SENSOR_FILE)

    if "timestamp" not in df.columns:
        raise ValueError(
            "The sensor dataset must contain a timestamp column."
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df = df.dropna(subset=["timestamp"])

    df = df[
        (df["timestamp"] >= START_DATE)
        & (df["timestamp"] < END_DATE)
    ].copy()

    df = df.sort_values("timestamp")

    if df.empty:
        raise ValueError(
            "No sensor measurements found in the selected period."
        )

    if df["timestamp"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps detected. "
            "Resolve them before temporal aggregation."
        )

    excluded_columns = {
        "timestamp",
        "machine_status"
    }

    sensor_columns = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    for col in sensor_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    sensor_columns = [
        col for col in sensor_columns
        if df[col].notna().any()
    ]

    if len(sensor_columns) != EXPECTED_SENSORS:
        raise ValueError(
            f"Expected {EXPECTED_SENSORS} sensors, "
            f"found {len(sensor_columns)}: {sensor_columns}"
        )

    print(f"Rows selected: {len(df):,}")
    print(f"Sensors selected: {len(sensor_columns)}")
    print(
        f"Period: {df['timestamp'].min()} "
        f"-> {df['timestamp'].max()}"
    )

    return df, sensor_columns


# ============================================================
# HOURLY SENSOR AGGREGATION
# ============================================================

def aggregate_sensor_data(df, sensor_columns):

    print("\n[2/6] Aggregating sensor measurements hourly...")

    indexed = df.set_index("timestamp")

    hourly_mean = indexed[sensor_columns].resample("1h").mean()
    hourly_std = indexed[sensor_columns].resample("1h").std()
    hourly_count = indexed[sensor_columns].resample("1h").count()

    # Standard deviation of a single observation is undefined.
    # Zero is used only for that statistical case.
    hourly_std = hourly_std.fillna(0)

    missing_fraction = (
        1 - hourly_count / EXPECTED_ROWS_PER_HOUR
    ).clip(0, 1)

    feature_frames = []
    feature_names = []

    for sensor in sensor_columns:

        feature_frames.append(
            hourly_mean[[sensor]].rename(
                columns={sensor: f"{sensor}__mean"}
            )
        )
        feature_names.append(f"{sensor}__mean")

        feature_frames.append(
            hourly_std[[sensor]].rename(
                columns={sensor: f"{sensor}__std"}
            )
        )
        feature_names.append(f"{sensor}__std")

        feature_frames.append(
            missing_fraction[[sensor]].rename(
                columns={sensor: f"{sensor}__missing_fraction"}
            )
        )
        feature_names.append(
            f"{sensor}__missing_fraction"
        )

    hourly_features = pd.concat(
        feature_frames,
        axis=1
    )

    print(f"Hourly rows: {len(hourly_features):,}")
    print(f"Features per hour: {len(feature_names)}")

    return hourly_features, feature_names


# ============================================================
# LOAD REPORTS
# ============================================================

def load_reports():

    print("\n[3/6] Loading extracted reports...")

    if not REPORT_FILE.exists():
        raise FileNotFoundError(REPORT_FILE)

    with REPORT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    reports = data["reports"]

    if len(reports) != EXPECTED_REPORTS:
        raise ValueError(
            f"Expected {EXPECTED_REPORTS} reports, "
            f"found {len(reports)}."
        )

    return reports


# ============================================================
# TEMPORAL ALIGNMENT
# ============================================================

def align_reports_with_sensors(
    reports,
    hourly_features,
    feature_names
):

    print("\n[4/6] Aligning reports with sensor sequences...")

    sequences = []
    lengths = []
    report_ids = []
    report_starts = []
    report_ends = []
    report_texts = []
    manifest_records = []

    max_length = EXPECTED_HOURLY_SAMPLES

    for report in reports:

        metadata = report["metadata"]
        report_id = metadata["report_id"]

        start_value = metadata["period"]["start"]
        end_value = metadata["period"]["end"]

        # Apply the explicit project correction.
        override = REPORT_PERIOD_OVERRIDES.get(
            report_id,
            {}
        )

        start_value = override.get(
            "start",
            start_value
        )

        end_value = override.get(
            "end",
            end_value
        )

        start = pd.Timestamp(start_value)
        end = pd.Timestamp(end_value)

        if end < start:
            raise ValueError(
                f"Invalid period for {report_id}"
            )

        # End date is inclusive.
        period_end_exclusive = end + pd.Timedelta(days=1)

        expected_index = pd.date_range(
            start=start,
            end=period_end_exclusive,
            freq="1h",
            inclusive="left"
        )

        if len(expected_index) > max_length:
            raise ValueError(
                f"{report_id} exceeds {max_length} hours."
            )

        sequence = hourly_features.reindex(
            expected_index
        )

        values = sequence.to_numpy(
            dtype=np.float32
        )

        sequence_length = len(values)

        # Padding is zero, and the true length is stored separately.
        padded = np.zeros(
            (max_length, len(feature_names)),
            dtype=np.float32
        )

        padded[:sequence_length] = values

        sequences.append(padded)
        lengths.append(sequence_length)

        report_ids.append(report_id)
        report_starts.append(start.strftime("%Y-%m-%d"))
        report_ends.append(end.strftime("%Y-%m-%d"))

        sections = report["sections"]

        semantic_text = report.get(
            "semantic_text",
            ""
        )

        report_texts.append({
            "report_id": report_id,
            "period": {
                "start": start.strftime("%Y-%m-%d"),
                "end": end.strftime("%Y-%m-%d")
            },
            "semantic_text": semantic_text,
            "technical_findings": sections.get(
                "technical_findings", ""
            ),
            "diagnosis": sections.get(
                "diagnosis", ""
            ),
            "recommendations": sections.get(
                "recommendations", ""
            )
        })

        manifest_records.append({
            "report_id": report_id,
            "period_start": start.strftime("%Y-%m-%d"),
            "period_end": end.strftime("%Y-%m-%d"),
            "sequence_length_hours": sequence_length,
            "sensor_features": len(feature_names),
            "source_pdf": metadata["filename"],
            "period_corrected": bool(override)
        })

        print(
            f"{report_id}: "
            f"{sequence_length} hourly observations"
        )

    X = np.stack(sequences)

    return (
        X,
        np.array(lengths, dtype=np.int32),
        np.array(report_ids, dtype=str),
        np.array(report_starts, dtype=str),
        np.array(report_ends, dtype=str),
        report_texts,
        manifest_records
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    X,
    lengths,
    report_ids,
    report_starts,
    report_ends,
    feature_names,
    report_texts,
    manifest_records
):

    print("\n[5/6] Saving fusion datasets...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        SEQUENCE_FILE,
        X=X,
        lengths=lengths,
        report_ids=report_ids,
        report_starts=report_starts,
        report_ends=report_ends,
        feature_names=np.array(feature_names, dtype=str)
    )

    with REPORT_TEXT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report_texts,
            file,
            ensure_ascii=False,
            indent=4
        )

    manifest = {
        "project": "predictive-maintenance",
        "fusion_strategy": "intermediate_fusion",
        "period": {
            "start": START_DATE.strftime("%Y-%m-%d"),
            "end": "2026-10-31"
        },
        "sensor_aggregation": {
            "frequency": "1h",
            "statistics": [
                "mean",
                "std",
                "missing_fraction"
            ],
            "sensor_count": EXPECTED_SENSORS,
            "feature_count": len(feature_names),
            "sequence_max_length": EXPECTED_HOURLY_SAMPLES
        },
        "report_count": len(report_ids),
        "sequence_shape": list(X.shape),
        "report_alignment": manifest_records
    }

    with MANIFEST_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"Sensor sequences: {SEQUENCE_FILE}")
    print(f"Report text: {REPORT_TEXT_FILE}")
    print(f"Manifest: {MANIFEST_FILE}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("MULTIMODAL FUSION DATA PREPARATION")
    print("=" * 65)

    df, sensor_columns = load_sensor_data()

    hourly_features, feature_names = aggregate_sensor_data(
        df,
        sensor_columns
    )

    reports = load_reports()

    (
        X,
        lengths,
        report_ids,
        report_starts,
        report_ends,
        report_texts,
        manifest_records
    ) = align_reports_with_sensors(
        reports,
        hourly_features,
        feature_names
    )

    save_outputs(
        X,
        lengths,
        report_ids,
        report_starts,
        report_ends,
        feature_names,
        report_texts,
        manifest_records
    )

    print("\n[6/6] Final validation")

    print(f"Number of reports: {len(report_ids)}")
    print(f"Tensor shape: {X.shape}")
    print(f"Minimum sequence length: {lengths.min()}")
    print(f"Maximum sequence length: {lengths.max()}")
    print(f"Feature count: {len(feature_names)}")

    print("\nFusion preparation completed.")


if __name__ == "__main__":
    main()
