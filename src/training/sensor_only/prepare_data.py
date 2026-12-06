
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


HISTORY_HOURS = 24
HORIZON_MINUTES = 60

TIMESTAMP_COLUMN = "timestamp"
TARGET_COLUMN = "machine_status"

STATUS_MAPPING = {
    "NORMAL": 0,
    "RECOVERING": 1,
    "BROKEN": 1,
}


def load_source():
    source_path = Path(
        get_path("paths.datasets.sensor_pre_simulation")
    )

    if not source_path.exists():
        raise FileNotFoundError(
            f"Source file not found: {source_path}"
        )

    print(f"Loading source: {source_path}")

    df = pd.read_csv(source_path)

    required = {TIMESTAMP_COLUMN, TARGET_COLUMN}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce"
    )

    df = df.dropna(
        subset=[TIMESTAMP_COLUMN, TARGET_COLUMN]
    )

    df = df.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    if df[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    df[TARGET_COLUMN] = (
        df[TARGET_COLUMN].astype(str).str.upper()
    )

    unknown = (
        set(df[TARGET_COLUMN].unique())
        - set(STATUS_MAPPING)
    )

    if unknown:
        raise ValueError(
            f"Unknown machine statuses: {sorted(unknown)}"
        )

    df["_target_binary"] = (
        df[TARGET_COLUMN].map(STATUS_MAPPING).astype("int8")
    )

    return df, source_path


def identify_sensors(df):
    excluded = {
        TIMESTAMP_COLUMN,
        TARGET_COLUMN,
        "_target_binary",
    }

    sensors = [
        column
        for column in df.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    if not sensors:
        raise ValueError("No numeric sensor columns found.")

    return sensors


def aggregate_hourly(df, sensors):
    indexed = df.set_index(TIMESTAMP_COLUMN)

    numeric = indexed[sensors].apply(
        pd.to_numeric,
        errors="coerce"
    )

    hourly_mean = numeric.resample("1h").mean()
    hourly_std = numeric.resample("1h").std()
    hourly_missing = numeric.resample("1h").apply(
        lambda values: values.isna().mean()
    )

    features = {}

    for sensor in sensors:
        features[f"{sensor}_mean"] = hourly_mean[sensor]
        features[f"{sensor}_std"] = hourly_std[sensor]
        features[f"{sensor}_missing_fraction"] = (
            hourly_missing[sensor]
        )

    features = pd.DataFrame(features)

    return features


def build_sequences(df, features, sensors):
    # Direct mapping from original timestamps to binary labels.
    # This ensures that the target is taken at the exact
    # requested timestamp, not from an hourly aggregation.
    target_lookup = dict(
        zip(
            df[TIMESTAMP_COLUMN],
            df["_target_binary"]
        )
    )

    X_sequences = []
    y_values = []
    missing_masks = []
    timestamps = []
    target_timestamps = []

    feature_values = features.to_numpy(dtype=np.float32)

    for end in range(HISTORY_HOURS, len(features)):
        # Observation window: [t - 24h, t)
        window_start = end - HISTORY_HOURS
        prediction_time = features.index[end]

        # Exact prediction horizon.
        target_time = (
            prediction_time
            + pd.Timedelta(minutes=HORIZON_MINUTES)
        )

        # The exact timestamp must exist in the original data.
        if target_time not in target_lookup:
            continue

        window = feature_values[window_start:end]

        expected_shape = (
            HISTORY_HOURS,
            len(sensors) * 3
        )

        if window.shape != expected_shape:
            continue

        target = target_lookup[target_time]

        X_sequences.append(window)
        y_values.append(int(target))
        missing_masks.append(np.isnan(window))

        timestamps.append(prediction_time.isoformat())
        target_timestamps.append(target_time.isoformat())

    if not X_sequences:
        raise ValueError("No valid sequences generated.")

    X = np.stack(X_sequences).astype(np.float32)
    y = np.asarray(y_values, dtype=np.int64)
    missing_mask = np.stack(missing_masks).astype(bool)

    return (
        X,
        y,
        missing_mask,
        timestamps,
        target_timestamps,
    )


def main():
    print("\n========== SENSOR-ONLY DATA PREPARATION ==========\n")

    df, source_path = load_source()
    sensors = identify_sensors(df)

    print(f"Source rows: {len(df):,}")
    print(f"Sensor count: {len(sensors)}")
    print(
        f"Date range: {df[TIMESTAMP_COLUMN].min()} "
        f"-> {df[TIMESTAMP_COLUMN].max()}"
    )

    print("\nAggregating sensor measurements hourly...")

    features = aggregate_hourly(df, sensors)

    print("Building 24-hour sequences...")
    print("Target: exact machine state at +60 minutes")

    (
        X,
        y,
        missing_mask,
        timestamps,
        target_timestamps,
    ) = build_sequences(df, features, sensors)

    output_dir = Path(
        get_path("paths.training.sensor_only")
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = output_dir / "sensor_dataset.npz"
    manifest_path = (
        output_dir / "sensor_dataset_manifest.json"
    )

    np.savez_compressed(
        dataset_path,
        X=X,
        y=y,
        missing_mask=missing_mask,
        timestamps=np.asarray(timestamps),
        target_timestamps=np.asarray(target_timestamps),
        sensor_names=np.asarray(sensors),
        feature_names=np.asarray(features.columns),
    )

    manifest = {
        "source": str(source_path),
        "dataset": str(dataset_path),
        "history_hours": HISTORY_HOURS,
        "prediction_horizon_minutes": HORIZON_MINUTES,
        "observation_window": "[t-24h, t)",
        "target_definition": {
            "target_timestamp": "t+60 minutes",
            "NORMAL": 0,
            "RECOVERING": 1,
            "BROKEN": 1,
        },
        "sensor_count": len(sensors),
        "features_per_hour": len(sensors) * 3,
        "X_shape": list(X.shape),
        "y_shape": list(y.shape),
        "classes": {
            "NORMAL": int((y == 0).sum()),
            "NON_NORMAL": int((y == 1).sum()),
        },
        "missing_values": int(missing_mask.sum()),
        "nan_values": int(np.isnan(X).sum()),
        "infinities": int(np.isinf(X).sum()),
        "machine_status_used_as_input": False,
        "target_retrieved_from_original_timestamp": True,
    }

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== DATASET RESULTS ==========")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"NORMAL: {(y == 0).sum():,}")
    print(f"NON_NORMAL: {(y == 1).sum():,}")
    print(f"NaN values: {np.isnan(X).sum():,}")
    print(f"Missing mask: {missing_mask.shape}")
    print(f"Infinities: {np.isinf(X).sum():,}")

    print(f"\nFirst observation: {timestamps[0]}")
    print(f"First target: {target_timestamps[0]}")

    print(f"\nLast observation: {timestamps[-1]}")
    print(f"Last target: {target_timestamps[-1]}")

    print(f"\nSaved dataset: {dataset_path}")
    print(f"Saved manifest: {manifest_path}")

    print("\nPreparation completed.")


if __name__ == "__main__":
    main()
