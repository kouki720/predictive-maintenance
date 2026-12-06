
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


HISTORY_HOURS = 24
HORIZON_MINUTES = 60

STATUS_MAPPING = {
    "NORMAL": 0,
    "RECOVERING": 1,
    "BROKEN": 1,
}


def main():
    print("\n========== SENSOR SEQUENCE PREPARATION ==========\n")

    source_path = Path(get_path("paths.datasets.sensor_temporal"))
    output_path = Path(get_path("paths.fusion.sensor_sequences"))
    manifest_path = Path(get_path("paths.fusion.manifest"))

    if not source_path.exists():
        raise FileNotFoundError(
            f"Source dataset not found: {source_path}"
        )

    print(f"Source: {source_path}")
    print("Loading original temporal dataset...")

    df = pd.read_csv(source_path)

    required_columns = {"timestamp", "machine_status"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    df = df.dropna(subset=["timestamp", "machine_status"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    status = df["machine_status"].astype(str).str.upper()

    unknown_status = sorted(
        set(status.unique()) - set(STATUS_MAPPING)
    )

    if unknown_status:
        raise ValueError(
            f"Unknown machine statuses: {unknown_status}"
        )

    # Identify sensor columns only.
    excluded = {
        "timestamp",
        "machine_status",
    }

    sensor_columns = [
        col for col in df.columns
        if col not in excluded
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    if not sensor_columns:
        raise ValueError("No numeric sensor columns found.")

    print(f"Rows: {len(df):,}")
    print(f"Sensors: {len(sensor_columns)}")

    # Convert sensor values to numeric.
    df[sensor_columns] = df[sensor_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    df["_target"] = status.map(STATUS_MAPPING).astype("int8")

    # Hourly aggregation: mean, standard deviation and
    # missing-value fraction for each sensor.
    indexed = df.set_index("timestamp")

    hourly_mean = indexed[sensor_columns].resample("1h").mean()
    hourly_std = indexed[sensor_columns].resample("1h").std()
    hourly_missing = (
        indexed[sensor_columns]
        .resample("1h")
        .apply(lambda x: x.isna().mean())
    )

    hourly_target = indexed["_target"].resample("1h").last()

    feature_frames = []

    for sensor in sensor_columns:
        feature_frames.append(
            hourly_mean[sensor].rename(f"{sensor}_mean")
        )
        feature_frames.append(
            hourly_std[sensor].rename(f"{sensor}_std")
        )
        feature_frames.append(
            hourly_missing[sensor].rename(
                f"{sensor}_missing_fraction"
            )
        )

    features = pd.concat(feature_frames, axis=1)

    # Keep only hours with an observed target.
    valid_hours = hourly_target.notna()
    features = features.loc[valid_hours]
    hourly_target = hourly_target.loc[valid_hours]

    # Do not silently bridge gaps in the hourly timeline.
    expected_index = pd.date_range(
        start=features.index.min(),
        end=features.index.max(),
        freq="1h",
    )

    if not features.index.equals(expected_index):
        raise ValueError(
            "Hourly timeline contains missing hours. "
            "Resolve or explicitly handle these gaps before "
            "building sequences."
        )

    X_list = []
    y_list = []
    sequence_masks = []
    missing_masks = []
    sample_timestamps = []

    feature_values = features.to_numpy(dtype=np.float32)
    target_values = hourly_target.to_numpy(dtype=np.int8)

    # A sample ending at hour t uses [t-24h, t).
    # Its target is the machine state at t+60 minutes.
    for end in range(HISTORY_HOURS, len(features)):
        target_position = end

        target_time = features.index[target_position] + pd.Timedelta(
            minutes=HORIZON_MINUTES
        )

        source_target_time = target_time

        if source_target_time not in indexed.index:
            # The target must correspond to an exact source timestamp.
            continue

        window = feature_values[
            end - HISTORY_HOURS:end
        ]

        if window.shape != (HISTORY_HOURS, len(sensor_columns) * 3):
            continue

        target_row = indexed.loc[source_target_time, "_target"]

        if isinstance(target_row, pd.Series):
            raise ValueError("Duplicate target timestamp.")

        # Preserve NaNs; masks indicate missing feature values.
        missing_mask = np.isnan(window)
        sequence_mask = np.ones(HISTORY_HOURS, dtype=np.uint8)

        X_list.append(window)
        y_list.append(int(target_row))
        sequence_masks.append(sequence_mask)
        missing_masks.append(missing_mask)
        sample_timestamps.append(features.index[end].isoformat())

    if not X_list:
        raise ValueError("No valid sequences were generated.")

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int8)
    sequence_mask = np.asarray(sequence_masks, dtype=np.uint8)
    missing_mask = np.asarray(missing_masks, dtype=bool)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        sequence_mask=sequence_mask,
        missing_mask=missing_mask,
        sensor_columns=np.asarray(sensor_columns),
        feature_names=np.asarray(features.columns),
        timestamps=np.asarray(sample_timestamps),
    )

    manifest = {
        "source": str(source_path),
        "output": str(output_path),
        "history_hours": HISTORY_HOURS,
        "prediction_horizon_minutes": HORIZON_MINUTES,
        "target_definition": {
            "NORMAL": 0,
            "RECOVERING": 1,
            "BROKEN": 1,
        },
        "sensor_count": len(sensor_columns),
        "features_per_hour": len(sensor_columns) * 3,
        "sequence_shape": list(X.shape),
        "target_shape": list(y.shape),
        "class_distribution": {
            "NORMAL": int((y == 0).sum()),
            "NON_NORMAL": int((y == 1).sum()),
        },
        "missing_feature_values": int(missing_mask.sum()),
        "infinities": int(np.isinf(X).sum()),
        "nan_values": int(np.isnan(X).sum()),
        "machine_status_used_as_input": False,
    }

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)

    print("\n========== RESULTS ==========")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"NORMAL: {(y == 0).sum():,}")
    print(f"NON_NORMAL: {(y == 1).sum():,}")
    print(f"Missing values: {missing_mask.sum():,}")
    print(f"NaN values: {np.isnan(X).sum():,}")
    print(f"Infinities: {np.isinf(X).sum():,}")
    print(f"Saved: {output_path}")
    print(f"Manifest: {manifest_path}")
    print("\nPreparation completed.")


if __name__ == "__main__":
    main()
