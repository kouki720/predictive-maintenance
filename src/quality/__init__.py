
import json

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


TIMESTAMP_COLUMN = "timestamp"
STATUS_COLUMN = "machine_status"
EXPECTED_INTERVAL = pd.Timedelta(minutes=1)


def build_missing_sequences(mask, timestamps):
    """Détecte les séquences consécutives de valeurs manquantes."""

    sequences = []
    start = None
    previous_timestamp = None
    missing_rows = 0

    for is_missing, timestamp in zip(mask, timestamps):

        if not is_missing:
            if start is not None:
                sequences.append({
                    "start": start.isoformat(),
                    "end": previous_timestamp.isoformat(),
                    "missing_rows": missing_rows,
                    "duration_minutes": missing_rows,
                })

            start = None
            missing_rows = 0
            previous_timestamp = timestamp
            continue

        if (
            start is None
            or timestamp - previous_timestamp != EXPECTED_INTERVAL
        ):
            if start is not None:
                sequences.append({
                    "start": start.isoformat(),
                    "end": previous_timestamp.isoformat(),
                    "missing_rows": missing_rows,
                    "duration_minutes": missing_rows,
                })

            start = timestamp
            missing_rows = 1

        else:
            missing_rows += 1

        previous_timestamp = timestamp

    if start is not None:
        sequences.append({
            "start": start.isoformat(),
            "end": previous_timestamp.isoformat(),
            "missing_rows": missing_rows,
            "duration_minutes": missing_rows,
        })

    return sequences


def main():

    # --------------------------------------------------
    # 1. Paths
    # --------------------------------------------------

    source_file = get_path("paths.datasets.sensor_selected")
    output_file = get_path("paths.quality.sensor_dataset")
    report_file = get_path("paths.quality.report")

    print("========== SENSOR QUALITY PIPELINE ==========")

    # --------------------------------------------------
    # 2. Load historical dataset
    # --------------------------------------------------

    print("\n[1/5] Loading historical dataset...")

    if not source_file.is_file():
        raise FileNotFoundError(source_file)

    df = pd.read_csv(source_file)

    if df.empty:
        raise ValueError("Le dataset source est vide.")

    original_columns = df.columns.tolist()
    original_rows = len(df)

    print(f"Rows: {original_rows}")
    print(f"Columns: {len(original_columns)}")

    # --------------------------------------------------
    # 3. Validate timestamps and sensors
    # --------------------------------------------------

    print("\n[2/5] Validating source...")

    if TIMESTAMP_COLUMN not in df.columns:
        raise ValueError("Colonne timestamp absente.")

    if STATUS_COLUMN not in df.columns:
        raise ValueError("Colonne machine_status absente.")

    timestamps = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError("Timestamps invalides détectés.")

    if timestamps.duplicated().any():
        raise ValueError("Timestamps dupliqués détectés.")

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Les timestamps ne sont pas chronologiques.")

    sensor_columns = [
        column for column in df.columns
        if column not in [TIMESTAMP_COLUMN, STATUS_COLUMN]
    ]

    non_numeric = [
        column for column in sensor_columns
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if non_numeric:
        raise TypeError(
            f"Capteurs non numériques : {non_numeric}"
        )

    print(f"Sensors: {len(sensor_columns)}")
    print("Source validation: OK")

    # --------------------------------------------------
    # 4. Generate quality indicators
    # --------------------------------------------------

    print("\n[3/5] Generating quality indicators...")

    quality_df = df.copy()
    missing_masks = {}

    for sensor in sensor_columns:

        mask = df[sensor].isna()
        missing_masks[sensor] = mask

        indicator = f"{sensor}_is_missing"

        if indicator in quality_df.columns:
            raise ValueError(
                f"Indicateur déjà présent : {indicator}"
            )

        quality_df[indicator] = mask.astype("int8")

    missing_count = pd.DataFrame(
        missing_masks,
        index=df.index,
    ).sum(axis=1)

    quality_df["missing_sensor_count"] = (
        missing_count.astype("int16")
    )

    quality_df["available_sensor_count"] = (
        len(sensor_columns) - missing_count
    ).astype("int16")

    quality_df["missing_sensor_percentage"] = (
        missing_count / len(sensor_columns) * 100
    ).round(4)

    quality_df["available_sensor_percentage"] = (
        quality_df["available_sensor_count"]
        / len(sensor_columns) * 100
    ).round(4)

    # --------------------------------------------------
    # 5. Generate quality report
    # --------------------------------------------------

    print("\n[4/5] Generating quality report...")

    sensor_report = {}
    total_missing = 0
    total_infinite = 0

    for sensor in sensor_columns:

        mask = missing_masks[sensor]
        missing_values = int(mask.sum())

        infinite_values = int(
            np.isinf(df[sensor].dropna()).sum()
        )

        total_missing += missing_values
        total_infinite += infinite_values

        sequences = build_missing_sequences(
            mask.tolist(),
            timestamps.tolist(),
        )

        longest_sequence = max(
            sequences,
            key=lambda item: item["missing_rows"],
            default=None,
        )

        sensor_report[sensor] = {
            "missing_values": missing_values,
            "missing_percentage": round(
                missing_values / original_rows * 100,
                4,
            ),
            "infinite_values": infinite_values,
            "missing_sequences_count": len(sequences),
            "longest_missing_sequence": longest_sequence,
            "missing_sequences": sequences,
        }

    temporal_gaps = int(
        (timestamps.diff() > EXPECTED_INTERVAL).sum()
    )

    report = {
        "source": str(source_file),
        "dataset": {
            "rows": original_rows,
            "original_columns": len(original_columns),
            "quality_columns_added": len(quality_df.columns)
            - len(original_columns),
            "total_columns": len(quality_df.columns),
            "sensor_count": len(sensor_columns),
            "start_timestamp": timestamps.min().isoformat(),
            "end_timestamp": timestamps.max().isoformat(),
        },
        "global_quality": {
            "total_missing_values": total_missing,
            "total_infinite_values": total_infinite,
            "temporal_gaps_count": temporal_gaps,
            "rows_with_missing_sensors": int(
                (missing_count > 0).sum()
            ),
            "rows_without_missing_sensors": int(
                (missing_count == 0).sum()
            ),
        },
        "sensors": sensor_report,
    }

    # --------------------------------------------------
    # 6. Save outputs
    # --------------------------------------------------

    print("\n[5/5] Saving outputs...")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    quality_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8",
    )

    with report_file.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # 7. Final verification
    # --------------------------------------------------

    assert len(quality_df) == original_rows
    assert quality_df[original_columns].equals(df)

    print("\n========== FINAL RESULT ==========")
    print(f"Rows: {len(quality_df)}")
    print(f"Original columns: {len(original_columns)}")
    print(f"New quality columns: {len(quality_df.columns) - len(original_columns)}")
    print(f"Total missing values: {total_missing}")
    print(f"Infinite values: {total_infinite}")
    print(f"Output CSV: {output_file}")
    print(f"Quality report: {report_file}")
    print("Original measurements preserved: YES")
    print("Source file modified: NO")
    print("Simulation data included: NO")
    print("=================================")


if __name__ == "__main__":
    main()
