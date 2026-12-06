
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_FILE = get_path("paths.datasets.sensor_selected")

AUGMENTED_FILE = get_path(
    "paths.quality.augmented_sensor_dataset"
)

OUTPUT_FILE = get_path(
    "paths.datasets.sensor_pre_simulation"
)

TIMESTAMP_COLUMN = "timestamp"
STATUS_COLUMN = "machine_status"

GAP_START = pd.Timestamp("2026-09-01 00:00:00")
GAP_END = pd.Timestamp("2026-10-31 23:59:00")

EXPECTED_SENSOR_COUNT = 20
SAMPLING_INTERVAL = "1min"


# ============================================================
# VALIDATION
# ============================================================

def load_dataset(file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(f"Dataset is empty: {file_path}")

    required_columns = {
        TIMESTAMP_COLUMN,
        STATUS_COLUMN
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce"
    )

    if df[TIMESTAMP_COLUMN].isna().any():
        raise ValueError(
            f"Invalid timestamps in {file_path}"
        )

    return df


def validate_input_datasets(original, augmented):

    if list(original.columns) != list(augmented.columns):
        raise ValueError(
            "Original and augmented columns do not match."
        )

    if len(original) != len(augmented):
        raise ValueError(
            "Original and augmented row counts differ."
        )

    if not original[TIMESTAMP_COLUMN].equals(
        augmented[TIMESTAMP_COLUMN]
    ):
        raise ValueError(
            "Augmented timestamps differ from original timestamps."
        )

    if not original[STATUS_COLUMN].equals(
        augmented[STATUS_COLUMN]
    ):
        raise ValueError(
            "Machine statuses were modified during augmentation."
        )

    sensor_columns = [
        column
        for column in original.columns
        if column not in {
            TIMESTAMP_COLUMN,
            STATUS_COLUMN
        }
    ]

    if len(sensor_columns) != EXPECTED_SENSOR_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SENSOR_COUNT} sensors, "
            f"found {len(sensor_columns)}."
        )

    if not original[TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise ValueError(
            "Original dataset is not chronological."
        )

    if original[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError(
            "Original dataset contains duplicate timestamps."
        )

    if original[TIMESTAMP_COLUMN].max() + pd.Timedelta(
        minutes=1
    ) != GAP_START:
        raise ValueError(
            "The original dataset does not end immediately "
            "before the expected missing period."
        )

    return sensor_columns


# ============================================================
# GENERATE MISSING PERIOD
# ============================================================

def generate_missing_period():

    print("\n========== MISSING PERIOD GENERATION ==========\n")

    original = load_dataset(ORIGINAL_FILE)
    augmented = load_dataset(AUGMENTED_FILE)

    print(f"Original rows: {len(original):,}")
    print(f"Augmented rows: {len(augmented):,}")

    sensor_columns = validate_input_datasets(
        original,
        augmented
    )

    print(f"Sensors detected: {len(sensor_columns)}")

    # Generate all missing timestamps
    missing_timestamps = pd.date_range(
        start=GAP_START,
        end=GAP_END,
        freq=SAMPLING_INTERVAL
    )

    expected_missing_rows = len(missing_timestamps)

    print(f"\nMissing period start: {GAP_START}")
    print(f"Missing period end:   {GAP_END}")
    print(
        f"Expected missing observations: "
        f"{expected_missing_rows:,}"
    )

    # Use the last consecutive observations from augmented data.
    if len(augmented) < expected_missing_rows:
        raise ValueError(
            "Not enough augmented observations to generate "
            "the missing period."
        )

    generated = augmented.tail(
        expected_missing_rows
    ).copy()

    # Assign the missing timestamps.
    generated[TIMESTAMP_COLUMN] = missing_timestamps

    print(
        f"Generated observations: {len(generated):,}"
    )

    # Preserve original data and append generated observations.
    final_df = pd.concat(
        [original, generated],
        ignore_index=True
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    print("\n========== FINAL VALIDATION ==========\n")

    if len(final_df) != len(original) + expected_missing_rows:
        raise ValueError("Unexpected final row count.")

    if not final_df[TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise ValueError(
            "Final dataset is not chronologically ordered."
        )

    duplicate_count = final_df[TIMESTAMP_COLUMN].duplicated().sum()

    if duplicate_count:
        raise ValueError(
            f"Duplicate timestamps detected: {duplicate_count}"
        )

    expected_timeline = pd.date_range(
        start=original[TIMESTAMP_COLUMN].iloc[0],
        end=GAP_END,
        freq=SAMPLING_INTERVAL
    )

    if not final_df[TIMESTAMP_COLUMN].reset_index(
        drop=True
    ).equals(
        pd.Series(expected_timeline, name=TIMESTAMP_COLUMN)
    ):
        raise ValueError(
            "Final timeline is not continuous at one-minute frequency."
        )

    if not original.equals(
        final_df.iloc[:len(original)].reset_index(drop=True)
    ):
        raise ValueError(
            "Original observations were modified."
        )

    # ========================================================
    # SAVE
    # ========================================================

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8",
        date_format="%Y-%m-%d %H:%M:%S"
    )

    print("[PASS] Original observations preserved")
    print("[PASS] Missing timestamps generated")
    print("[PASS] Chronological order")
    print("[PASS] No duplicate timestamps")
    print("[PASS] Continuous one-minute timeline")

    print(f"\nOriginal rows:  {len(original):,}")
    print(f"Generated rows: {expected_missing_rows:,}")
    print(f"Final rows:     {len(final_df):,}")

    print(f"\nOutput: {OUTPUT_FILE}")

    print("\n========== GENERATION COMPLETED ==========\n")

    return final_df


if __name__ == "__main__":
    generate_missing_period()
