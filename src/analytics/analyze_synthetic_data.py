
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path(
    get_path("paths.datasets.sensor_selected")
)

EXPECTED_STATES = [
    "NORMAL",
    "BROKEN",
    "RECOVERING",
]

# ============================================================
# UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def detect_timestamp_column(df):
    candidates = [
        "timestamp",
        "datetime",
        "date_time",
        "date",
    ]

    for column in df.columns:
        if column.lower() in candidates:
            return column

    raise ValueError(
        "No timestamp column found in the dataset."
    )


def detect_status_column(df):
    candidates = [
        "machine_status",
        "status",
        "machine_state",
    ]

    for column in df.columns:
        if column.lower() in candidates:
            return column

    raise ValueError(
        "No machine status column found."
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    print_section("DATASET LOADING")

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    timestamp_col = detect_timestamp_column(df)
    status_col = detect_status_column(df)

    df[timestamp_col] = pd.to_datetime(
        df[timestamp_col],
        errors="coerce"
    )

    df[status_col] = (
        df[status_col]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    print(f"Dataset path : {DATASET_PATH}")
    print(f"Rows         : {len(df):,}")
    print(f"Columns      : {len(df.columns)}")
    print(f"Timestamp    : {timestamp_col}")
    print(f"Status       : {status_col}")

    print(
        f"Date range   : {df[timestamp_col].min()} "
        f"-> {df[timestamp_col].max()}"
    )

    return df, timestamp_col, status_col


# ============================================================
# 1. STRUCTURAL ANALYSIS
# ============================================================

def analyze_structure(df, timestamp_col, status_col):

    print_section("1. DATASET STRUCTURE")

    print("\nColumn types:")
    print(df.dtypes.to_string())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nDuplicate timestamps:")
    print(df[timestamp_col].duplicated().sum())

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    sensor_columns = [
        column
        for column in numeric_columns
        if column != status_col
    ]

    print(f"\nNumeric columns: {len(numeric_columns)}")
    print(f"Potential sensor columns: {len(sensor_columns)}")

    return sensor_columns


# ============================================================
# 2. MACHINE STATUS DISTRIBUTION
# ============================================================

def analyze_status_distribution(df, status_col):

    print_section("2. MACHINE STATUS DISTRIBUTION")

    counts = df[status_col].value_counts(
        dropna=False
    )

    percentages = (
        df[status_col]
        .value_counts(normalize=True, dropna=False)
        * 100
    )

    result = pd.DataFrame({
        "count": counts,
        "percentage": percentages.round(3),
    })

    print(result.to_string())

    print("\nExpected historical states:")

    for state in EXPECTED_STATES:
        count = int((df[status_col] == state).sum())
        print(f"{state:15s}: {count:,}")

    unexpected = sorted(
        set(df[status_col].dropna().unique())
        - set(EXPECTED_STATES)
    )

    print("\nUnexpected states:", unexpected)

    return result


# ============================================================
# 3. TEMPORAL ANALYSIS
# ============================================================

def analyze_temporal_behavior(
    df,
    timestamp_col,
    status_col
):

    print_section("3. TEMPORAL BEHAVIOR")

    data = (
        df[[timestamp_col, status_col]]
        .dropna()
        .sort_values(timestamp_col)
        .reset_index(drop=True)
    )

    differences = data[timestamp_col].diff()

    positive_differences = differences[
        differences > pd.Timedelta(0)
    ]

    if positive_differences.empty:
        print("Unable to determine sampling frequency.")
        return

    expected_interval = positive_differences.median()

    print(
        f"Median sampling interval: {expected_interval}"
    )

    print(
        "Largest time interval: "
        f"{positive_differences.max()}"
    )

    print(
        "Intervals different from median: "
        f"{(positive_differences != expected_interval).sum():,}"
    )

    # Separate sequences when the status changes
    # or when a temporal gap is detected.

    new_sequence = (
        data[status_col].ne(data[status_col].shift())
        | differences.ne(expected_interval)
    )

    data["sequence_id"] = (
    new_sequence
    .astype("int64")
    .cumsum()
)

    sequences = (
        data.groupby(
            ["sequence_id", status_col],
            dropna=False
        )
        .agg(
            start=(timestamp_col, "min"),
            end=(timestamp_col, "max"),
            observations=(timestamp_col, "size"),
        )
        .reset_index()
    )

    sequences["duration_minutes"] = (
        sequences["observations"] - 1
    ) * expected_interval.total_seconds() / 60

    print("\nNumber of continuous sequences:")
    print(len(sequences))

    print("\nSequence count by state:")
    print(
        sequences[status_col]
        .value_counts()
        .to_string()
    )

    print("\nDuration statistics by state (minutes):")

    duration_stats = (
        sequences.groupby(status_col)["duration_minutes"]
        .agg(["count", "mean", "median", "min", "max"])
        .round(2)
    )

    print(duration_stats.to_string())

    print("\nLongest sequences by state:")

    for state in EXPECTED_STATES:
        state_sequences = sequences[
            sequences[status_col] == state
        ]

        if state_sequences.empty:
            print(f"\n{state}: no sequence")
            continue

        print(f"\n{state}:")
        print(
            state_sequences.nlargest(
                5,
                "duration_minutes"
            )[
                [
                    "start",
                    "end",
                    "observations",
                    "duration_minutes",
                ]
            ].to_string(index=False)
        )

    return sequences


# ============================================================
# 4. STATE TRANSITIONS
# ============================================================

def analyze_transitions(
    df,
    timestamp_col,
    status_col
):

    print_section("4. MACHINE STATE TRANSITIONS")

    data = (
        df[[timestamp_col, status_col]]
        .dropna()
        .sort_values(timestamp_col)
        .reset_index(drop=True)
    )

    differences = data[timestamp_col].diff()

    positive = differences[
        differences > pd.Timedelta(0)
    ]

    if positive.empty:
        print("Cannot calculate transitions.")
        return

    expected_interval = positive.median()

    valid_pairs = differences.eq(expected_interval)

    previous_states = data[status_col].shift()

    transitions = pd.DataFrame({
        "from": previous_states[valid_pairs],
        "to": data.loc[valid_pairs, status_col],
    })

    transitions = transitions[
        transitions["from"] != transitions["to"]
    ]

    if transitions.empty:
        print("No state transitions found.")
        return

    matrix = pd.crosstab(
        transitions["from"],
        transitions["to"]
    )

    print("\nTransition matrix:")
    print(matrix.to_string())

    print("\nIndividual transitions:")
    print(
        transitions.value_counts()
        .rename("count")
        .to_string()
    )


# ============================================================
# 5. MISSING VALUES AND SENSOR STATISTICS
# ============================================================

def analyze_sensor_quality(df, sensor_columns):

    print_section("5. SENSOR QUALITY")

    missing = pd.DataFrame({
        "missing_count": df[sensor_columns].isna().sum(),
        "missing_percentage": (
            df[sensor_columns].isna().mean() * 100
        ).round(3),
    })

    missing = missing.sort_values(
        "missing_percentage",
        ascending=False
    )

    print("\nMissing values by sensor:")
    print(missing.to_string())

    print("\nInfinite values:")

    numeric = df[sensor_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    infinite_counts = {}

    for column in sensor_columns:
        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        infinite_counts[column] = int(
            np.isinf(values).sum()
        )

    print(pd.Series(infinite_counts).to_string())

    print("\nSensor statistics:")
    print(
        numeric.describe()
        .T.round(3)
        .to_string()
    )


# ============================================================
# 6. SENSOR ANALYSIS BY MACHINE STATE
# ============================================================

def analyze_sensors_by_state(
    df,
    status_col,
    sensor_columns
):

    print_section("6. SENSOR STATISTICS BY STATE")

    for state in EXPECTED_STATES:

        subset = df[
            df[status_col] == state
        ]

        print(f"\n--- {state} ---")
        print(f"Observations: {len(subset):,}")

        if subset.empty:
            print("No data available.")
            continue

        statistics = (
            subset[sensor_columns]
            .describe()
            .T[
                ["mean", "std", "min", "50%", "max"]
            ]
            .round(3)
        )

        print(statistics.to_string())


# ============================================================
# 7. SENSOR CORRELATIONS
# ============================================================

def analyze_correlations(df, sensor_columns):

    print_section("7. SENSOR CORRELATIONS")

    correlation = df[
        sensor_columns
    ].corr(method="pearson")

    pairs = []

    for first, second in combinations(
        sensor_columns,
        2
    ):
        value = correlation.loc[first, second]

        if pd.notna(value):
            pairs.append({
                "sensor_1": first,
                "sensor_2": second,
                "correlation": value,
            })

    pairs_df = pd.DataFrame(pairs)

    if pairs_df.empty:
        print("No valid correlations.")
        return

    pairs_df["absolute_correlation"] = (
        pairs_df["correlation"].abs()
    )

    print("\nTop 15 strongest correlations:")

    print(
        pairs_df.nlargest(
            15,
            "absolute_correlation"
        )[
            [
                "sensor_1",
                "sensor_2",
                "correlation",
            ]
        ].round(4).to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("#" * 70)
    print("PREDICTIVE MAINTENANCE - SYNTHETIC DATA STUDY")
    print("#" * 70)

    df, timestamp_col, status_col = load_dataset()

    sensor_columns = analyze_structure(
        df,
        timestamp_col,
        status_col
    )

    analyze_status_distribution(
        df,
        status_col
    )

    analyze_temporal_behavior(
        df,
        timestamp_col,
        status_col
    )

    analyze_transitions(
        df,
        timestamp_col,
        status_col
    )

    analyze_sensor_quality(
        df,
        sensor_columns
    )

    analyze_sensors_by_state(
        df,
        status_col,
        sensor_columns
    )

    analyze_correlations(
        df,
        sensor_columns
    )

    print_section("EDA STUDY COMPLETED")

    print("Original dataset was not modified.")


if __name__ == "__main__":
    main()
