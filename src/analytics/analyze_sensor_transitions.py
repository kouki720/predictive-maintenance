
"""
Sensor Transition Analysis
--------------------------
Analyse les variations des capteurs autour des transitions
entre NORMAL, BROKEN et RECOVERING.

Source : sensor_selected.csv
Le dataset original n'est jamais modifié.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

TIMESTAMP_COL = "timestamp"
STATUS_COL = "machine_status"

WINDOW_SIZE = 30

EXPECTED_STATES = {
    "NORMAL",
    "BROKEN",
    "RECOVERING",
}


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    source_path = Path(
        get_path("paths.datasets.sensor_selected")
    )

    if not source_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {source_path}"
        )

    print(f"Source dataset: {source_path}")

    df = pd.read_csv(source_path)

    required = {
        TIMESTAMP_COL,
        STATUS_COL,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df[TIMESTAMP_COL] = pd.to_datetime(
        df[TIMESTAMP_COL],
        errors="coerce"
    )

    if df[TIMESTAMP_COL].isna().any():
        raise ValueError("Invalid timestamps detected.")

    df[STATUS_COL] = (
        df[STATUS_COL]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    unexpected = (
        set(df[STATUS_COL].dropna().unique())
        - EXPECTED_STATES
    )

    if unexpected:
        raise ValueError(
            f"Unexpected states: {unexpected}"
        )

    df = (
        df.sort_values(TIMESTAMP_COL)
        .reset_index(drop=True)
    )

    if df[TIMESTAMP_COL].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    sensor_columns = [
        col
        for col in df.select_dtypes(include="number").columns
        if col != STATUS_COL
    ]

    if not sensor_columns:
        raise ValueError("No numeric sensor columns found.")

    return df, sensor_columns


# ============================================================
# DETECT TRANSITIONS
# ============================================================

def detect_transitions(df):

    previous_state = df[STATUS_COL].shift(1)

    transition_mask = (
        df[STATUS_COL] != previous_state
    )

    transition_indices = (
        df.index[transition_mask].tolist()
    )

    # The first row is not a transition.
    transition_indices = [
        idx for idx in transition_indices
        if idx > 0
    ]

    transitions = []

    for number, idx in enumerate(
        transition_indices,
        start=1
    ):

        from_state = df.loc[
            idx - 1, STATUS_COL
        ]

        to_state = df.loc[
            idx, STATUS_COL
        ]

        transitions.append({
            "transition_id": number,
            "index": idx,
            "from_state": from_state,
            "to_state": to_state,
            "transition": f"{from_state} -> {to_state}",
            "timestamp": df.loc[
                idx, TIMESTAMP_COL
            ],
        })

    return transitions


# ============================================================
# EXTRACT CONTIGUOUS WINDOWS
# ============================================================

def extract_windows(df, transition):

    idx = transition["index"]

    from_state = transition["from_state"]
    to_state = transition["to_state"]

    # --------------------------------------------------------
    # BEFORE: only observations in the previous state
    # --------------------------------------------------------

    before_start = idx - 1

    while (
        before_start > 0
        and df.loc[
            before_start - 1, STATUS_COL
        ] == from_state
    ):
        before_start -= 1

    before_start = max(
        before_start,
        idx - WINDOW_SIZE
    )

    before_data = df.iloc[
        before_start:idx
    ]

    # --------------------------------------------------------
    # AFTER: only observations in the next state
    # --------------------------------------------------------

    after_end = idx + 1

    while (
        after_end < len(df)
        and df.loc[
            after_end, STATUS_COL
        ] == to_state
    ):
        after_end += 1

    after_end = min(
        after_end,
        idx + WINDOW_SIZE
    )

    after_data = df.iloc[
        idx:after_end
    ]

    return before_data, after_data


# ============================================================
# COMPUTE TRANSITION METRICS
# ============================================================

def calculate_transition_metrics(
    df,
    transitions,
    sensors
):

    results = []

    for transition in transitions:

        before_data, after_data = extract_windows(
            df,
            transition
        )

        for sensor in sensors:

            before_values = pd.to_numeric(
                before_data[sensor],
                errors="coerce"
            )

            after_values = pd.to_numeric(
                after_data[sensor],
                errors="coerce"
            )

            before_median = before_values.median()
            after_median = after_values.median()

            if (
                pd.isna(before_median)
                or pd.isna(after_median)
            ):
                absolute_change = np.nan
            else:
                absolute_change = abs(
                    after_median - before_median
                )

            results.append({
                "transition_id": transition[
                    "transition_id"
                ],
                "transition": transition[
                    "transition"
                ],
                "timestamp": transition[
                    "timestamp"
                ],
                "sensor": sensor,
                "before_state": transition[
                    "from_state"
                ],
                "after_state": transition[
                    "to_state"
                ],
                "before_rows": len(before_data),
                "after_rows": len(after_data),
                "before_median": before_median,
                "after_median": after_median,
                "absolute_change": absolute_change,
                "before_missing": before_values.isna().sum(),
                "after_missing": after_values.isna().sum(),
            })

    return pd.DataFrame(results)


# ============================================================
# NORMALIZE SENSOR CHANGES
# ============================================================

def normalize_changes(df, results):

    results = results.copy()

    for sensor in results["sensor"].unique():

        sensor_values = pd.to_numeric(
            df[sensor],
            errors="coerce"
        )

        q1 = sensor_values.quantile(0.25)
        q3 = sensor_values.quantile(0.75)

        iqr = q3 - q1

        mask = results["sensor"] == sensor

        if pd.isna(iqr) or iqr == 0:
            results.loc[
                mask,
                "normalized_change"
            ] = np.nan
        else:
            results.loc[
                mask,
                "normalized_change"
            ] = (
                results.loc[
                    mask,
                    "absolute_change"
                ] / iqr
            )

    return results


# ============================================================
# RANK SENSORS BY TRANSITION
# ============================================================

def build_transition_ranking(results):

    valid = results.dropna(
        subset=["normalized_change"]
    )

    if valid.empty:
        return pd.DataFrame()

    ranking = (
        valid.groupby(
            ["transition", "sensor"],
            as_index=False
        )
        .agg(
            analyzed_events=(
                "transition_id",
                "nunique"
            ),
            median_absolute_change=(
                "absolute_change",
                "median"
            ),
            median_normalized_change=(
                "normalized_change",
                "median"
            ),
        )
        .sort_values(
            [
                "transition",
                "median_normalized_change"
            ],
            ascending=[True, False]
        )
    )

    return ranking


# ============================================================
# REPORT
# ============================================================

def print_transition_summary(transitions):

    print("\n" + "=" * 75)
    print("DETECTED STATE TRANSITIONS")
    print("=" * 75)

    if not transitions:
        print("No transitions detected.")
        return

    summary = pd.DataFrame([
        {
            "ID": item["transition_id"],
            "Transition": item["transition"],
            "Timestamp": item["timestamp"],
        }
        for item in transitions
    ])

    print(summary.to_string(index=False))

    counts = (
        summary.groupby("Transition")
        .size()
        .rename("count")
    )

    print("\nTransition counts:")
    print(counts.to_string())


def print_transition_ranking(ranking):

    print("\n" + "=" * 75)
    print("TOP SENSOR CHANGES BY TRANSITION")
    print("=" * 75)

    if ranking.empty:
        print("No valid ranking available.")
        return

    for transition, group in ranking.groupby(
        "transition",
        sort=False
    ):

        print(f"\n--- {transition} ---")

        print(
            group.head(10)[
                [
                    "sensor",
                    "analyzed_events",
                    "median_absolute_change",
                    "median_normalized_change",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )


def print_data_quality(results):

    print("\n" + "=" * 75)
    print("TRANSITION WINDOW QUALITY")
    print("=" * 75)

    summary = (
        results.groupby("transition")
        .agg(
            transitions=("transition_id", "nunique"),
            sensors=("sensor", "nunique"),
            missing_before=("before_missing", "sum"),
            missing_after=("after_missing", "sum"),
        )
    )

    print(summary.to_string())


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("SENSOR TRANSITION ANALYSIS")
    print("=" * 75)

    df, sensors = load_dataset()

    print(f"\nDataset rows: {len(df):,}")
    print(f"Sensor columns: {len(sensors)}")
    print(
        "Dataset time range:",
        df[TIMESTAMP_COL].min(),
        "->",
        df[TIMESTAMP_COL].max()
    )

    transitions = detect_transitions(df)

    print_transition_summary(transitions)

    if not transitions:
        print("\nAnalysis stopped: no transitions.")
        return

    results = calculate_transition_metrics(
        df,
        transitions,
        sensors
    )

    results = normalize_changes(
        df,
        results
    )

    ranking = build_transition_ranking(
        results
    )

    print_transition_ranking(ranking)

    print_data_quality(results)

    print("\n" + "=" * 75)
    print("INTERPRETATION LIMITATIONS")
    print("=" * 75)

    print(
        "- Changes are descriptive, not causal."
    )
    print(
        "- The analysis uses medians over local windows."
    )
    print(
        "- A normalized change is relative to the global sensor IQR."
    )
    print(
        "- BROKEN events are limited to seven observations."
    )
    print(
        "- The results do not prove that a sensor predicts failure."
    )

    print("\nAnalysis completed.")
    print("Original dataset was not modified.")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
