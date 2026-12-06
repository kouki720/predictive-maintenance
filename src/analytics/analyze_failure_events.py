
"""
Failure Event Analysis
----------------------
Analyse les événements BROKEN et les séquences RECOVERING
pour préparer l'étude de faisabilité de TimeGAN.

Source : sensor_selected.csv
Aucune modification du dataset original.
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

NORMAL = "NORMAL"
BROKEN = "BROKEN"
RECOVERING = "RECOVERING"

PRE_WINDOW = 60
POST_WINDOW = 60

EXPECTED_STATES = {NORMAL, BROKEN, RECOVERING}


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

    required_columns = {TIMESTAMP_COL, STATUS_COL}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df[TIMESTAMP_COL] = pd.to_datetime(
        df[TIMESTAMP_COL],
        errors="coerce"
    )

    if df[TIMESTAMP_COL].isna().any():
        raise ValueError(
            "Invalid timestamps detected in source dataset."
        )

    df[STATUS_COL] = (
        df[STATUS_COL]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    unexpected = set(df[STATUS_COL].dropna().unique()) - EXPECTED_STATES

    if unexpected:
        raise ValueError(
            f"Unexpected machine states: {unexpected}"
        )

    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    sensor_columns = [
        col for col in df.select_dtypes(include="number").columns
        if col != STATUS_COL
    ]

    if not sensor_columns:
        raise ValueError("No numeric sensor columns found.")

    return df, sensor_columns


# ============================================================
# SEQUENCE EXTRACTION
# ============================================================

def extract_events(df):
    """
    Chaque événement BROKEN est associé à :
    - la fenêtre NORMAL précédente ;
    - la séquence RECOVERING suivante ;
    - la fenêtre NORMAL après restauration.
    """

    events = []

    broken_indices = df.index[
        df[STATUS_COL] == BROKEN
    ].tolist()

    for event_number, broken_idx in enumerate(
        broken_indices, start=1
    ):

        # ----------------------------------------------------
        # PRE-EVENT NORMAL WINDOW
        # ----------------------------------------------------

        pre_start = broken_idx

        while (
            pre_start > 0
            and df.loc[pre_start - 1, STATUS_COL] == NORMAL
        ):
            pre_start -= 1

        pre_start = max(
            pre_start,
            broken_idx - PRE_WINDOW
        )

        pre_data = df.iloc[pre_start:broken_idx]

        # ----------------------------------------------------
        # RECOVERY SEQUENCE
        # ----------------------------------------------------

        recovery_start = broken_idx + 1
        recovery_end = recovery_start

        while (
            recovery_end < len(df)
            and df.loc[recovery_end, STATUS_COL] == RECOVERING
        ):
            recovery_end += 1

        recovery_data = df.iloc[
            recovery_start:recovery_end
        ]

        # ----------------------------------------------------
        # POST-RECOVERY NORMAL WINDOW
        # ----------------------------------------------------

        post_data = df.iloc[
            recovery_end:
            min(recovery_end + POST_WINDOW, len(df))
        ]

        # Keep only the contiguous NORMAL observations.
        post_end = 0

        for state in post_data[STATUS_COL]:
            if state != NORMAL:
                break
            post_end += 1

        post_data = post_data.iloc[:post_end]

        events.append({
            "event_number": event_number,
            "broken_index": broken_idx,
            "broken_timestamp": df.loc[
                broken_idx, TIMESTAMP_COL
            ],
            "pre_data": pre_data,
            "broken_data": df.iloc[[broken_idx]],
            "recovery_data": recovery_data,
            "post_data": post_data,
        })

    return events


# ============================================================
# SENSOR STATISTICS
# ============================================================

def sensor_median(data, sensor):
    if data.empty:
        return np.nan

    values = pd.to_numeric(
        data[sensor],
        errors="coerce"
    )

    return values.median()


def analyze_sensor_events(df, events, sensors):
    """
    Compare les capteurs entre :
    PRE, BROKEN, RECOVERY EARLY/MIDDLE/LATE et POST.
    """

    details = []

    for event in events:

        recovery = event["recovery_data"]

        # Divide recovery into three chronological phases.
        if len(recovery) > 0:
            first_cut = max(1, len(recovery) // 3)
            second_cut = max(
                first_cut + 1,
                (2 * len(recovery)) // 3
            )

            early = recovery.iloc[:first_cut]
            middle = recovery.iloc[first_cut:second_cut]
            late = recovery.iloc[second_cut:]
        else:
            early = middle = late = recovery

        for sensor in sensors:

            pre = sensor_median(event["pre_data"], sensor)
            failure = sensor_median(event["broken_data"], sensor)

            early_value = sensor_median(early, sensor)
            middle_value = sensor_median(middle, sensor)
            late_value = sensor_median(late, sensor)

            recovery_median = sensor_median(
                recovery, sensor
            )

            post = sensor_median(event["post_data"], sensor)

            details.append({
                "event": event["event_number"],
                "broken_timestamp": event["broken_timestamp"],
                "sensor": sensor,
                "pre_median": pre,
                "broken_value": failure,
                "recovery_early": early_value,
                "recovery_middle": middle_value,
                "recovery_late": late_value,
                "recovery_median": recovery_median,
                "post_median": post,
                "recovery_rows": len(recovery),
            })

    return pd.DataFrame(details)


# ============================================================
# SENSOR CHANGE RANKING
# ============================================================

def rank_sensor_changes(df, details):
    """
    Compare les changements PRE -> RECOVERY.

    Le changement est normalisé par l'IQR global du capteur
    pour pouvoir comparer des capteurs d'unités différentes.

    Ce score est descriptif, pas une mesure de causalité.
    """

    rows = []

    for sensor, group in details.groupby("sensor"):

        q1 = df[sensor].quantile(0.25)
        q3 = df[sensor].quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            continue

        changes = (
            group["recovery_median"] - group["pre_median"]
        ).abs()

        normalized_changes = changes / iqr

        valid = normalized_changes.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if valid.empty:
            continue

        rows.append({
            "sensor": sensor,
            "events_analyzed": len(valid),
            "median_absolute_change": changes.median(),
            "median_change_over_global_IQR": valid.median(),
        })

    ranking = pd.DataFrame(rows)

    if not ranking.empty:
        ranking = ranking.sort_values(
            "median_change_over_global_IQR",
            ascending=False
        )

    return ranking


# ============================================================
# REPORT
# ============================================================

def print_event_summary(events):
    print("\n" + "=" * 75)
    print("FAILURE EVENT SUMMARY")
    print("=" * 75)

    rows = []

    for event in events:
        recovery = event["recovery_data"]

        rows.append({
            "Event": event["event_number"],
            "BROKEN timestamp": event["broken_timestamp"],
            "Pre-NORMAL rows": len(event["pre_data"]),
            "Recovery rows": len(recovery),
            "Recovery start": (
                recovery[TIMESTAMP_COL].min()
                if not recovery.empty else None
            ),
            "Recovery end": (
                recovery[TIMESTAMP_COL].max()
                if not recovery.empty else None
            ),
            "Post-NORMAL rows": len(event["post_data"]),
        })

    summary = pd.DataFrame(rows)

    print(summary.to_string(index=False))

    return summary


def print_sensor_analysis(details, ranking):
    print("\n" + "=" * 75)
    print("TOP SENSOR CHANGES: PRE-NORMAL -> RECOVERY")
    print("=" * 75)

    if ranking.empty:
        print("No valid sensor changes available.")
    else:
        print(
            ranking.head(10).to_string(index=False)
        )

    print("\n" + "=" * 75)
    print("EVENT-LEVEL SENSOR DETAILS")
    print("=" * 75)

    display_columns = [
        "event",
        "sensor",
        "pre_median",
        "broken_value",
        "recovery_early",
        "recovery_middle",
        "recovery_late",
        "post_median",
    ]

    print(
        details[display_columns]
        .round(4)
        .to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("FAILURE EVENT ANALYSIS")
    print("=" * 75)

    df, sensors = load_dataset()

    print(f"\nDataset rows: {len(df):,}")
    print(f"Sensor count: {len(sensors)}")
    print(f"BROKEN observations: {(df[STATUS_COL] == BROKEN).sum()}")

    events = extract_events(df)

    if not events:
        print("\nNo BROKEN events found.")
        return

    print(f"Failure events extracted: {len(events)}")

    summary = print_event_summary(events)

    details = analyze_sensor_events(
        df,
        events,
        sensors
    )

    ranking = rank_sensor_changes(
        df,
        details
    )

    print_sensor_analysis(
        details,
        ranking
    )

    print("\n" + "=" * 75)
    print("ANALYSIS LIMITATIONS")
    print("=" * 75)

    print(
        "- BROKEN observations are very limited."
    )
    print(
        "- A single BROKEN row cannot describe failure dynamics."
    )
    print(
        "- Sensor changes do not prove causal relationships."
    )
    print(
        "- Results must be validated before synthetic generation."
    )

    print("\nAnalysis completed.")
    print("Original dataset was not modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
