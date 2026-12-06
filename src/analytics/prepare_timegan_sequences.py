
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

TIMESTAMP_COL = "timestamp"
STATUS_COL = "machine_status"

STATE_MAPPING = {
    "NORMAL": "WORKING",
    "BROKEN": "FAILURE",
    "RECOVERING": "RESTORING",
}

STATES = ["WORKING", "FAILURE", "RESTORING"]

SEQUENCE_LENGTH = 60
STRIDE = 30

EXPECTED_FAILURE_EVENTS = 7


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():
    source_path = Path(
        get_path("paths.datasets.sensor_selected")
    )

    if not source_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {source_path}"
        )

    df = pd.read_csv(source_path)

    required_columns = {
        TIMESTAMP_COL,
        STATUS_COL,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    df[TIMESTAMP_COL] = pd.to_datetime(
        df[TIMESTAMP_COL],
        errors="coerce"
    )

    if df[TIMESTAMP_COL].isna().any():
        raise ValueError(
            "Invalid timestamps detected."
        )

    df = df.sort_values(
        TIMESTAMP_COL
    ).reset_index(drop=True)

    if df[TIMESTAMP_COL].duplicated().any():
        raise ValueError(
            "Duplicate timestamps detected."
        )

    differences = df[TIMESTAMP_COL].diff().dropna()

    if not differences.eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError(
            "Dataset is not continuous at one-minute frequency."
        )

    df["state"] = df[STATUS_COL].map(STATE_MAPPING)

    if df["state"].isna().any():
        unexpected = (
            df.loc[df["state"].isna(), STATUS_COL]
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Unexpected machine states: {unexpected}"
        )

    sensor_columns = [
        col
        for col in df.columns
        if col not in {
            TIMESTAMP_COL,
            STATUS_COL,
            "state",
        }
    ]

    if not sensor_columns:
        raise ValueError("No sensor columns detected.")

    for col in sensor_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    return df, sensor_columns


# ============================================================
# FAILURE EVENT DETECTION
# ============================================================

def detect_failure_events(df):
    states = df["state"].to_numpy()

    failure_positions = np.where(
        states == "FAILURE"
    )[0]

    events = []

    for failure_idx in failure_positions:

        if failure_idx + 1 >= len(states):
            raise ValueError(
                "Failure event found at the end of the dataset."
            )

        if states[failure_idx + 1] != "RESTORING":
            raise ValueError(
                f"Failure at row {failure_idx} "
                "is not immediately followed by RESTORING."
            )

        recovery_start = failure_idx + 1

        recovery_end = recovery_start

        while (
            recovery_end < len(states)
            and states[recovery_end] == "RESTORING"
        ):
            recovery_end += 1

        if recovery_end >= len(states):
            raise ValueError(
                "Recovery sequence does not return to WORKING."
            )

        if states[recovery_end] != "WORKING":
            raise ValueError(
                "Unexpected state after RESTORING."
            )

        events.append({
            "event_id": len(events) + 1,
            "failure_idx": int(failure_idx),
            "recovery_start": int(recovery_start),
            "recovery_end_exclusive": int(recovery_end),
            "recovery_duration": int(
                recovery_end - recovery_start
            ),
        })

    if len(events) != EXPECTED_FAILURE_EVENTS:
        raise ValueError(
            f"Expected {EXPECTED_FAILURE_EVENTS} failure events, "
            f"found {len(events)}."
        )

    return events


# ============================================================
# BUILD EVENT CYCLES
# ============================================================

def build_cycles(df, events):
    """
    Build one temporal interval per failure event.

    Each interval contains:
        WORKING -> FAILURE -> RESTORING -> WORKING

    Boundaries between neighboring events are placed halfway
    between the previous recovery and the next failure.
    """

    cycles = []
    total_rows = len(df)

    for i, event in enumerate(events):

        if i == 0:
            cycle_start = 0
        else:
            previous_event = events[i - 1]

            previous_recovery_end = (
                previous_event["recovery_end_exclusive"]
            )

            cycle_start = (
                previous_recovery_end
                + event["failure_idx"]
            ) // 2

        if i == len(events) - 1:
            cycle_end = total_rows
        else:
            next_event = events[i + 1]

            current_recovery_end = (
                event["recovery_end_exclusive"]
            )

            cycle_end = (
                current_recovery_end
                + next_event["failure_idx"]
            ) // 2

        if cycle_start >= cycle_end:
            raise ValueError(
                f"Invalid boundaries for cycle {event['event_id']}."
            )

        cycle_states = df["state"].iloc[
            cycle_start:cycle_end
        ].to_numpy()

        if "FAILURE" not in cycle_states:
            raise ValueError(
                f"Cycle {event['event_id']} has no FAILURE."
            )

        if "RESTORING" not in cycle_states:
            raise ValueError(
                f"Cycle {event['event_id']} has no RESTORING."
            )

        cycles.append({
            "cycle_id": event["event_id"],
            "start": int(cycle_start),
            "end": int(cycle_end),
            "failure_idx": event["failure_idx"],
            "recovery_start": event["recovery_start"],
            "recovery_end_exclusive": (
                event["recovery_end_exclusive"]
            ),
        })

    return cycles


# ============================================================
# FEATURE PREPROCESSING
# ============================================================

def fit_preprocessing(df, sensor_columns, training_cycles):
    """
    Fit median and IQR using training cycles only.
    """

    training_indices = np.concatenate([
        np.arange(
            cycle["start"],
            cycle["end"]
        )
        for cycle in training_cycles
    ])

    training_values = df.iloc[
        training_indices
    ][sensor_columns].to_numpy(dtype=np.float32)

    medians = np.nanmedian(
        training_values,
        axis=0
    )

    medians = np.where(
        np.isfinite(medians),
        medians,
        0.0
    )

    q25 = np.nanpercentile(
        training_values,
        25,
        axis=0
    )

    q75 = np.nanpercentile(
        training_values,
        75,
        axis=0
    )

    scales = q75 - q25

    scales = np.where(
        np.isfinite(scales) & (scales > 1e-8),
        scales,
        1.0
    )

    return {
        "medians": medians,
        "scales": scales,
    }


def transform_features(df, sensor_columns, preprocessing):
    """
    Feature composition:
        20 normalized sensor values
        20 missingness indicators
         3 state indicators
    """

    raw_values = df[
        sensor_columns
    ].to_numpy(dtype=np.float32)

    missing_mask = np.isnan(
        raw_values
    ).astype(np.float32)

    medians = preprocessing["medians"]
    scales = preprocessing["scales"]

    imputed_values = np.where(
        np.isnan(raw_values),
        medians,
        raw_values
    )

    normalized_values = (
        imputed_values - medians
    ) / scales

    state_values = df["state"].to_numpy()

    state_features = np.column_stack([
        (state_values == state).astype(np.float32)
        for state in STATES
    ])

    features = np.concatenate(
        [
            normalized_values.astype(np.float32),
            missing_mask,
            state_features,
        ],
        axis=1
    )

    return features


# ============================================================
# WINDOW GENERATION
# ============================================================

def get_window_starts(cycle):
    """
    Generate standard sliding windows and windows centered
    around state transitions.
    """

    start = cycle["start"]
    end = cycle["end"]

    max_start = end - SEQUENCE_LENGTH

    if max_start < start:
        raise ValueError(
            f"Cycle {cycle['cycle_id']} is shorter "
            "than the sequence length."
        )

    starts = set(
        range(
            start,
            max_start + 1,
            STRIDE
        )
    )

    # Ensure the last part of the cycle is represented.
    starts.add(max_start)

    # Add windows centered around transitions.
    for transition_idx in range(
        start + 1,
        end
    ):

        # Only process actual state changes.
        # The state array is checked in build_sequences.
        pass

    return sorted(starts)


def build_sequences(
    df,
    features,
    cycles,
    fold_id,
    split_name
):
    """
    Build windows independently for each cycle.

    Windows never cross cycle boundaries.
    """

    sequences = []
    index_rows = []

    states = df["state"].to_numpy()

    for cycle in cycles:

        cycle_start = cycle["start"]
        cycle_end = cycle["end"]

        max_start = cycle_end - SEQUENCE_LENGTH

        if max_start < cycle_start:
            raise ValueError(
                f"Cycle {cycle['cycle_id']} is too short."
            )

        starts = set(
            range(
                cycle_start,
                max_start + 1,
                STRIDE
            )
        )

        starts.add(max_start)

        # Include transition-centered windows.
        transitions = np.where(
            states[cycle_start + 1:cycle_end]
            != states[cycle_start:cycle_end - 1]
        )[0] + cycle_start + 1

        for transition_idx in transitions:

            window_start = (
                transition_idx - SEQUENCE_LENGTH // 2
            )

            window_start = max(
                cycle_start,
                min(window_start, max_start)
            )

            starts.add(int(window_start))

        for window_start in sorted(starts):

            window_end = (
                window_start + SEQUENCE_LENGTH
            )

            window = features[
                window_start:window_end
            ]

            if window.shape[0] != SEQUENCE_LENGTH:
                raise ValueError(
                    "Invalid sequence length detected."
                )

            window_states = states[
                window_start:window_end
            ]

            counts = {
                state: int(
                    np.sum(window_states == state)
                )
                for state in STATES
            }

            sequences.append(window)

            index_rows.append({
                "fold_id": fold_id,
                "split": split_name,
                "cycle_id": cycle["cycle_id"],
                "window_start_row": window_start,
                "window_end_row_exclusive": window_end,
                "timestamp_start": str(
                    df[TIMESTAMP_COL].iloc[window_start]
                ),
                "timestamp_end": str(
                    df[TIMESTAMP_COL].iloc[window_end - 1]
                ),
                "working_rows": counts["WORKING"],
                "failure_rows": counts["FAILURE"],
                "restoring_rows": counts["RESTORING"],
                "contains_working": (
                    counts["WORKING"] > 0
                ),
                "contains_failure": (
                    counts["FAILURE"] > 0
                ),
                "contains_restoring": (
                    counts["RESTORING"] > 0
                ),
            })

    if not sequences:
        raise ValueError(
            f"No sequences generated for {split_name}."
        )

    return (
        np.stack(sequences).astype(np.float32),
        pd.DataFrame(index_rows)
    )


# ============================================================
# SAVE FOLD
# ============================================================

def save_fold(
    output_dir,
    fold_id,
    train_sequences,
    validation_sequences,
    train_index,
    validation_index,
    preprocessing,
    sensor_columns
):
    fold_dir = output_dir / f"fold_{fold_id:02d}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        fold_dir / "train_sequences.npy",
        train_sequences
    )

    np.save(
        fold_dir / "validation_sequences.npy",
        validation_sequences
    )

    train_index.to_csv(
        fold_dir / "train_index.csv",
        index=False
    )

    validation_index.to_csv(
        fold_dir / "validation_index.csv",
        index=False
    )

    preprocessing_data = {
        "sensor_columns": sensor_columns,
        "medians": {
            name: float(value)
            for name, value in zip(
                sensor_columns,
                preprocessing["medians"]
            )
        },
        "scales": {
            name: float(value)
            for name, value in zip(
                sensor_columns,
                preprocessing["scales"]
            )
        },
        "sequence_length": SEQUENCE_LENGTH,
        "stride": STRIDE,
        "states": STATES,
        "state_mapping": STATE_MAPPING,
    }

    with open(
        fold_dir / "preprocessing.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            preprocessing_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    metadata = {
        "fold_id": fold_id,
        "training_cycle_ids": sorted(
            train_index["cycle_id"].unique().tolist()
        ),
        "validation_cycle_ids": sorted(
            validation_index["cycle_id"].unique().tolist()
        ),
        "train_shape": list(train_sequences.shape),
        "validation_shape": list(
            validation_sequences.shape
        ),
        "feature_count": int(
            train_sequences.shape[2]
        ),
        "feature_composition": {
            "sensor_values": len(sensor_columns),
            "missingness_indicators": len(sensor_columns),
            "state_indicators": len(STATES),
        },
        "training_windows_by_state": {
            state: int(
                train_index[
                    f"contains_{state.lower()}"
                ].sum()
            )
            for state in STATES
        },
        "validation_windows_by_state": {
            state: int(
                validation_index[
                    f"contains_{state.lower()}"
                ].sum()
            )
            for state in STATES
        },
    }

    with open(
        fold_dir / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    return metadata


# ============================================================
# CROSS-VALIDATION PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("TIMEGAN SEQUENCE PREPARATION")
    print("7-FOLD EVENT-BASED CROSS-VALIDATION")
    print("=" * 60)

    df, sensor_columns = load_dataset()

    print(f"\nRows: {len(df):,}")
    print(f"Sensors: {len(sensor_columns)}")

    print(
        f"Date range: {df[TIMESTAMP_COL].min()} "
        f"-> {df[TIMESTAMP_COL].max()}"
    )

    events = detect_failure_events(df)

    cycles = build_cycles(
        df,
        events
    )

    print(f"\nFailure events: {len(events)}")
    print(f"Complete event cycles: {len(cycles)}")

    for cycle in cycles:

        cycle_states = df["state"].iloc[
            cycle["start"]:cycle["end"]
        ]

        print(
            f"Cycle {cycle['cycle_id']}: "
            f"{len(cycle_states):,} rows | "
            f"WORKING={int((cycle_states == 'WORKING').sum()):,} | "
            f"FAILURE={int((cycle_states == 'FAILURE').sum()):,} | "
            f"RESTORING={int((cycle_states == 'RESTORING').sum()):,}"
        )

    output_dir = Path(
        get_path("paths.datasets.timegan_sequences")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fold_summaries = []

    # Each event is used once as validation.
    for validation_cycle in cycles:

        fold_id = validation_cycle["cycle_id"]

        training_cycles = [
            cycle
            for cycle in cycles
            if cycle["cycle_id"] != fold_id
        ]

        validation_cycles = [
            validation_cycle
        ]

        print("\n" + "-" * 60)
        print(f"FOLD {fold_id}/7")
        print("-" * 60)

        print(
            "Training cycles:",
            [c["cycle_id"] for c in training_cycles]
        )

        print(
            "Validation cycle:",
            [c["cycle_id"] for c in validation_cycles]
        )

        # Fit preprocessing exclusively on training cycles.
        preprocessing = fit_preprocessing(
            df,
            sensor_columns,
            training_cycles
        )

        features = transform_features(
            df,
            sensor_columns,
            preprocessing
        )

        train_sequences, train_index = build_sequences(
            df,
            features,
            training_cycles,
            fold_id,
            "train"
        )

        validation_sequences, validation_index = build_sequences(
            df,
            features,
            validation_cycles,
            fold_id,
            "validation"
        )

        metadata = save_fold(
            output_dir,
            fold_id,
            train_sequences,
            validation_sequences,
            train_index,
            validation_index,
            preprocessing,
            sensor_columns
        )

        print(
            f"Training sequences: "
            f"{train_sequences.shape}"
        )

        print(
            f"Validation sequences: "
            f"{validation_sequences.shape}"
        )

        print(
            "Validation state windows:",
            metadata["validation_windows_by_state"]
        )

        fold_summaries.append({
            "fold_id": fold_id,
            "training_cycles": ",".join(
                str(c["cycle_id"])
                for c in training_cycles
            ),
            "validation_cycle": fold_id,
            "train_windows": len(train_sequences),
            "validation_windows": len(
                validation_sequences
            ),
            "train_failure_windows": int(
                train_index["contains_failure"].sum()
            ),
            "validation_failure_windows": int(
                validation_index["contains_failure"].sum()
            ),
            "train_restoring_windows": int(
                train_index["contains_restoring"].sum()
            ),
            "validation_restoring_windows": int(
                validation_index["contains_restoring"].sum()
            ),
        })

        # Release fold-specific arrays before next fold.
        del features
        del train_sequences
        del validation_sequences

    summary_df = pd.DataFrame(
        fold_summaries
    )

    summary_df.to_csv(
        output_dir / "cross_validation_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION PREPARATION COMPLETED")
    print("=" * 60)

    print(
        summary_df.to_string(index=False)
    )

    print(f"\nOutput directory: {output_dir}")

    print(
        "\nOriginal dataset was not modified."
    )


if __name__ == "__main__":
    main()
