
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


INPUT_FILE = get_path("paths.datasets.sensor_temporal")

TIMESTAMP_COLUMN = "timestamp"
STATUS_COLUMN = "machine_status"


def get_missing_runs(df, sensor):
    """Retourne les séquences de valeurs manquantes consécutives."""
    missing_indices = np.flatnonzero(df[sensor].isna().to_numpy())

    if len(missing_indices) == 0:
        return []

    timestamps = df[TIMESTAMP_COLUMN].reset_index(drop=True)
    runs = []
    current_run = [missing_indices[0]]

    for index in missing_indices[1:]:
        previous_index = current_run[-1]

        consecutive_rows = index == previous_index + 1
        consecutive_time = (
            timestamps.iloc[index] - timestamps.iloc[previous_index]
            == pd.Timedelta(minutes=1)
        )

        if consecutive_rows and consecutive_time:
            current_run.append(index)
        else:
            runs.append(current_run)
            current_run = [index]

    runs.append(current_run)

    return [
        {
            "start": timestamps.iloc[run[0]],
            "end": timestamps.iloc[run[-1]],
            "length": len(run),
        }
        for run in runs
    ]


def analyze_sensor(df, sensor):
    values = pd.to_numeric(df[sensor], errors="coerce")
    valid = values.dropna()

    runs = get_missing_runs(df, sensor)
    run_lengths = [run["length"] for run in runs]

    if len(valid) > 0:
        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
        iqr = q3 - q1

        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        candidates = int(
            ((valid < lower_fence) | (valid > upper_fence)).sum()
        )

        quantiles = valid.quantile(
            [0.01, 0.05, 0.50, 0.95, 0.99]
        )
    else:
        lower_fence = upper_fence = None
        candidates = 0
        quantiles = pd.Series(dtype=float)

    longest_runs = sorted(
        runs,
        key=lambda run: run["length"],
        reverse=True,
    )[:5]

    return {
        "missing_count": int(values.isna().sum()),
        "missing_runs": len(runs),
        "longest_missing_run": max(run_lengths, default=0),
        "runs_1": sum(length == 1 for length in run_lengths),
        "runs_2_to_5": sum(2 <= length <= 5 for length in run_lengths),
        "runs_6_to_15": sum(6 <= length <= 15 for length in run_lengths),
        "runs_16_to_60": sum(16 <= length <= 60 for length in run_lengths),
        "runs_over_60": sum(length > 60 for length in run_lengths),
        "lower_fence_iqr": lower_fence,
        "upper_fence_iqr": upper_fence,
        "iqr_candidates": candidates,
        "quantiles": quantiles,
        "longest_runs": longest_runs,
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    if TIMESTAMP_COLUMN not in df.columns:
        raise ValueError("Colonne timestamp absente.")

    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="raise",
    )

    sensor_columns = [
        column
        for column in df.columns
        if column not in (TIMESTAMP_COLUMN, STATUS_COLUMN)
    ]

    print("\n========== MISSING SEQUENCE ANALYSIS ==========")

    results = {}

    for sensor in sensor_columns:
        result = analyze_sensor(df, sensor)
        results[sensor] = result

        print(f"\n--- {sensor} ---")
        print("Missing values:", result["missing_count"])
        print("Missing sequences:", result["missing_runs"])
        print("Longest sequence:", result["longest_missing_run"], "minutes")
        print(
            "Sequence lengths:",
            f"1={result['runs_1']},",
            f"2-5={result['runs_2_to_5']},",
            f"6-15={result['runs_6_to_15']},",
            f"16-60={result['runs_16_to_60']},",
            f">60={result['runs_over_60']}",
        )

        print("IQR candidate values:", result["iqr_candidates"])
        print("IQR lower fence:", result["lower_fence_iqr"])
        print("IQR upper fence:", result["upper_fence_iqr"])

        if not result["quantiles"].empty:
            print("Quantiles:")
            print(result["quantiles"].to_string())

        print("Longest missing periods:")

        for run in result["longest_runs"]:
            print(
                f"  {run['start']} -> {run['end']} "
                f"({run['length']} minutes)"
            )

    print("\n========== END ==========")


if __name__ == "__main__":
    main()
