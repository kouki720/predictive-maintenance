
import pandas as pd

from src.common.config_loader import get_path


INPUT_FILE = get_path("paths.datasets.sensor_temporal")

TIMESTAMP = "timestamp"
STATUS = "machine_status"

TARGET_SENSORS = [
    "pump_discharge_pressure_2",
    "motor_casing_vibration",
    "motor_active_power",
]

RELATED_SENSORS = [
    "motor_speed",
    "motor_current",
    "motor_active_power",
    "motor_casing_vibration",
    "pump_discharge_pressure_2",
    "pump_inlet_pressure",
    "pump_discharge_flow",
    "pump_inlet_flow",
    "pump_casing_vibration",
]


def find_missing_runs(df, sensor):
    missing = df[sensor].isna().to_numpy()
    timestamps = df[TIMESTAMP].reset_index(drop=True)

    runs = []
    start = None

    for i in range(len(missing)):
        if missing[i] and start is None:
            start = i

        is_last = i == len(missing) - 1

        if start is not None and (
            not missing[i] or is_last
        ):
            end = i if missing[i] and is_last else i - 1

            runs.append({
                "start": start,
                "end": end,
                "length": end - start + 1,
                "start_time": timestamps.iloc[start],
                "end_time": timestamps.iloc[end],
            })

            start = None

    return runs


def inspect_period(df, sensor, run):
    start = run["start"]
    end = run["end"]

    period = df.iloc[start:end + 1]

    print("\n" + "-" * 65)
    print("Sensor:", sensor)
    print("Start:", run["start_time"])
    print("End:", run["end_time"])
    print("Missing rows:", run["length"])

    print("\nMachine status during this period:")

    print(
        period[STATUS]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nMissing values in related sensors:")

    for other in RELATED_SENSORS:
        if other not in df.columns or other == sensor:
            continue

        count = int(period[other].isna().sum())
        percentage = count / len(period) * 100

        print(
            f"{other}: {count}/{len(period)} "
            f"({percentage:.2f}%)"
        )

    print("\nMeasurements immediately before the period:")

    if start > 0:
        print(
            df.iloc[start - 1][
                [TIMESTAMP, STATUS] + RELATED_SENSORS
            ].to_string()
        )

    print("\nMeasurements immediately after the period:")

    if end + 1 < len(df):
        print(
            df.iloc[end + 1][
                [TIMESTAMP, STATUS] + RELATED_SENSORS
            ].to_string()
        )


def main():
    df = pd.read_csv(INPUT_FILE)

    df[TIMESTAMP] = pd.to_datetime(
        df[TIMESTAMP],
        errors="raise",
    )

    print("========== GLOBAL MACHINE STATUS ==========")
    print(df[STATUS].value_counts(dropna=False).to_string())

    for sensor in TARGET_SENSORS:
        print("\n\n========== SENSOR:", sensor, "==========")

        runs = find_missing_runs(df, sensor)

        long_runs = [
            run for run in runs
            if run["length"] > 60
        ]

        long_runs.sort(
            key=lambda run: run["length"],
            reverse=True,
        )

        print("Total missing sequences:", len(runs))
        print("Sequences longer than 60 rows:", len(long_runs))

        for run in long_runs[:5]:
            inspect_period(df, sensor, run)

    print("\n========== END ==========")


if __name__ == "__main__":
    main()
