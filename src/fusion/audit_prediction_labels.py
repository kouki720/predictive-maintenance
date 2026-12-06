
import json
from pathlib import Path

import pandas as pd
import yaml


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "params.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

SENSOR_PATH = ROOT / config["paths"]["datasets"]["sensor_temporal"]

START_DATE = "2026-04-01"
END_DATE = "2026-11-01"  # Exclusive


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== PREDICTION LABEL AUDIT ==========\n")

if not SENSOR_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {SENSOR_PATH}")

df = pd.read_csv(SENSOR_PATH)

required_columns = {"timestamp", "machine_status"}
missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

invalid_timestamps = int(df["timestamp"].isna().sum())

df = df.dropna(subset=["timestamp"])

df = df[
    (df["timestamp"] >= START_DATE)
    & (df["timestamp"] < END_DATE)
].copy()

df = df.sort_values("timestamp").reset_index(drop=True)

if df.empty:
    raise ValueError("No data available in the selected period.")


# ============================================================
# DATASET OVERVIEW
# ============================================================

print("1. DATASET OVERVIEW")
print("-" * 55)

print(f"Source: {SENSOR_PATH}")
print(f"Rows: {len(df):,}")
print(f"Start: {df['timestamp'].min()}")
print(f"End:   {df['timestamp'].max()}")
print(f"Invalid timestamps in source: {invalid_timestamps:,}")


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\n2. MACHINE STATUS DISTRIBUTION")
print("-" * 55)

status_counts = df["machine_status"].value_counts(dropna=False)

for status, count in status_counts.items():
    percentage = count / len(df) * 100

    print(
        f"{str(status):15s} "
        f"{count:10,} rows "
        f"({percentage:6.2f}%)"
    )


# ============================================================
# MISSING LABELS
# ============================================================

print("\n3. MISSING LABELS")
print("-" * 55)

missing_labels = int(df["machine_status"].isna().sum())

print(f"Missing machine_status: {missing_labels:,}")


# ============================================================
# DUPLICATE TIMESTAMPS
# ============================================================

print("\n4. DUPLICATE TIMESTAMPS")
print("-" * 55)

duplicates = int(df["timestamp"].duplicated().sum())

print(f"Duplicate timestamps: {duplicates:,}")


# ============================================================
# TEMPORAL GAPS
# ============================================================

print("\n5. TEMPORAL GAPS")
print("-" * 55)

time_differences = df["timestamp"].diff()

gaps = time_differences[
    time_differences > pd.Timedelta(minutes=1)
]

print(f"Number of gaps: {len(gaps):,}")

if not gaps.empty:
    gap_details = pd.DataFrame({
        "previous_timestamp": df.loc[gaps.index - 1, "timestamp"].values,
        "next_timestamp": df.loc[gaps.index, "timestamp"].values,
        "gap_duration": gaps.values
    })

    print("\nLargest 10 gaps:")
    print(
        gap_details.nlargest(10, "gap_duration")
        .to_string(index=False)
    )


# ============================================================
# STATE TRANSITIONS
# ============================================================

print("\n6. STATE TRANSITIONS")
print("-" * 55)

valid = df.dropna(subset=["machine_status"]).copy()

# Only count transitions between consecutive minutes.
continuous = (
    valid["timestamp"].diff()
    == pd.Timedelta(minutes=1)
)

previous_status = valid["machine_status"].shift(1)

transitions = valid.loc[continuous].copy()
transitions["previous_status"] = previous_status.loc[continuous]

transition_counts = pd.crosstab(
    transitions["previous_status"],
    transitions["machine_status"]
)

print(transition_counts.to_string())


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "period": {
        "start": START_DATE,
        "end_exclusive": END_DATE
    },
    "rows": int(len(df)),
    "invalid_timestamps_in_source": invalid_timestamps,
    "missing_labels": missing_labels,
    "duplicate_timestamps": duplicates,
    "number_of_gaps": int(len(gaps)),
    "status_distribution": {
        str(status): int(count)
        for status, count in status_counts.items()
    }
}

print("\n7. AUDIT SUMMARY")
print("-" * 55)
print(json.dumps(summary, indent=4, ensure_ascii=False))

print("\n========== AUDIT COMPLETED ==========\n")
