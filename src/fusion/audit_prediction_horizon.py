
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

with open(ROOT / "config" / "params.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

SENSOR_PATH = ROOT / config["paths"]["datasets"]["sensor_temporal"]

HORIZON_MINUTES = 60

START_DATE = pd.Timestamp("2026-04-01")
END_DATE = pd.Timestamp("2026-11-01")


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== PREDICTION HORIZON AUDIT ==========\n")

df = pd.read_csv(SENSOR_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"])

df = df[
    (df["timestamp"] >= START_DATE)
    & (df["timestamp"] < END_DATE)
].copy()

df = df.sort_values("timestamp").reset_index(drop=True)

if df.empty:
    raise ValueError("No data available.")

if df["timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

expected_difference = pd.Timedelta(minutes=1)

if not (df["timestamp"].diff().dropna() == expected_difference).all():
    raise ValueError("Temporal gaps detected. Cannot construct reliable 60-minute targets.")

if df["machine_status"].isna().any():
    raise ValueError("Missing machine_status labels detected.")

print(f"Observations: {len(df):,}")
print(f"Start: {df['timestamp'].min()}")
print(f"End:   {df['timestamp'].max()}")


# ============================================================
# TARGET 1: EXACT STATE AFTER 60 MINUTES
# ============================================================

print("\n1. EXACT STATE AFTER 60 MINUTES")
print("-" * 60)

df["target_state_60min"] = (
    df["machine_status"].shift(-HORIZON_MINUTES)
)

exact_target = df["target_state_60min"].dropna()

exact_counts = exact_target.value_counts()

for status in ["NORMAL", "RECOVERING", "BROKEN"]:
    count = int(exact_counts.get(status, 0))
    percentage = count / len(exact_target) * 100

    print(
        f"{status:15s} "
        f"{count:10,} "
        f"({percentage:.4f}%)"
    )

print(f"Valid targets: {len(exact_target):,}")


# ============================================================
# TARGET 2: ANY BROKEN STATE IN NEXT 60 MINUTES
# ============================================================

print("\n2. ANY BROKEN STATE IN THE NEXT 60 MINUTES")
print("-" * 60)

broken_indicator = (
    df["machine_status"] == "BROKEN"
).astype("int8")

# Exclude the current minute.
future_broken_indicator = broken_indicator.shift(-1)

# Reverse rolling window:
# For timestamp t, inspect t+1 through t+60.
future_broken = (
    future_broken_indicator
    .iloc[::-1]
    .rolling(
        window=HORIZON_MINUTES,
        min_periods=HORIZON_MINUTES
    )
    .max()
    .iloc[::-1]
)

df["target_broken_next_60min"] = future_broken

binary_target = df["target_broken_next_60min"].dropna()

positive = int(binary_target.sum())
negative = int((binary_target == 0).sum())

print(f"Valid windows: {len(binary_target):,}")
print(f"No BROKEN in next 60 min: {negative:,}")
print(f"At least one BROKEN:      {positive:,}")

if len(binary_target) > 0:
    print(
        f"Positive percentage: "
        f"{positive / len(binary_target) * 100:.4f}%"
    )


# ============================================================
# IDENTIFY INDEPENDENT BROKEN EVENTS
# ============================================================

print("\n3. INDEPENDENT BROKEN EVENTS")
print("-" * 60)

df["is_broken"] = df["machine_status"] == "BROKEN"

# Each consecutive BROKEN sequence is one event.
event_groups = (
    df["is_broken"] != df["is_broken"].shift()
).cumsum()

events = []

for _, group in df[df["is_broken"]].groupby(event_groups):
    start = group["timestamp"].min()
    end = group["timestamp"].max()

    duration = (
        (end - start) / pd.Timedelta(minutes=1)
    ) + 1

    events.append({
        "start": start,
        "end": end,
        "duration_minutes": int(duration)
    })

print(f"Number of independent BROKEN events: {len(events)}")

for index, event in enumerate(events, start=1):
    print(
        f"Event {index:02d}: "
        f"{event['start']} -> {event['end']} "
        f"({event['duration_minutes']} minute(s))"
    )


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "horizon_minutes": HORIZON_MINUTES,
    "observations": int(len(df)),
    "valid_exact_state_targets": int(len(exact_target)),
    "exact_state_distribution": {
        str(status): int(count)
        for status, count in exact_counts.items()
    },
    "valid_binary_targets": int(len(binary_target)),
    "broken_next_60min": positive,
    "no_broken_next_60min": negative,
    "independent_broken_events": len(events),
    "broken_events": [
        {
            "start": str(event["start"]),
            "end": str(event["end"]),
            "duration_minutes": event["duration_minutes"]
        }
        for event in events
    ]
}

print("\n4. FINAL SUMMARY")
print("-" * 60)
print(json.dumps(summary, indent=4, ensure_ascii=False))

print("\n========== AUDIT COMPLETED ==========\n")
