
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "extracted"
    / "sensor_pre_simulation.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
)

OUTPUT_FILE = OUTPUT_DIR / "sensor_pre_simulation_binary.csv"

STATUS_MAPPING = {
    "NORMAL": 0,
    "RECOVERING": 1,
    "BROKEN": 1,
}


# ============================================================
# PREPARATION
# ============================================================

def prepare_sensor_data():

    print("\n========== SENSOR DATA PREPARATION ==========\n")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found: {INPUT_FILE}"
        )

    # Load source dataset
    df = pd.read_csv(INPUT_FILE)

    print(f"Source shape: {df.shape}")

    if "machine_status" not in df.columns:
        raise ValueError(
            "Required column 'machine_status' is missing."
        )

    # Normalize status values
    df["machine_status"] = (
        df["machine_status"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    # Check missing statuses
    if df["machine_status"].isna().any():
        raise ValueError(
            "Missing machine_status values detected."
        )

    # Check unknown statuses
    unknown_statuses = (
        set(df["machine_status"].unique())
        - set(STATUS_MAPPING.keys())
    )

    if unknown_statuses:
        raise ValueError(
            f"Unknown machine statuses: {unknown_statuses}"
        )

    # Create binary target
    df["target"] = (
        df["machine_status"]
        .map(STATUS_MAPPING)
        .astype("int8")
    )

    # Remove original categorical target
    df.drop(
        columns=["machine_status"],
        inplace=True
    )

    # Create output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save prepared dataset
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    print("\n========== VALIDATION ==========\n")

    print(f"Output file: {OUTPUT_FILE}")
    print(f"Output shape: {df.shape}")

    print("\nBinary target distribution:")
    print(
        df["target"]
        .value_counts()
        .sort_index()
    )

    print("\nClass mapping:")
    print("0 = NORMAL")
    print("1 = ABNORMAL (RECOVERING + BROKEN)")

    print("\nMissing values in target:")
    print(df["target"].isna().sum())

    print("\nMachine status column removed:")
    print("machine_status" not in df.columns)

    print("\nTarget values:")
    print(sorted(df["target"].unique()))

    print("\n========== PREPARATION COMPLETED ==========\n")


if __name__ == "__main__":
    prepare_sensor_data()
