
from pathlib import Path

import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = get_path("paths.datasets.sensor_pre_simulation")
OUTPUT_FILE = Path(
    "datasets/reports/augmented_period_weekly_statistics.csv"
)
START_DATE = pd.Timestamp("2026-09-01 00:00:00")
END_DATE = pd.Timestamp("2026-10-31 23:59:00")

TIMESTAMP_COLUMN = "timestamp"
STATUS_COLUMN = "machine_status"

SENSOR_STATISTICS = ["mean", "min", "max", "median", "std"]

EXPECTED_ROWS = 87_840


# ============================================================
# LOAD DATA
# ============================================================

def load_augmented_period():

    print("\n========== AUGMENTED PERIOD ANALYSIS ==========\n")

    print(f"[LOAD] {INPUT_FILE}")

    if not Path(INPUT_FILE).exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        TIMESTAMP_COLUMN,
        STATUS_COLUMN,
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Colonnes obligatoires absentes."
        )

    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce"
    )

    if df[TIMESTAMP_COLUMN].isna().any():
        raise ValueError("Timestamps invalides détectés.")

    # Extraction exclusive de septembre et octobre.
    period_df = df[
        (df[TIMESTAMP_COLUMN] >= START_DATE)
        & (df[TIMESTAMP_COLUMN] <= END_DATE)
    ].copy()

    if period_df.empty:
        raise ValueError(
            "Aucune donnée trouvée pour septembre et octobre."
        )

    print(f"\n[INFO] Total rows in source: {len(df):,}")
    print(f"[INFO] Rows in augmented period: {len(period_df):,}")

    return period_df


# ============================================================
# WEEKLY STATISTICS
# ============================================================

def calculate_weekly_statistics(df):

    sensor_columns = [
        col for col in df.columns
        if col not in [TIMESTAMP_COLUMN, STATUS_COLUMN]
    ]

    if len(sensor_columns) != 20:
        raise ValueError(
            f"20 capteurs attendus, {len(sensor_columns)} trouvés."
        )

    df = df.set_index(TIMESTAMP_COLUMN).sort_index()

    # Agrégation hebdomadaire, du mercredi au mardi,
    # pour conserver la convention du tableau fourni.
    grouped = df.groupby(
        pd.Grouper(freq="7D", origin="start")
    )

    statistics = grouped[sensor_columns].agg(
        SENSOR_STATISTICS
    )

    status_counts = (
        grouped[STATUS_COLUMN]
        .value_counts()
        .unstack(fill_value=0)
    )

    for status in ["NORMAL", "BROKEN", "RECOVERING"]:
        if status not in status_counts.columns:
            status_counts[status] = 0

    status_counts = status_counts[
        ["NORMAL", "BROKEN", "RECOVERING"]
    ]

    status_counts["TOTAL_MEASUREMENTS"] = (
        status_counts[
            ["NORMAL", "BROKEN", "RECOVERING"]
        ].sum(axis=1)
    )

    result = pd.concat(
        [statistics, status_counts],
        axis=1
    )

    result.index.name = "week_start"

    result.insert(
        0,
        "week_end",
        result.index + pd.Timedelta(days=6)
    )

    result["week_end"] = result["week_end"].where(
        result["week_end"] <= END_DATE,
        END_DATE
    )

    return result, sensor_columns


# ============================================================
# DISPLAY
# ============================================================

def main():

    df = load_augmented_period()

    result, sensors = calculate_weekly_statistics(df)

    print("\n========== FINAL RESULTS ==========")

    print(f"Nombre de mesures : {len(df):,}")
    print(f"Nombre de périodes : {len(result)}")
    print(f"Nombre de capteurs : {len(sensors)}")

    # Préparation du résultat pour le CSV
    result = result.reset_index()

    # Aplatir les colonnes MultiIndex des statistiques
    result.columns = [
        "_".join(str(part) for part in col if str(part))
        if isinstance(col, tuple)
        else str(col)
        for col in result.columns
    ]

    # Enregistrement CSV
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.round(3).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== CSV EXPORT ==========")
    print(f"[SUCCESS] File saved: {OUTPUT_FILE.resolve()}")

    # Vérification du total
    print("\n========== VALIDATION ==========")

    print(f"Expected measurements: {EXPECTED_ROWS:,}")
    print(f"Actual measurements:   {len(df):,}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            "Le nombre de mesures générées est incorrect."
        )

    print("Measurement count: OK")
    print("CSV export: OK")
    print("Analysis completed successfully.")

if __name__ == "__main__":
    main()
