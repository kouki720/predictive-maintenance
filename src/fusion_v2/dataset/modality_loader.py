
from pathlib import Path
import json

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SENSOR_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "sensor_pre_simulation_binary.csv"
)

REPORTS_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "reports"
    / "extracted"
    / "reports_extracted.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET_COLUMN = "target"

EXCLUDED_SENSOR_COLUMNS = {
    "machine_status",
    "target",
}

TIMESTAMP_CANDIDATES = [
    "timestamp",
    "datetime",
    "date_heure",
    "date",
]


# ============================================================
# SENSOR MODALITY
# ============================================================

def detect_timestamp_column(dataframe):
    """Find the timestamp column in the sensor dataset."""

    for column in TIMESTAMP_CANDIDATES:
        if column in dataframe.columns:
            return column

    raise ValueError(
        "Timestamp column not found. "
        f"Available columns: {list(dataframe.columns)}"
    )


def load_sensor_modality():
    """
    Load the already-prepared binary sensor dataset.

    No imputation, scaling, or normalization is performed.
    Missing sensor values are preserved.
    """

    print("\n========== SENSOR MODALITY ==========\n")

    if not SENSOR_FILE.exists():
        raise FileNotFoundError(
            f"Sensor file not found: {SENSOR_FILE}"
        )

    dataframe = pd.read_csv(SENSOR_FILE)

    print("Source:", SENSOR_FILE)
    print("Source shape:", dataframe.shape)

    timestamp_column = detect_timestamp_column(dataframe)

    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    dataframe[timestamp_column] = pd.to_datetime(
        dataframe[timestamp_column],
        errors="coerce"
    )

    if dataframe[timestamp_column].isna().any():
        raise ValueError(
            "Some sensor timestamps are invalid."
        )

    dataframe[TARGET_COLUMN] = pd.to_numeric(
        dataframe[TARGET_COLUMN],
        errors="coerce"
    )

    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError(
            "The prepared target contains missing values."
        )

    target_values = set(
        dataframe[TARGET_COLUMN].unique().tolist()
    )

    if not target_values.issubset({0, 1}):
        raise ValueError(
            f"Target must be binary (0/1). Found: {target_values}"
        )

    dataframe[TARGET_COLUMN] = (
        dataframe[TARGET_COLUMN].astype("int8")
    )

    sensor_features = [
        column
        for column in dataframe.columns
        if column not in EXCLUDED_SENSOR_COLUMNS
        and column != timestamp_column
    ]

    if len(sensor_features) != 20:
        raise ValueError(
            "Expected 20 sensor features, "
            f"but found {len(sensor_features)}: {sensor_features}"
        )

    # Convert sensor columns to numeric values.
    # Invalid or missing measurements remain NaN.
    for column in sensor_features:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        )

    dataframe = dataframe.sort_values(
        timestamp_column
    ).reset_index(drop=True)

    print("Timestamp column:", timestamp_column)
    print("Sensor features:", len(sensor_features))
    print("Target distribution:")
    print(dataframe[TARGET_COLUMN].value_counts().sort_index())

    return dataframe, timestamp_column, sensor_features


def build_hourly_sensor_data(
    dataframe,
    timestamp_column,
    sensor_features
):
    """
    Aggregate minute-level sensor data into hourly records.

    Sensor measurements: hourly mean.
    Target: last observed target value in the hour.
    """

    print("\n========== HOURLY SENSOR DATA ==========\n")

    indexed_data = dataframe.set_index(timestamp_column)

    aggregation_rules = {
        feature: "mean"
        for feature in sensor_features
    }

    aggregation_rules[TARGET_COLUMN] = "last"

    hourly_data = (
        indexed_data
        .resample("1h")
        .agg(aggregation_rules)
        .reset_index()
    )

    hourly_data = hourly_data.sort_values(
        timestamp_column
    ).reset_index(drop=True)

    print("Hourly shape:", hourly_data.shape)
    print("Hourly sensor features:", len(sensor_features))

    if not hourly_data.empty:
        print("First hour:", hourly_data[timestamp_column].iloc[0])
        print("Last hour:", hourly_data[timestamp_column].iloc[-1])

    print(
        "Hourly target distribution:"
    )
    print(
        hourly_data[TARGET_COLUMN]
        .value_counts(dropna=False)
        .sort_index()
    )

    return hourly_data


# ============================================================
# PDF REPORT MODALITY
# ============================================================

def load_report_modality():
    """
    Load the 31 already-extracted reports from JSON.

    Expected structure:
    {
        "reports": [
            {
                "metadata": {
                    "report_id": ...,
                    "period": {
                        "start": ...,
                        "end": ...
                    }
                },
                "semantic_text": "..."
            }
        ]
    }

    availability_verified and availability_date are deliberately
    not used as filtering conditions.
    """

    print("\n========== PDF REPORT MODALITY ==========\n")

    if not REPORTS_FILE.exists():
        raise FileNotFoundError(
            f"Reports JSON not found: {REPORTS_FILE}"
        )

    with open(
        REPORTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "The JSON root must be an object containing 'reports'."
        )

    records = data.get("reports")

    if not isinstance(records, list):
        raise ValueError(
            "The JSON must contain a list named 'reports'."
        )

    if not records:
        raise ValueError(
            "The reports list is empty."
        )

    reports = []

    for index, report in enumerate(records, start=1):

        if not isinstance(report, dict):
            raise ValueError(
                f"Report number {index} is not a JSON object."
            )

        metadata = report.get("metadata")

        if not isinstance(metadata, dict):
            raise ValueError(
                f"Report number {index}: invalid or missing metadata."
            )

        period = metadata.get("period")

        if not isinstance(period, dict):
            raise ValueError(
                f"Report number {index}: missing metadata.period."
            )

        report_id = metadata.get(
            "report_id",
            f"report_{index}"
        )

        period_start = pd.to_datetime(
            period.get("start"),
            errors="coerce"
        )

        period_end = pd.to_datetime(
            period.get("end"),
            errors="coerce"
        )

        if pd.isna(period_start) or pd.isna(period_end):
            raise ValueError(
                f"Report {report_id}: invalid period.start or period.end."
            )

        if period_end < period_start:
            raise ValueError(
                f"Report {report_id}: period end is before period start."
            )

        # semantic_text is at the report root, not inside metadata.
        semantic_text = report.get("semantic_text")

        if not isinstance(semantic_text, str):
            raise ValueError(
                f"Report {report_id}: semantic_text is missing or invalid."
            )

        semantic_text = semantic_text.strip()

        if not semantic_text:
            raise ValueError(
                f"Report {report_id}: semantic_text is empty."
            )

        # Conservative temporal alignment:
        # a report covering a complete end date is considered usable
        # from the following day. This is an alignment assumption,
        # not a verified publication date.
        available_at = (
            period_end.normalize() + pd.Timedelta(days=1)
        )

        reports.append({
            "report_id": report_id,
            "filename": metadata.get("filename"),
            "period_start": period_start,
            "period_end": period_end,
            "available_at": available_at,
            "text": semantic_text,
        })

    reports_dataframe = pd.DataFrame(reports)

    # Stable sorting keeps the original order for equal availability dates.
    reports_dataframe = reports_dataframe.sort_values(
        ["available_at"],
        kind="stable"
    ).reset_index(drop=True)

    print("Reports loaded:", len(reports_dataframe))
    print(
        "Reports with semantic text:",
        reports_dataframe["text"].notna().sum()
    )
    print(
        "First report period:",
        reports_dataframe["period_start"].min()
    )
    print(
        "Last report period:",
        reports_dataframe["period_end"].max()
    )
    print(
        "First alignment date:",
        reports_dataframe["available_at"].min()
    )
    print(
        "Last alignment date:",
        reports_dataframe["available_at"].max()
    )

    return reports_dataframe


# ============================================================
# LOAD ALL MODALITIES
# ============================================================

def load_modalities():

    sensor_data, timestamp_column, sensor_features = (
        load_sensor_modality()
    )

    hourly_sensor_data = build_hourly_sensor_data(
        sensor_data,
        timestamp_column,
        sensor_features
    )

    reports_data = load_report_modality()

    return {
        "sensor_data": hourly_sensor_data,
        "timestamp_column": timestamp_column,
        "sensor_features": sensor_features,
        "reports_data": reports_data,
    }


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    modalities = load_modalities()

    print("\n========== MODALITIES SUMMARY ==========\n")
    print(
        "Hourly sensor records:",
        len(modalities["sensor_data"])
    )
    print(
        "Sensor features:",
        len(modalities["sensor_features"])
    )
    print(
        "PDF reports:",
        len(modalities["reports_data"])
    )

    print("\nModality loading completed successfully.")
