
import pandas as pd
import pytest


EXPECTED_COLUMNS = {
    "timestamp",
    "sensor_1",
    "sensor_2",
    "machine_status"
}


def create_dataset():
    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01",
            periods=3,
            freq="min"
        ),
        "sensor_1": [10.0, 20.0, 30.0],
        "sensor_2": [15.0, 25.0, 35.0],
        "machine_status": ["NORMAL", "NORMAL", "BROKEN"]
    })


def test_required_columns_are_present():
    df = create_dataset()

    assert EXPECTED_COLUMNS.issubset(set(df.columns))


def test_missing_required_column_is_detected():
    df = create_dataset().drop(columns=["sensor_2"])

    missing_columns = EXPECTED_COLUMNS - set(df.columns)

    assert missing_columns == {"sensor_2"}


def test_sensor_columns_are_numeric():
    df = create_dataset()

    sensor_columns = ["sensor_1", "sensor_2"]

    for column in sensor_columns:
        assert pd.api.types.is_numeric_dtype(df[column])


def test_timestamp_column_is_datetime():
    df = create_dataset()

    assert pd.api.types.is_datetime64_any_dtype(
        df["timestamp"]
    )


def test_machine_status_is_string():
    df = create_dataset()

    assert pd.api.types.is_string_dtype(
        df["machine_status"]
    ) or df["machine_status"].dtype == object


def test_empty_dataset_is_detected():
    df = create_dataset().iloc[0:0]

    assert df.empty
