
import pandas as pd
import pytest


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "sensor_1": [10.0, None, 30.0],
        "sensor_2": [None, 20.0, 30.0],
        "machine_status": ["NORMAL", "NORMAL", "BROKEN"]
    })


def test_detect_missing_values_per_column(sample_dataset):
    missing = sample_dataset.isna().sum()

    assert missing["sensor_1"] == 1
    assert missing["sensor_2"] == 1
    assert missing["machine_status"] == 0


def test_detect_total_missing_values(sample_dataset):
    assert sample_dataset.isna().sum().sum() == 2


def test_dataset_without_missing_values():
    df = pd.DataFrame({
        "sensor_1": [10, 20, 30],
        "sensor_2": [15, 25, 35]
    })

    assert df.isna().sum().sum() == 0


def test_missing_percentage():
    df = pd.DataFrame({
        "sensor_1": [10, None, 30, None]
    })

    percentage = df["sensor_1"].isna().mean() * 100

    assert percentage == pytest.approx(50.0)
