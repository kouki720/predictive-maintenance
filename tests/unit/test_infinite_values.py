
import numpy as np
import pandas as pd


def test_detect_positive_infinity():
    df = pd.DataFrame({
        "sensor_1": [10.0, np.inf, 30.0]
    })

    assert np.isposinf(df["sensor_1"]).sum() == 1


def test_detect_negative_infinity():
    df = pd.DataFrame({
        "sensor_1": [10.0, -np.inf, 30.0]
    })

    assert np.isneginf(df["sensor_1"]).sum() == 1


def test_detect_all_infinite_values():
    df = pd.DataFrame({
        "sensor_1": [10.0, np.inf, -np.inf],
        "sensor_2": [20.0, 30.0, 40.0]
    })

    numeric_df = df.select_dtypes(include="number")

    assert np.isinf(numeric_df.to_numpy()).sum() == 2


def test_dataset_without_infinite_values():
    df = pd.DataFrame({
        "sensor_1": [10.0, 20.0, 30.0]
    })

    assert not np.isinf(df.to_numpy()).any()
