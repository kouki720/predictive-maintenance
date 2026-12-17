
import pandas as pd


def test_detect_duplicate_rows():
    df = pd.DataFrame({
        "timestamp": [
            "2026-01-01 00:00:00",
            "2026-01-01 00:01:00",
            "2026-01-01 00:01:00"
        ],
        "sensor_1": [10, 20, 20]
    })

    assert df.duplicated().sum() == 1


def test_detect_duplicate_timestamps():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:01:00",
            "2026-01-01 00:01:00"
        ]),
        "sensor_1": [10, 20, 25]
    })

    assert df["timestamp"].duplicated().sum() == 1


def test_no_duplicate_timestamps():
    df = pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01",
            periods=3,
            freq="min"
        )
    })

    assert df["timestamp"].duplicated().sum() == 0


def test_duplicate_detection_does_not_modify_dataset():
    df = pd.DataFrame({
        "sensor_1": [10, 20, 20]
    })

    original = df.copy(deep=True)

    df.duplicated()

    pd.testing.assert_frame_equal(df, original)
