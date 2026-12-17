
import pandas as pd


def create_source_dataset():
    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01",
            periods=3,
            freq="min"
        ),
        "sensor_1": [10.0, None, 30.0],
        "sensor_2": [20.0, 25.0, 30.0],
        "machine_status": ["NORMAL", "NORMAL", "BROKEN"]
    })


def test_source_dataset_is_not_modified():
    source = create_source_dataset()
    original = source.copy(deep=True)

    # Simulate a read-only quality analysis.
    source.isna().sum()

    pd.testing.assert_frame_equal(source, original)


def test_quality_dataset_preserves_original_rows():
    source = create_source_dataset()

    quality = source.copy(deep=True)
    quality["sensor_1_is_missing"] = (
        quality["sensor_1"].isna().astype(int)
    )

    assert len(quality) == len(source)


def test_original_columns_are_preserved():
    source = create_source_dataset()

    quality = source.copy(deep=True)
    quality["sensor_1_is_missing"] = (
        quality["sensor_1"].isna().astype(int)
    )

    assert set(source.columns).issubset(set(quality.columns))


def test_missing_indicator_is_correct():
    source = create_source_dataset()

    quality = source.copy(deep=True)
    quality["sensor_1_is_missing"] = (
        quality["sensor_1"].isna().astype(int)
    )

    expected = [0, 1, 0]

    assert quality["sensor_1_is_missing"].tolist() == expected


def test_missing_count_matches_indicator():
    source = create_source_dataset()

    quality = source.copy(deep=True)
    quality["sensor_1_is_missing"] = (
        quality["sensor_1"].isna().astype(int)
    )

    missing_count = quality["sensor_1_is_missing"].sum()

    assert missing_count == source["sensor_1"].isna().sum()
