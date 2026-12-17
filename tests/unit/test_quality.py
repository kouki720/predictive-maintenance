import pandas as pd

from src.quality.build_sensor_quality import build_missing_sequences


def test_build_missing_sequences_detects_one_sequence():
    timestamps = pd.date_range(
        "2026-01-01 00:00:00",
        periods=4,
        freq="min",
    )

    mask = [False, True, True, False]

    result = build_missing_sequences(mask, timestamps)

    assert len(result) == 1
    assert result[0]["missing_rows"] == 2
    assert result[0]["duration_minutes"] == 2
    assert result[0]["start"] == timestamps[1].isoformat()
    assert result[0]["end"] == timestamps[2].isoformat()


def test_build_missing_sequences_detects_separate_sequences():
    timestamps = pd.date_range(
        "2026-01-01 00:00:00",
        periods=5,
        freq="min",
    )

    mask = [True, True, False, True, False]

    result = build_missing_sequences(mask, timestamps)

    assert len(result) == 2
    assert result[0]["missing_rows"] == 2
    assert result[1]["missing_rows"] == 1


def test_build_missing_sequences_splits_on_temporal_gap():
    timestamps = [
        pd.Timestamp("2026-01-01 00:00:00"),
        pd.Timestamp("2026-01-01 00:01:00"),
        pd.Timestamp("2026-01-01 00:05:00"),
    ]

    mask = [True, True, True]

    result = build_missing_sequences(mask, timestamps)

    assert len(result) == 2
    assert result[0]["missing_rows"] == 2
    assert result[1]["missing_rows"] == 1


def test_build_missing_sequences_returns_empty_list_without_missing():
    timestamps = pd.date_range(
        "2026-01-01 00:00:00",
        periods=3,
        freq="min",
    )

    mask = [False, False, False]

    result = build_missing_sequences(mask, timestamps)

    assert result == []