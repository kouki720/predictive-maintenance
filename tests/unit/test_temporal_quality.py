
import pandas as pd
import pytest


def test_valid_timestamp_conversion():
    values = pd.Series([
        "2026-01-01 00:00:00",
        "2026-01-01 00:01:00"
    ])

    timestamps = pd.to_datetime(values, errors="coerce")

    assert timestamps.notna().all()


def test_invalid_timestamp_detection():
    values = pd.Series([
        "2026-01-01 00:00:00",
        "invalid_timestamp"
    ])

    timestamps = pd.to_datetime(values, errors="coerce")

    assert timestamps.isna().sum() == 1


def test_chronological_order():
    timestamps = pd.Series(pd.to_datetime([
        "2026-01-01 00:00:00",
        "2026-01-01 00:01:00",
        "2026-01-01 00:02:00"
    ]))

    assert timestamps.is_monotonic_increasing


def test_detect_non_chronological_order():
    timestamps = pd.Series(pd.to_datetime([
        "2026-01-01 00:00:00",
        "2026-01-01 00:02:00",
        "2026-01-01 00:01:00"
    ]))

    assert not timestamps.is_monotonic_increasing


def test_detect_temporal_gap():
    timestamps = pd.Series(pd.to_datetime([
        "2026-01-01 00:00:00",
        "2026-01-01 00:01:00",
        "2026-01-01 00:05:00"
    ]))

    gaps = timestamps.diff().dropna()
    detected_gaps = gaps[gaps > pd.Timedelta(minutes=1)]

    assert len(detected_gaps) == 1
    assert detected_gaps.iloc[0] == pd.Timedelta(minutes=4)


def test_regular_temporal_intervals():
    timestamps = pd.Series(pd.date_range(
        "2026-01-01",
        periods=5,
        freq="min"
    ))

    intervals = timestamps.diff().dropna()

    assert (intervals == pd.Timedelta(minutes=1)).all()
