
import pandas as pd
import pytest

from src.ingestion import manage_temporal_data


def create_sensor_csv(path, timestamps):
    df = pd.DataFrame({
        "timestamp": timestamps,
        "sensor_1": [10.0] * len(timestamps),
        "machine_status": ["NORMAL"] * len(timestamps)
    })

    df.to_csv(path, index=False)


def test_temporal_pipeline_preserves_source(tmp_path, monkeypatch):
    source = tmp_path / "sensor_simulation.csv"
    output_dir = tmp_path / "extracted"
    output = output_dir / "sensor_temporal.csv"

    timestamps = [
        "2026-01-01 00:00:00",
        "2026-01-01 00:01:00",
        "2026-01-01 00:02:00"
    ]

    create_sensor_csv(source, timestamps)

    original = source.read_bytes()

    monkeypatch.setattr(
        manage_temporal_data,
        "INPUT_FILE",
        source
    )
    monkeypatch.setattr(
        manage_temporal_data,
        "OUTPUT_DIR",
        output_dir
    )
    monkeypatch.setattr(
        manage_temporal_data,
        "OUTPUT_FILE",
        output
    )

    result = manage_temporal_data.manage_temporal_data()

    assert output.exists()
    assert len(result) == 3
    assert result["timestamp"].is_monotonic_increasing

    assert source.read_bytes() == original

    saved = pd.read_csv(output, parse_dates=["timestamp"])

    assert len(saved) == 3
    assert saved["timestamp"].is_monotonic_increasing


def test_temporal_pipeline_rejects_invalid_timestamps(
    tmp_path,
    monkeypatch
):
    source = tmp_path / "invalid_sensor.csv"

    create_sensor_csv(
        source,
        [
            "2026-01-01 00:00:00",
            "invalid_timestamp"
        ]
    )

    monkeypatch.setattr(
        manage_temporal_data,
        "INPUT_FILE",
        source
    )
    monkeypatch.setattr(
        manage_temporal_data,
        "OUTPUT_DIR",
        tmp_path
    )
    monkeypatch.setattr(
        manage_temporal_data,
        "OUTPUT_FILE",
        tmp_path / "output.csv"
    )

    with pytest.raises(ValueError, match="Invalid timestamps"):
        manage_temporal_data.manage_temporal_data()


def test_temporal_pipeline_rejects_unsorted_data(
    tmp_path,
    monkeypatch
):
    source = tmp_path / "unsorted_sensor.csv"

    create_sensor_csv(
        source,
        [
            "2026-01-01 00:02:00",
            "2026-01-01 00:01:00"
        ]
    )

    monkeypatch.setattr(
        manage_temporal_data,
        "INPUT_FILE",
        source
    )
    monkeypatch.setattr(
        manage_temporal_data,
        "OUTPUT_DIR",
        tmp_path
    )
    monkeypatch.setattr(
        manage_temporal_data,
        "OUTPUT_FILE",
        tmp_path / "output.csv"
    )

    with pytest.raises(ValueError, match="not chronologically ordered"):
        manage_temporal_data.manage_temporal_data()
