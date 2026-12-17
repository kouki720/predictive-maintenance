import json

import pandas as pd
import pytest

from src.metadata import create_sensor_metadata as metadata_module


def test_sensor_metadata_contains_all_declared_sensors(tmp_path, monkeypatch):
    input_file = tmp_path / "sensor_selected.csv"
    output_dir = tmp_path / "metadata"
    output_file = output_dir / "sensor_metadata.json"

    sensor_columns = [
        item["sensor_name"]
        for item in metadata_module.SENSOR_METADATA.values()
    ]

    pd.DataFrame(columns=["timestamp", *sensor_columns, "machine_status"]).to_csv(
        input_file, index=False
    )

    monkeypatch.setattr(metadata_module, "INPUT_FILE", input_file)
    monkeypatch.setattr(metadata_module, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(metadata_module, "OUTPUT_FILE", output_file)

    metadata_module.create_sensor_metadata()

    result = json.loads(output_file.read_text(encoding="utf-8"))

    assert len(result["sensors"]) == 20
    assert result["dataset"]["total_selected_sensors"] == 20
    assert {
        sensor["sensor_name"] for sensor in result["sensors"]
    } == set(sensor_columns)


def test_sensor_metadata_rejects_missing_sensor_column(tmp_path, monkeypatch):
    input_file = tmp_path / "sensor_selected.csv"
    output_dir = tmp_path / "metadata"
    output_file = output_dir / "sensor_metadata.json"

    sensor_columns = [
        item["sensor_name"]
        for item in metadata_module.SENSOR_METADATA.values()
    ]
    sensor_columns.remove("motor_speed")

    pd.DataFrame(columns=["timestamp", *sensor_columns, "machine_status"]).to_csv(
        input_file, index=False
    )

    monkeypatch.setattr(metadata_module, "INPUT_FILE", input_file)
    monkeypatch.setattr(metadata_module, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(metadata_module, "OUTPUT_FILE", output_file)

    with pytest.raises(ValueError, match="motor_speed"):
        metadata_module.create_sensor_metadata()

    assert not output_file.exists()