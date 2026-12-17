import pandas as pd
import pytest

from src.ingestion import select_sensors as selection_module


def prepare_sensor_source(tmp_path, monkeypatch, missing_column=None):
    input_file = tmp_path / "sensor.csv"
    output_dir = tmp_path / "extracted"
    output_file = output_dir / "sensor_selected.csv"

    source_columns = [
        "timestamp",
        *selection_module.SENSOR_MAPPING.keys(),
        "machine_status",
    ]

    if missing_column is not None:
        source_columns.remove(missing_column)

    data = {}

    for column in source_columns:
        if column == "timestamp":
            data[column] = [
                "2018-04-01 00:00:00",
                "2018-04-01 00:01:00",
            ]
        elif column == "machine_status":
            data[column] = ["NORMAL", "NORMAL"]
        else:
            data[column] = [10.0, 11.0]

    pd.DataFrame(data).to_csv(input_file, index=False)

    monkeypatch.setattr(selection_module, "INPUT_FILE", input_file)
    monkeypatch.setattr(selection_module, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(selection_module, "OUTPUT_FILE", output_file)

    return input_file, output_file


def test_sensor_selection_maps_columns_and_shifts_dates(tmp_path, monkeypatch):
    input_file, output_file = prepare_sensor_source(tmp_path, monkeypatch)
    original_content = input_file.read_bytes()

    result = selection_module.select_sensors()

    assert output_file.exists()
    assert len(result) == 2
    assert len(result.columns) == 22

    assert "motor_casing_vibration" in result.columns
    assert "motor_speed" in result.columns
    assert "machine_status" in result.columns

    assert pd.to_datetime(result["timestamp"]).dt.year.tolist() == [2026, 2026]

    assert input_file.read_bytes() == original_content

    saved_result = pd.read_csv(output_file)
    assert saved_result.columns.tolist() == result.columns.tolist()


def test_sensor_selection_rejects_missing_source_column(tmp_path, monkeypatch):
    prepare_sensor_source(
        tmp_path,
        monkeypatch,
        missing_column="sensor_04",
    )

    with pytest.raises(ValueError, match="sensor_04"):
        selection_module.select_sensors()

    assert not (tmp_path / "extracted" / "sensor_selected.csv").exists()