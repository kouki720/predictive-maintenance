import importlib
import json

import pandas as pd
import pytest
import yaml

from src.common import config_loader


@pytest.fixture
def validation_module(tmp_path, monkeypatch):
    """Charge le module avec une configuration de test isolée."""

    config_file = tmp_path / "params.yaml"

    config = {
        "paths": {
            "datasets": {
                "sensor_temporal": str(tmp_path / "sensor.csv"),
            },
            "metadata": {
                "sensor": str(tmp_path / "metadata.json"),
            },
            "reports": {
                "validation": str(tmp_path / "validation"),
                "validation_report": str(
                    tmp_path / "validation" / "report.json"
                ),
            },
        }
    }

    config_file.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        config_file,
    )
    config_loader.load_config.cache_clear()

    import src.validation.validate_dataset as validation

    validation = importlib.reload(validation)

    yield validation

    config_loader.load_config.cache_clear()


def create_valid_dataset(tmp_path):
    sensor_columns = [
        f"sensor_{index}"
        for index in range(20)
    ]

    data = {
        "timestamp": pd.date_range(
            "2026-01-01 00:00:00",
            periods=3,
            freq="min",
        ).astype(str),
    }

    for column in sensor_columns:
        data[column] = [10.0, 11.0, 12.0]

    data["machine_status"] = [
        "NORMAL",
        "NORMAL",
        "NORMAL",
    ]

    df = pd.DataFrame(data)

    dataset_file = tmp_path / "sensor.csv"
    df.to_csv(dataset_file, index=False)

    metadata = {
        "sensors": [
            {
                "sensor_id": f"S{index}",
                "sensor_name": f"Sensor {index}",
                "sensor_type": "temperature",
                "selected_column": column,
            }
            for index, column in enumerate(sensor_columns)
        ]
    }

    metadata_file = tmp_path / "metadata.json"
    metadata_file.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    return df, dataset_file, metadata_file


def test_validation_pipeline_passes_with_valid_dataset(
    tmp_path,
    validation_module,
):
    df, dataset_file, metadata_file = create_valid_dataset(tmp_path)

    validation_module.INPUT_FILE = dataset_file
    validation_module.METADATA_FILE = metadata_file
    validation_module.REPORT_DIR = tmp_path / "validation"
    validation_module.REPORT_FILE = (
        validation_module.REPORT_DIR / "report.json"
    )

    result = validation_module.validate_dataset()

    assert result["summary"]["validation_passed"] is True
    assert result["summary"]["rows"] == len(df)
    assert result["summary"]["sensor_count"] == 20

    assert validation_module.REPORT_FILE.is_file()

    saved_report = json.loads(
        validation_module.REPORT_FILE.read_text(encoding="utf-8")
    )

    assert saved_report["summary"]["validation_passed"] is True


def test_validation_pipeline_detects_duplicate_timestamps(
    tmp_path,
    validation_module,
):
    df, dataset_file, metadata_file = create_valid_dataset(tmp_path)

    df.loc[1, "timestamp"] = df.loc[0, "timestamp"]
    df.to_csv(dataset_file, index=False)

    validation_module.INPUT_FILE = dataset_file
    validation_module.METADATA_FILE = metadata_file
    validation_module.REPORT_DIR = tmp_path / "validation"
    validation_module.REPORT_FILE = (
        validation_module.REPORT_DIR / "report.json"
    )

    result = validation_module.validate_dataset()

    assert result["timestamp"]["duplicate_timestamps"] == 1
    assert result["summary"]["validation_passed"] is False


def test_validation_pipeline_detects_temporal_gaps(
    tmp_path,
    validation_module,
):
    df, dataset_file, metadata_file = create_valid_dataset(tmp_path)

    df.loc[2, "timestamp"] = "2026-01-01 00:05:00"
    df.to_csv(dataset_file, index=False)

    validation_module.INPUT_FILE = dataset_file
    validation_module.METADATA_FILE = metadata_file
    validation_module.REPORT_DIR = tmp_path / "validation"
    validation_module.REPORT_FILE = (
        validation_module.REPORT_DIR / "report.json"
    )

    result = validation_module.validate_dataset()

    assert result["timestamp"]["gaps"] == 1
    assert result["summary"]["validation_passed"] is False