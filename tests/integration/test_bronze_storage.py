import hashlib
import json

import pytest

from src.storage import create_bronze as bronze_module


def prepare_bronze(tmp_path, monkeypatch):
    source = tmp_path / "sensor.csv"
    source.write_bytes(b"timestamp,sensor_00\n2026-04-01 00:00:00,12.5\n")

    bronze_root = tmp_path / "bronze"

    monkeypatch.setattr(bronze_module, "SOURCE_FILE", source)
    monkeypatch.setattr(bronze_module, "BRONZE_ROOT", bronze_root)
    monkeypatch.setattr(
        bronze_module, "SOURCE_RELATIVE_PATH", "datasets/raw/extracted/sensor.csv"
    )
    monkeypatch.setattr(
        bronze_module, "BRONZE_RELATIVE_PATH", "datasets/bronze/pump_sensor_data"
    )
    monkeypatch.setattr(
        bronze_module, "SELECTED_RELATIVE_PATH",
        "datasets/raw/extracted/sensor_selected.csv"
    )
    monkeypatch.setattr(
        bronze_module, "TEMPORAL_RELATIVE_PATH",
        "datasets/raw/extracted/sensor_temporal.csv"
    )

    return source, bronze_root


def test_bronze_copy_preserves_source_content(tmp_path, monkeypatch):
    source, bronze_root = prepare_bronze(tmp_path, monkeypatch)
    original_content = source.read_bytes()
    expected_hash = hashlib.sha256(original_content).hexdigest()

    bronze_module.create_bronze_storage()

    version_dir = bronze_root / expected_hash[:12]
    bronze_file = version_dir / "sensor.csv"
    metadata_file = version_dir / "bronze_metadata.json"

    assert bronze_file.exists()
    assert metadata_file.exists()
    assert bronze_file.read_bytes() == original_content
    assert source.read_bytes() == original_content

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

    assert metadata["storage_layer"] == "BRONZE"
    assert metadata["bronze_file"]["sha256"] == expected_hash
    assert metadata["ingestion"]["hash_verification"] == "passed"
    assert metadata["data_preservation"]["original_data_modified"] is False


def test_bronze_existing_version_is_not_recopied(tmp_path, monkeypatch):
    source, bronze_root = prepare_bronze(tmp_path, monkeypatch)
    expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    version_dir = bronze_root / expected_hash[:12]
    version_dir.mkdir(parents=True)

    bronze_file = version_dir / "sensor.csv"
    bronze_file.write_bytes(source.read_bytes())

    before = bronze_file.read_bytes()

    bronze_module.create_bronze_storage()

    assert bronze_file.read_bytes() == before
    assert (version_dir / "bronze_metadata.json").exists()