import hashlib
import json

import pandas as pd
import pytest

from src.lineage import track_lineage as lineage_module


def prepare_lineage_files(tmp_path, monkeypatch):
    original = tmp_path / "sensor.csv"
    selected = tmp_path / "sensor_selected.csv"
    temporal = tmp_path / "sensor_temporal.csv"
    metadata = tmp_path / "sensor_metadata.json"

    original.write_text("original,data\n1,10\n", encoding="utf-8")
    selected.write_text("selected,data\n1,10\n", encoding="utf-8")

    pd.DataFrame({
        "timestamp": ["2026-04-01 00:00:00", "2026-04-01 00:01:00"],
        "motor_speed": [100, 101],
        "machine_status": ["NORMAL", "NORMAL"],
    }).to_csv(temporal, index=False)

    metadata.write_text(
        json.dumps({
            "dataset": {
                "date_transformation": {
                    "applied": True,
                    "original_year": 2018,
                    "target_year": 2026,
                }
            }
        }),
        encoding="utf-8",
    )

    lineage_dir = tmp_path / "lineage"

    monkeypatch.setattr(lineage_module, "ORIGINAL_FILE", original)
    monkeypatch.setattr(lineage_module, "SELECTED_FILE", selected)
    monkeypatch.setattr(lineage_module, "TEMPORAL_FILE", temporal)
    monkeypatch.setattr(lineage_module, "METADATA_FILE", metadata)
    monkeypatch.setattr(lineage_module, "LINEAGE_DIR", lineage_dir)
    monkeypatch.setattr(
        lineage_module, "MANIFEST_FILE", lineage_dir / "manifest.json"
    )
    monkeypatch.setattr(
        lineage_module, "HISTORY_FILE", lineage_dir / "history.json"
    )

    return original, selected, temporal, metadata, lineage_dir


def test_lineage_manifest_contains_file_hashes(tmp_path, monkeypatch):
    original, selected, temporal, metadata, lineage_dir = (
        prepare_lineage_files(tmp_path, monkeypatch)
    )

    lineage_module.track_lineage()

    manifest_path = lineage_dir / "manifest.json"
    history_path = lineage_dir / "history.json"

    assert manifest_path.exists()
    assert history_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_hash = hashlib.sha256(original.read_bytes()).hexdigest()

    assert manifest["files"]["original_dataset"]["sha256"] == expected_hash
    assert manifest["dataset_information"]["rows"] == 2
    assert manifest["dataset_information"]["sensor_count"] == 1
    assert manifest["date_transformation"]["target_year"] == 2026

    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history) == 1


def test_lineage_rejects_missing_required_file(tmp_path, monkeypatch):
    original, selected, temporal, metadata, lineage_dir = (
        prepare_lineage_files(tmp_path, monkeypatch)
    )

    temporal.unlink()

    with pytest.raises(FileNotFoundError):
        lineage_module.track_lineage()

    assert not (lineage_dir / "manifest.json").exists()