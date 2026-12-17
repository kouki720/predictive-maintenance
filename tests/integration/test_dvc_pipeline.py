from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_dvc_file_exists():
    assert (PROJECT_ROOT / "dvc.yaml").is_file()


def test_dvc_pipeline_contains_expected_stages():
    dvc_file = PROJECT_ROOT / "dvc.yaml"

    with dvc_file.open("r", encoding="utf-8") as file:
        pipeline = yaml.safe_load(file)

    stages = pipeline["stages"]

    expected_stages = [
        "download_data",
        "select_sensors",
        "run_simulation",
        "manage_temporal_data",
        "create_sensor_metadata",
        "validate_dataset",
        "track_lineage",
        "create_bronze",
        "load_reports",
        "validate_reports",
        "store_reports",
        "create_report_metadata",
        "track_report_lineage",
        "build_sensor_quality",
        "build_dataset_statistics",
    ]

    for stage in expected_stages:
        assert stage in stages


def test_quality_stage_declares_expected_dependencies():
    dvc_file = PROJECT_ROOT / "dvc.yaml"

    with dvc_file.open("r", encoding="utf-8") as file:
        pipeline = yaml.safe_load(file)

    stage = pipeline["stages"]["build_sensor_quality"]

    assert "src/quality/build_sensor_quality.py" in stage["deps"]
    assert "datasets/raw/extracted/sensor_selected.csv" in stage["deps"]

    assert "datasets/quality/sensor_quality.csv" in stage["outs"]
    assert "datasets/quality/quality_report.json" in stage["outs"]


def test_validation_stage_declares_expected_outputs():
    dvc_file = PROJECT_ROOT / "dvc.yaml"

    with dvc_file.open("r", encoding="utf-8") as file:
        pipeline = yaml.safe_load(file)

    stage = pipeline["stages"]["validate_dataset"]

    assert "src/validation/validate_dataset.py" in stage["deps"]
    assert (
        "datasets/reports/validation/validation_report.json"
        in stage["outs"]
    )