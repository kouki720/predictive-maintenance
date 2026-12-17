
import subprocess
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_dvc_yaml_is_valid():
    dvc_file = PROJECT_ROOT / "dvc.yaml"

    assert dvc_file.exists()

    with dvc_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    assert isinstance(config, dict)
    assert "stages" in config
    assert isinstance(config["stages"], dict)


def test_dvc_pipeline_contains_expected_stages():
    dvc_file = PROJECT_ROOT / "dvc.yaml"

    with dvc_file.open("r", encoding="utf-8") as file:
        stages = yaml.safe_load(file)["stages"]

    expected_stages = {
        "download_data",
        "select_sensors",
        "augment_sensor_data",
        "validate_augmentation",
        "run_simulation",
        "manage_temporal_data",
        "validate_dataset",
        "load_reports",
        "validate_reports",
        "create_report_metadata",
        "track_report_lineage",
        "build_sensor_quality",
        "build_dataset_statistics"
    }

    assert expected_stages.issubset(set(stages.keys()))


def test_dvc_stages_have_commands():
    dvc_file = PROJECT_ROOT / "dvc.yaml"

    with dvc_file.open("r", encoding="utf-8") as file:
        stages = yaml.safe_load(file)["stages"]

    for stage_name, stage in stages.items():
        assert "cmd" in stage, (
            f"Stage '{stage_name}' has no command."
        )

        assert isinstance(stage["cmd"], str)
        assert stage["cmd"].strip()


def test_dvc_stages_have_valid_dependency_lists():
    dvc_file = PROJECT_ROOT / "dvc.yaml"

    with dvc_file.open("r", encoding="utf-8") as file:
        stages = yaml.safe_load(file)["stages"]

    for stage_name, stage in stages.items():
        deps = stage.get("deps", [])

        assert isinstance(deps, list), (
            f"Invalid dependencies in stage '{stage_name}'."
        )

        for dependency in deps:
            assert isinstance(dependency, str), (
                f"Invalid dependency in stage '{stage_name}'."
            )


def test_dvc_graph_can_be_generated():
    result = subprocess.run(
        ["dvc", "dag"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60
    )

    assert result.returncode == 0, (
        "DVC could not generate the pipeline graph.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
