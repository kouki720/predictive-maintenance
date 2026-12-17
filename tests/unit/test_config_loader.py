from pathlib import Path

import yaml

from src.common import config_loader


def write_config(tmp_path, content):
    config_file = tmp_path / "params.yaml"
    config_file.write_text(
        yaml.safe_dump(content),
        encoding="utf-8",
    )
    return config_file


def test_load_config_returns_dictionary(tmp_path, monkeypatch):
    config_file = write_config(
        tmp_path,
        {"project": {"name": "predictive-maintenance"}},
    )

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        config_file,
    )
    config_loader.load_config.cache_clear()

    result = config_loader.load_config()

    assert isinstance(result, dict)
    assert result["project"]["name"] == "predictive-maintenance"

    config_loader.load_config.cache_clear()


def test_load_config_raises_when_file_missing(tmp_path, monkeypatch):
    missing_file = tmp_path / "missing.yaml"

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        missing_file,
    )
    config_loader.load_config.cache_clear()

    try:
        config_loader.load_config()
        assert False, "FileNotFoundError was expected"
    except FileNotFoundError:
        pass
    finally:
        config_loader.load_config.cache_clear()


def test_load_config_rejects_empty_yaml(tmp_path, monkeypatch):
    config_file = tmp_path / "params.yaml"
    config_file.write_text("", encoding="utf-8")

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        config_file,
    )
    config_loader.load_config.cache_clear()

    try:
        config_loader.load_config()
        assert False, "ValueError was expected"
    except ValueError:
        pass
    finally:
        config_loader.load_config.cache_clear()


def test_get_value_supports_nested_keys(tmp_path, monkeypatch):
    config_file = write_config(
        tmp_path,
        {
            "paths": {
                "datasets": {
                    "sensor": "datasets/sensor.csv"
                }
            }
        },
    )

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        config_file,
    )
    config_loader.load_config.cache_clear()

    assert (
        config_loader.get_value("paths.datasets.sensor")
        == "datasets/sensor.csv"
    )

    config_loader.load_config.cache_clear()


def test_get_value_returns_default_for_unknown_key(
    tmp_path,
    monkeypatch,
):
    config_file = write_config(
        tmp_path,
        {"project": {"name": "test"}},
    )

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        config_file,
    )
    config_loader.load_config.cache_clear()

    assert (
        config_loader.get_value("project.version", "1.0")
        == "1.0"
    )

    config_loader.load_config.cache_clear()


def test_get_path_resolves_relative_path(tmp_path, monkeypatch):
    config_file = write_config(
        tmp_path,
        {"paths": {"dataset": "datasets/sensor.csv"}},
    )

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        config_file,
    )
    monkeypatch.setattr(
        config_loader,
        "PROJECT_ROOT",
        tmp_path,
    )
    config_loader.load_config.cache_clear()

    result = config_loader.get_path("paths.dataset")

    assert result == (tmp_path / "datasets" / "sensor.csv").resolve()
    assert result.is_absolute()

    config_loader.load_config.cache_clear()


def test_get_path_rejects_invalid_value(tmp_path, monkeypatch):
    config_file = write_config(
        tmp_path,
        {"paths": {"dataset": None}},
    )

    monkeypatch.setattr(
        config_loader,
        "CONFIG_FILE",
        config_file,
    )
    config_loader.load_config.cache_clear()

    try:
        config_loader.get_path("paths.dataset")
        assert False, "ValueError was expected"
    except ValueError:
        pass
    finally:
        config_loader.load_config.cache_clear()