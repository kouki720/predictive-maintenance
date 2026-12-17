import json

import pandas as pd
import pytest

import src.quality.build_sensor_quality as quality


def create_sensor_dataset(path):
    df = pd.DataFrame({
        "timestamp": [
            "2026-01-01 00:00:00",
            "2026-01-01 00:01:00",
            "2026-01-01 00:02:00",
        ],
        "sensor_1": [10.0, None, None],
        "sensor_2": [20.0, 21.0, 22.0],
        "machine_status": [
            "NORMAL",
            "NORMAL",
            "NORMAL",
        ],
    })

    df.to_csv(path, index=False)
    return df


def test_quality_pipeline_creates_expected_outputs(
    tmp_path,
    monkeypatch,
):
    source_file = tmp_path / "sensor_selected.csv"
    output_file = tmp_path / "output" / "sensor_quality.csv"
    report_file = tmp_path / "reports" / "quality_report.json"

    original_df = create_sensor_dataset(source_file)

    configured_paths = {
        "paths.datasets.sensor_selected": source_file,
        "paths.quality.sensor_dataset": output_file,
        "paths.quality.report": report_file,
    }

    def fake_get_path(key):
        return configured_paths[key]

    monkeypatch.setattr(quality, "get_path", fake_get_path)

    quality.main()

    assert output_file.is_file()
    assert report_file.is_file()

    result_df = pd.read_csv(output_file)

    assert len(result_df) == len(original_df)

    assert "sensor_1_is_missing" in result_df.columns
    assert "sensor_2_is_missing" in result_df.columns
    assert "missing_sensor_count" in result_df.columns
    assert "available_sensor_count" in result_df.columns

    assert result_df["sensor_1_is_missing"].tolist() == [0, 1, 1]
    assert result_df["missing_sensor_count"].tolist() == [0, 1, 1]

    report = json.loads(
        report_file.read_text(encoding="utf-8")
    )

    assert report["dataset"]["rows"] == 3
    assert report["global_quality"]["total_missing_values"] == 2

    # Le fichier source ne doit pas être modifié.
    source_after = pd.read_csv(source_file)

    pd.testing.assert_frame_equal(
        source_after,
        original_df,
    )


def test_quality_pipeline_rejects_invalid_timestamps(
    tmp_path,
    monkeypatch,
):
    source_file = tmp_path / "sensor_selected.csv"

    df = pd.DataFrame({
        "timestamp": ["invalid-date"],
        "sensor_1": [10.0],
        "machine_status": ["NORMAL"],
    })

    df.to_csv(source_file, index=False)

    configured_paths = {
        "paths.datasets.sensor_selected": source_file,
        "paths.quality.sensor_dataset": tmp_path / "output.csv",
        "paths.quality.report": tmp_path / "report.json",
    }

    monkeypatch.setattr(
        quality,
        "get_path",
        lambda key: configured_paths[key],
    )

    with pytest.raises(ValueError, match="Timestamps invalides"):
        quality.main()