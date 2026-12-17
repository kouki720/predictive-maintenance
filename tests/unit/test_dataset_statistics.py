import numpy as np
import pandas as pd

from src.analytics import build_dataset_statistics as statistics_module


def test_dataset_statistics_calculate_dimensions_and_quality(tmp_path):
    dataset = pd.DataFrame({
        "timestamp": [
            "2026-04-01 00:00:00",
            "2026-04-01 00:01:00",
            "2026-04-01 00:02:00",
        ],
        "motor_speed": [100.0, np.nan, np.inf],
        "machine_status": ["NORMAL", "NORMAL", "BROKEN"],
    })

    dataset_path = tmp_path / "sensor.csv"
    dataset.to_csv(dataset_path, index=False)

    result = statistics_module.calculate_dataset_statistics(
        "sensor", dataset, dataset_path
    )

    assert result["rows"] == 3
    assert result["columns_count"] == 3
    assert result["missing_values_total"] == 1
    assert result["infinite_values"] == 1
    assert result["duplicate_rows"] == 0
    assert result["machine_status_distribution"]["NORMAL"] == 2
    assert result["machine_status_distribution"]["BROKEN"] == 1


def test_temporal_statistics_detects_gap_between_timestamps():
    dataset = pd.DataFrame({
        "timestamp": [
            "2026-04-01 00:00:00",
            "2026-04-01 00:01:00",
            "2026-04-01 00:05:00",
        ]
    })

    result = statistics_module.calculate_temporal_statistics(dataset)

    assert result["available"] is True
    assert result["valid_timestamps"] == 3
    assert result["invalid_timestamps"] == 0
    assert result["temporal_gap_count"] == 1
    assert result["temporal_gaps"][0]["gap_minutes"] == 4.0