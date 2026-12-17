
import json
from datetime import datetime


def validate_report_sensor_consistency(sensor_metadata, reports):
    sensors = sensor_metadata.get("sensors", [])

    sensor_ids = {
        str(sensor.get("id"))
        for sensor in sensors
        if sensor.get("id") is not None
    }

    results = []

    for report in reports:
        equipment_id = report.get("equipment_id")

        if equipment_id is None:
            results.append({
                "file_name": report.get("file_name"),
                "consistent": False,
                "reason": "Missing equipment_id"
            })
            continue

        results.append({
            "file_name": report.get("file_name"),
            "consistent": str(equipment_id) in sensor_ids,
            "reason": (
                None if str(equipment_id) in sensor_ids
                else "Unknown equipment_id"
            )
        })

    return results


def test_matching_equipment():
    metadata = {
        "sensors": [
            {"id": "PUMP-001", "name": "Temperature"}
        ]
    }

    reports = [
        {"file_name": "report1.pdf", "equipment_id": "PUMP-001"}
    ]

    results = validate_report_sensor_consistency(
        metadata, reports
    )

    assert results[0]["consistent"] is True


def test_unknown_equipment_is_detected():
    metadata = {
        "sensors": [
            {"id": "PUMP-001", "name": "Temperature"}
        ]
    }

    reports = [
        {"file_name": "report2.pdf", "equipment_id": "PUMP-999"}
    ]

    results = validate_report_sensor_consistency(
        metadata, reports
    )

    assert results[0]["consistent"] is False


def test_missing_equipment_id_is_detected():
    metadata = {"sensors": [{"id": "PUMP-001"}]}
    reports = [{"file_name": "report3.pdf"}]

    results = validate_report_sensor_consistency(
        metadata, reports
    )

    assert results[0]["consistent"] is False


def test_empty_sensor_metadata():
    results = validate_report_sensor_consistency(
        {"sensors": []},
        [{"file_name": "report.pdf", "equipment_id": "PUMP-001"}]
    )

    assert results[0]["consistent"] is False
