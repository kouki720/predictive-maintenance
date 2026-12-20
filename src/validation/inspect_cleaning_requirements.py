
import json
from pathlib import Path

from src.common.config_loader import get_path


STATISTICS_FILE = get_path("paths.metadata.statistics")
VALIDATION_FILE = get_path("paths.reports.validation_report")


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    statistics = load_json(STATISTICS_FILE)
    validation = load_json(VALIDATION_FILE)

    print("\n========== DATASET SUMMARY ==========")
    print("Rows:", statistics.get("number_of_rows"))
    print("Sensors:", statistics.get("number_of_sensors"))

    print("\n========== MISSING VALUES ==========")

    sensors = statistics.get("sensors", {})

    for sensor, data in sensors.items():
        distribution = data.get("distribution", {})
        missing = distribution.get("missing_count", 0)
        percentage = distribution.get("missing_percentage", 0)

        print(f"{sensor}: {missing} ({percentage}%)")

    print("\n========== TEMPORAL INFORMATION ==========")

    temporal = statistics.get("temporal_information", {})

    for key, value in temporal.items():
        print(f"{key}: {value}")

    print("\n========== VALIDATION SUMMARY ==========")

    for key, value in validation.items():
        if isinstance(value, (dict, list)):
            print(f"\n{key}:")
            print(json.dumps(value, indent=2, ensure_ascii=False))
        else:
            print(f"{key}: {value}")

    print("\n========== END ==========")


if __name__ == "__main__":
    main()
