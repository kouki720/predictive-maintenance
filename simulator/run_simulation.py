
import json
import shutil
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRE_SIMULATION_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "extracted"
    / "sensor_pre_simulation.csv"
)

SIMULATION_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "extracted"
    / "sensor_simulation.csv"
)

API_URL = "http://127.0.0.1:8000"


def prepare_dataset():

    if not PRE_SIMULATION_FILE.exists():
        raise FileNotFoundError(
            f"Dataset intermédiaire introuvable : "
            f"{PRE_SIMULATION_FILE}"
        )

    if PRE_SIMULATION_FILE.stat().st_size == 0:
        raise ValueError(
            "Le dataset intermédiaire est vide."
        )

    SIMULATION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Réinitialisation contrôlée depuis le dataset intermédiaire.
    # Le simulateur travaille ensuite sur sensor_simulation.csv.
    shutil.copy2(
        PRE_SIMULATION_FILE,
        SIMULATION_FILE
    )

    print("Dataset de simulation initialisé.")
    print(f"Source : {PRE_SIMULATION_FILE}")
    print(f"Destination : {SIMULATION_FILE}")


def call_simulation_api():

    health_url = f"{API_URL}/health"

    with urllib.request.urlopen(
        health_url,
        timeout=30
    ) as response:

        health = json.load(response)

    if health.get("status", "").lower() not in (
        "ok",
        "healthy"
    ):
        raise RuntimeError(
            "FastAPI simulator is not healthy."
        )

    request = urllib.request.Request(
        f"{API_URL}/api/simulation/run",
        data=b"",
        method="POST",
        headers={"Accept": "application/json"},
    )

    with urllib.request.urlopen(
        request,
        timeout=120
    ) as response:

        result = json.load(response)

    if result.get("status") != "success":
        raise RuntimeError(
            f"Simulation failed: {result}"
        )

    print("FastAPI simulation completed successfully.")


def validate_simulation_output():

    if not SIMULATION_FILE.exists():
        raise FileNotFoundError(
            "Le fichier de simulation n'a pas été créé."
        )

    if SIMULATION_FILE.stat().st_size == 0:
        raise ValueError(
            "Le fichier de simulation est vide."
        )

    print(f"Simulation output: {SIMULATION_FILE}")
    print(
        f"Output size: "
        f"{SIMULATION_FILE.stat().st_size:,} bytes"
    )


def main():

    print("=" * 60)
    print("FASTAPI SENSOR SIMULATION")
    print("=" * 60)

    prepare_dataset()

    call_simulation_api()

    validate_simulation_output()

    print("=" * 60)
    print("FASTAPI SENSOR SIMULATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
