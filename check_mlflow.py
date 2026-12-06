import mlflow
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
db_path = PROJECT_ROOT / "mlflow.db"

uri = f"sqlite:///{db_path.as_posix()}"

mlflow.set_tracking_uri(uri)

print("Database:", db_path)
print("Database exists:", db_path.exists())

experiments = mlflow.search_experiments()

for experiment in experiments:
    print("\nExperiment:", experiment.name)
    print("Experiment ID:", experiment.experiment_id)

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    print("Number of runs:", len(runs))

    if not runs.empty:
        columns = [
            "tags.mlflow.runName",
            "status",
            "metrics.best_validation_pr_auc"
        ]

        available = [
            col for col in columns
            if col in runs.columns
        ]

        print(runs[available].to_string(index=False))