
import json
import subprocess
import time

from pathlib import Path
from datetime import datetime, timezone

from prefect import flow, task, get_run_logger
from prefect.artifacts import create_markdown_artifact


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

STATISTICS_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "reports"
    / "statistics"
    / "dataset_statistics.json"
)


# ============================================================
# TASK 1 - EXECUTE DVC PIPELINE
# ============================================================

@task(
    name="Execute DVC Pipeline",
    retries=0,
    log_prints=True,
)
def run_dvc_pipeline():

    logger = get_run_logger()

    logger.info("Starting DVC pipeline...")

    start_time = time.perf_counter()

    result = subprocess.run(
        ["dvc", "repro"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    duration = time.perf_counter() - start_time

    logger.info(result.stdout)

    if result.stderr:
        logger.warning(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"DVC pipeline failed with exit code {result.returncode}"
        )

    logger.info(
        f"DVC pipeline completed in {duration:.2f} seconds."
    )

    return {
        "status": "SUCCESS",
        "duration_seconds": round(duration, 2),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================
# TASK 2 - LOAD DATASET STATISTICS
# ============================================================

@task(
    name="Load Dataset Statistics",
    log_prints=True,
)
def load_dataset_statistics():

    logger = get_run_logger()

    if not STATISTICS_FILE.exists():
        raise FileNotFoundError(
            f"Statistics file not found: {STATISTICS_FILE}"
        )

    with STATISTICS_FILE.open("r", encoding="utf-8") as file:
        statistics = json.load(file)

    logger.info("Dataset statistics loaded successfully.")

    return statistics


# ============================================================
# TASK 3 - BUILD PIPELINE METRICS
# ============================================================

@task(
    name="Build Pipeline Metrics",
    log_prints=True,
)
def build_pipeline_metrics(pipeline_result, statistics):

    datasets = statistics.get("datasets", {})
    pdf_reports = statistics.get("pdf_reports", {})

    sensor_data = datasets.get("sensor", {})

    metrics = {
        "pipeline_status": pipeline_result["status"],
        "execution_duration_seconds": pipeline_result["duration_seconds"],
        "datasets_count": len(datasets),
        "sensor_rows": sensor_data.get("rows", 0),
        "sensor_columns": sensor_data.get("columns_count", 0),
        "missing_values": sensor_data.get("missing_values_total", 0),
        "missing_percentage": sensor_data.get("missing_values_percentage", 0),
        "duplicate_rows": sensor_data.get("duplicate_rows", 0),
        "infinite_values": sensor_data.get("infinite_values", 0),
        "total_pdf_reports": pdf_reports.get("total_pdfs", 0),
    }

    return metrics


# ============================================================
# TASK 4 - PUBLISH PIPELINE ARTIFACT
# ============================================================

@task(
    name="Publish Pipeline Monitoring",
    log_prints=True,
)
def publish_pipeline_monitoring(metrics):

    markdown = f"""
# Pipeline Monitoring

## Execution

| Metric | Value |
|---|---:|
| Status | {metrics['pipeline_status']} |
| Execution duration | {metrics['execution_duration_seconds']} seconds |
| Datasets analyzed | {metrics['datasets_count']} |

## Source Dataset

| Metric | Value |
|---|---:|
| Rows | {metrics['sensor_rows']:,} |
| Columns | {metrics['sensor_columns']} |
| Missing values | {metrics['missing_values']:,} |
| Missing percentage | {metrics['missing_percentage']}% |
| Duplicate rows | {metrics['duplicate_rows']} |
| Infinite values | {metrics['infinite_values']} |

## PDF Reports

Total PDF reports: **{metrics['total_pdf_reports']}**
"""

    create_markdown_artifact(
        key="pipeline-monitoring",
        markdown=markdown,
        description="Pipeline execution and monitoring metrics",
    )

    return True


# ============================================================
# TASK 5 - PUBLISH DATA QUALITY ARTIFACT
# ============================================================

@task(
    name="Publish Data Quality Report",
    log_prints=True,
)
def publish_data_quality(statistics):

    datasets = statistics.get("datasets", {})
    status_analysis = statistics.get("sensor_status_analysis", {})
    pdf_reports = statistics.get("pdf_reports", {})

    markdown = """
# Predictive Maintenance - Data Quality Report

## Dataset Overview

| Dataset | Available | Rows | Columns | Missing values | Missing (%) |
|---|---|---:|---:|---:|---:|
"""

    for name, dataset in datasets.items():

        if not isinstance(dataset, dict):
            continue

        markdown += (
            f"| {name} "
            f"| {dataset.get('available', False)} "
            f"| {dataset.get('rows', 'N/A')} "
            f"| {dataset.get('columns_count', 'N/A')} "
            f"| {dataset.get('missing_values_total', 'N/A')} "
            f"| {dataset.get('missing_values_percentage', 'N/A')}% |\n"
        )

    markdown += """
## Machine Status Distribution

"""

    sensor_dataset = datasets.get("sensor", {})

    distribution = sensor_dataset.get(
        "machine_status_distribution", {}
    )

    if distribution:

        markdown += "| Status | Records |\n|---|---:|\n"

        for status, count in distribution.items():
            markdown += f"| {status} | {count:,} |\n"

    else:
        markdown += "No machine status distribution available.\n"

    markdown += """
## Sensor Status Analysis

"""

    if status_analysis.get("available"):

        markdown += (
            f"Analysis method: **{status_analysis.get('method', 'N/A')}**\n\n"
        )

        for sensor_name, sensor_info in status_analysis.get(
            "sensors", {}
        ).items():

            markdown += f"### {sensor_name}\n\n"

            missing = sensor_info.get("missing_by_status", {})

            if missing:

                markdown += "| Machine status | Missing values | Missing (%) |\n"
                markdown += "|---|---:|---:|\n"

                for status, values in missing.items():

                    markdown += (
                        f"| {status} "
                        f"| {values.get('missing_values', 0):,} "
                        f"| {values.get('missing_percentage', 0)}% |\n"
                    )

            markdown += "\n"

    else:
        markdown += "Sensor status analysis is unavailable.\n"

    markdown += """
## PDF Reports

| Category | Count |
|---|---:|
"""

    for category, details in pdf_reports.get("by_category", {}).items():

        markdown += (
            f"| {category} | {details.get('count', 0)} |\n"
        )

    markdown += (
        f"\n**Total PDF reports: {pdf_reports.get('total_pdfs', 0)}**\n"
    )

    markdown += """
## Interpretation Notes

- Outlier candidates are statistical indicators, not confirmed faults.
- Associations with machine status do not establish causality.
- This report reads existing statistics without modifying source datasets.
"""

    create_markdown_artifact(
        key="data-quality-report",
        markdown=markdown,
        description="Dataset quality and predictive maintenance statistics",
    )

    return True


# ============================================================
# MAIN PREFECT FLOW
# ============================================================

@flow(
    name="Predictive Maintenance Pipeline",
    log_prints=True,
)
def predictive_maintenance_flow():

    logger = get_run_logger()

    logger.info("Starting Predictive Maintenance orchestration.")

    # 1. Execute existing DVC pipeline
    pipeline_result = run_dvc_pipeline()

    # 2. Load generated statistics
    statistics = load_dataset_statistics()

    # 3. Build monitoring metrics
    metrics = build_pipeline_metrics(
        pipeline_result,
        statistics,
    )

    # 4. Publish monitoring artifact
    publish_pipeline_monitoring(metrics)

    # 5. Publish business statistics
    publish_data_quality(statistics)

    logger.info("All Prefect tasks completed successfully.")

    return metrics


if __name__ == "__main__":
    predictive_maintenance_flow()
