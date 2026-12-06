
"""
Report Transformer - Simple Text Preprocessing
"""

import json
import logging
from pathlib import Path

from src.common.config_loader import get_config


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def get_paths():
    """Load input and output paths from params.yaml."""

    config = get_config()

    input_path = (
        PROJECT_ROOT
        / config["paths"]["fusion"]["report_text"]
    )

    output_path = (
        PROJECT_ROOT
        / config["paths"]["fusion"]["report_text"]
    ).with_name("report_text_preprocessed.json")

    return input_path, output_path


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_report(report):
    """Keep only useful report information."""

    metadata = report

    sections = metadata.get("sections", {})

    return {
        "report_id": metadata.get("report_id"),

        "period": metadata.get("period"),

        "issue_date": metadata.get("issue_date"),

        "issue_date_basis": metadata.get("issue_date_basis"),

        "availability_date": metadata.get("availability_date"),

        "availability_verified": metadata.get(
            "availability_verified",
            False,
        ),

        "equipment": metadata.get("equipment"),

        "full_text": metadata.get("document", {}).get(
            "full_text", ""
        ).strip(),

        "sections": {
            name: sections.get(name, "").strip()
            for name in [
                "header",
                "equipment",
                "operating_conditions",
                "technical_measurements",
                "technical_findings",
                "diagnosis",
                "recommendations",
            ]
        },
    }


def run_preprocessing():

    logger.info("=" * 60)
    logger.info("REPORT TRANSFORMER - PREPROCESSING")
    logger.info("=" * 60)

    input_path, output_path = get_paths()

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    reports = data.get("reports", [])

    if not isinstance(reports, list):
        raise ValueError("'reports' must be a list.")

    processed_reports = []
    empty_text_reports = []

    for report in reports:

        processed = preprocess_report(report)

        if not processed["full_text"]:
            empty_text_reports.append(
                processed["report_id"]
            )
            continue

        processed_reports.append(processed)

    output_data = {
        "project": data.get("project"),
        "total_reports": len(processed_reports),
        "reports": processed_reports,
        "empty_text_reports": empty_text_reports,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info("Reports received: %d", len(reports))
    logger.info("Reports processed: %d", len(processed_reports))
    logger.info("Reports with empty text: %d", len(empty_text_reports))
    logger.info("Output: %s", output_path)
    logger.info("PREPROCESSING COMPLETED")

    return output_data


if __name__ == "__main__":
    run_preprocessing()
