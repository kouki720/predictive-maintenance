
"""
Report Transformer - Document Extraction
==========================================

Loads extracted maintenance reports, validates their structure,
normalizes their content and creates a clean JSON corpus.

Input:
    datasets/reports/extracted/reports_extracted.json

Output:
    datasets/fusion/report_text.json
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

REQUIRED_SECTIONS = [
    "header",
    "equipment",
    "operating_conditions",
    "technical_measurements",
    "technical_findings",
    "diagnosis",
    "recommendations",
]


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION LOADER
# ============================================================

def load_project_config() -> dict:
    """
    Load project configuration through the existing config loader.
    """

    try:
        from src.common.config_loader import get_config

        config = get_config()

        if not isinstance(config, dict):
            raise TypeError(
                "get_config() must return a dictionary."
            )

        return config

    except Exception as exc:
        raise RuntimeError(
            f"Unable to load project configuration: {exc}"
        ) from exc


def get_nested_value(
    config: dict,
    keys: list[str],
) -> Any:
    """
    Retrieve a nested configuration value.
    """

    current = config

    for key in keys:
        if not isinstance(current, dict) or key not in current:
            raise KeyError(
                f"Missing configuration key: {'.'.join(keys)}"
            )

        current = current[key]

    return current


def resolve_project_path(value: str) -> Path:
    """
    Resolve a configured path relative to the project root.
    """

    path = Path(value)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


def get_pipeline_paths() -> tuple[Path, Path]:
    """
    Resolve extraction input and output paths from params.yaml.
    """

    config = load_project_config()

    input_path = get_nested_value(
    config,
    ["paths", "reports", "reports_extracted"],
    )

    output_path = get_nested_value(
        config,
        ["paths", "fusion", "report_text"],
    )

    return (
        resolve_project_path(input_path),
        resolve_project_path(output_path),
    )


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path: Path) -> dict:
    """
    Load a JSON file and validate its root structure.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON file: {path} | {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise TypeError(
            "The JSON root must be a dictionary."
        )

    return data


def save_json(data: dict, path: Path) -> None:
    """
    Save normalized corpus as UTF-8 JSON.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info("Output saved: %s", path)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value: Any) -> str:
    """
    Normalize text without changing its semantic content.
    """

    if not isinstance(value, str):
        return ""

    lines = [
        line.strip()
        for line in value.replace("\r\n", "\n").replace(
            "\r", "\n"
        ).split("\n")
    ]

    # Remove consecutive empty lines.
    normalized_lines = []
    previous_empty = False

    for line in lines:
        is_empty = not line

        if is_empty and previous_empty:
            continue

        normalized_lines.append(line)
        previous_empty = is_empty

    return "\n".join(normalized_lines).strip()


# ============================================================
# REPORT VALIDATION
# ============================================================

def validate_report(report: Any, index: int) -> list[str]:
    """
    Validate one report and return its validation errors.
    """

    errors = []

    if not isinstance(report, dict):
        return ["Report must be a dictionary."]

    metadata = report.get("metadata")
    document = report.get("document")
    sections = report.get("sections")

    if not isinstance(metadata, dict):
        errors.append("Missing or invalid metadata.")
    else:
        if not metadata.get("report_id"):
            errors.append("Missing report_id.")

        if not metadata.get("period"):
            errors.append("Missing reporting period.")

    if not isinstance(document, dict):
        errors.append("Missing or invalid document.")
    elif not isinstance(document.get("full_text"), str):
        errors.append("Missing document.full_text.")

    if not isinstance(sections, dict):
        errors.append("Missing or invalid sections.")
    else:
        for section in REQUIRED_SECTIONS:
            if not isinstance(sections.get(section), str):
                errors.append(
                    f"Missing or invalid section: {section}"
                )

    return errors


# ============================================================
# REPORT NORMALIZATION
# ============================================================

def normalize_report(report: dict) -> dict:
    """
    Convert one extracted report into a normalized record.

    Original metadata and section information are preserved.
    """

    metadata = report["metadata"]
    document = report["document"]
    sections = report["sections"]

    normalized_sections = {
        section: normalize_text(sections.get(section, ""))
        for section in REQUIRED_SECTIONS
    }

    full_text = normalize_text(
        document.get("full_text", "")
    )

    report_id = str(metadata["report_id"]).strip()

    period = metadata.get("period") or {}

    return {
        "report_id": report_id,

        "filename": metadata.get("filename"),

        "period": {
            "start": period.get("start"),
            "end": period.get("end"),
        },

        "issue_date": metadata.get("issue_date"),

        "issue_date_raw": metadata.get("issue_date_raw"),

        "issue_date_basis": metadata.get(
            "issue_date_basis"
        ),

        "availability_date": metadata.get(
            "availability_date"
        ),

        "availability_verified": bool(
            metadata.get("availability_verified", False)
        ),

        "service": metadata.get("service"),

        "equipment": metadata.get("equipment"),

        "document": {
            "page_count": document.get("page_count"),
            "character_count": len(full_text),
            "full_text": full_text,
        },

        "sections": normalized_sections,

        "quality": {
            "has_full_text": bool(full_text),
            "empty_sections": [
                name
                for name, content in normalized_sections.items()
                if not content
            ],
            "all_sections_present": all(
                bool(content)
                for content in normalized_sections.values()
            ),
        },
    }


# ============================================================
# CORPUS EXTRACTION
# ============================================================

def extract_reports(input_path: Path) -> dict:
    """
    Load, validate and normalize all reports.
    """

    logger.info("Loading extracted reports...")

    source_data = load_json(input_path)

    reports = source_data.get("reports")

    if not isinstance(reports, list):
        raise TypeError(
            "The 'reports' field must be a list."
        )

    logger.info("Reports found: %d", len(reports))

    normalized_reports = []
    validation_errors = []
    seen_ids = set()

    for index, report in enumerate(reports):

        errors = validate_report(report, index)

        if errors:
            validation_errors.append({
                "index": index,
                "errors": errors,
            })

            logger.warning(
                "Invalid report at index %d: %s",
                index,
                errors,
            )

            continue

        normalized = normalize_report(report)

        report_id = normalized["report_id"]

        if report_id in seen_ids:
            validation_errors.append({
                "index": index,
                "report_id": report_id,
                "errors": ["Duplicate report_id."],
            })

            logger.warning(
                "Duplicate report skipped: %s",
                report_id,
            )

            continue

        seen_ids.add(report_id)
        normalized_reports.append(normalized)

    # Sort chronologically using the reporting period start.
    normalized_reports.sort(
        key=lambda item: (
            item["period"]["start"] or "",
            item["report_id"],
        )
    )

    return {
        "project": source_data.get(
            "project",
            "predictive-maintenance",
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "source_file": str(input_path.relative_to(
            PROJECT_ROOT
        )),

        "summary": {
            "total_reports_found": len(reports),
            "successfully_extracted": len(normalized_reports),
            "rejected_reports": len(validation_errors),
            "duplicate_reports": sum(
                "Duplicate report_id." in error["errors"]
                for error in validation_errors
            ),
            "reports_with_verified_availability": sum(
                item["availability_verified"]
                for item in normalized_reports
            ),
            "reports_with_unverified_availability": sum(
                not item["availability_verified"]
                for item in normalized_reports
            ),
        },

        "validation_errors": validation_errors,

        "reports": normalized_reports,
    }


# ============================================================
# PIPELINE
# ============================================================

def run_extraction() -> dict:
    """
    Execute the complete report extraction pipeline.
    """

    logger.info("=" * 60)
    logger.info("REPORT TRANSFORMER - EXTRACTION")
    logger.info("=" * 60)

    input_path, output_path = get_pipeline_paths()

    logger.info("Input: %s", input_path)
    logger.info("Output: %s", output_path)

    corpus = extract_reports(input_path)

    save_json(corpus, output_path)

    summary = corpus["summary"]

    logger.info("=" * 60)
    logger.info("EXTRACTION SUMMARY")
    logger.info("=" * 60)

    for key, value in summary.items():
        logger.info("%s: %s", key, value)

    logger.info(
        "Validation errors: %d",
        len(corpus["validation_errors"]),
    )

    logger.info("EXTRACTION COMPLETED")

    return corpus


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_extraction()
