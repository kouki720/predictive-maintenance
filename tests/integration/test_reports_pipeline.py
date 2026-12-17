
import json

from pypdf import PdfWriter

from src.validation import validate_reports
from src.metadata import create_report_metadata
from src.lineage import track_report_lineage


def test_complete_reports_pipeline(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    reports_root = tmp_path / "reports"

    validation_dir = reports_root / "validation"
    validation_file = validation_dir / "reports_validation.json"

    metadata_dir = reports_root / "metadata"
    individual_dir = metadata_dir / "individual"
    global_metadata_file = metadata_dir / "reports_metadata.json"

    lineage_dir = reports_root / "lineage"
    lineage_file = lineage_dir / "reports_lineage.json"

    staging.mkdir(parents=True)

    # Create a temporary PDF.
    pdf_path = staging / "report_test.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)

    with pdf_path.open("wb") as file:
        writer.write(file)

    # Configure report validation.
    monkeypatch.setattr(
        validate_reports,
        "STAGING_DIR",
        staging
    )
    monkeypatch.setattr(
        validate_reports,
        "VALIDATION_DIR",
        validation_dir
    )
    monkeypatch.setattr(
        validate_reports,
        "VALIDATION_FILE",
        validation_file
    )

    # Step 1: Validate reports.
    results = validate_reports.validate_reports()

    assert len(results) == 1
    assert results[0]["file_name"] == "report_test.pdf"
    assert results[0]["is_valid"] is True

    # Step 2: Save validation results.
    validate_reports.save_validation_results(results)

    assert validation_file.exists()

    # Configure metadata generation.
    monkeypatch.setattr(
        create_report_metadata,
        "REPORTS_DIR",
        reports_root
    )
    monkeypatch.setattr(
        create_report_metadata,
        "VALIDATION_FILE",
        validation_file
    )
    monkeypatch.setattr(
        create_report_metadata,
        "METADATA_DIR",
        metadata_dir
    )
    monkeypatch.setattr(
        create_report_metadata,
        "INDIVIDUAL_METADATA_DIR",
        individual_dir
    )
    monkeypatch.setattr(
        create_report_metadata,
        "GLOBAL_METADATA_FILE",
        global_metadata_file
    )

    # Step 3: Generate report metadata.
    metadata = create_report_metadata.create_report_metadata()

    assert len(metadata) == 1
    assert metadata[0]["file_name"] == "report_test.pdf"
    assert metadata[0]["validation"]["is_valid"] is True
    assert metadata[0]["file_information"]["sha256"]

    assert global_metadata_file.exists()
    assert (individual_dir / "report_test.json").exists()

    # Configure lineage generation.
    monkeypatch.setattr(
        track_report_lineage,
        "REPORTS_DIR",
        reports_root
    )
    monkeypatch.setattr(
        track_report_lineage,
        "VALIDATION_FILE",
        validation_file
    )
    monkeypatch.setattr(
        track_report_lineage,
        "GLOBAL_METADATA_FILE",
        global_metadata_file
    )
    monkeypatch.setattr(
        track_report_lineage,
        "LINEAGE_DIR",
        lineage_dir
    )
    monkeypatch.setattr(
        track_report_lineage,
        "LINEAGE_FILE",
        lineage_file
    )

    # Step 4: Generate lineage.
    lineage = track_report_lineage.track_report_lineage()

    assert len(lineage) == 1
    assert lineage[0]["file_name"] == "report_test.pdf"
    assert lineage[0]["final_status"] == "valid"
    assert lineage[0]["processing_history"][3]["status"] == "completed"

    track_report_lineage.save_lineage(lineage)

    assert lineage_file.exists()

    with lineage_file.open("r", encoding="utf-8") as file:
        saved_lineage = json.load(file)

    assert saved_lineage["total_reports"] == 1
    assert saved_lineage["reports"][0]["file_name"] == "report_test.pdf"
