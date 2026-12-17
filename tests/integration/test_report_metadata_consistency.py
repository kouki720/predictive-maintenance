
from src.metadata import create_report_metadata
from src.lineage import track_report_lineage


def test_report_identity_is_preserved_across_pipeline(
    tmp_path,
    monkeypatch
):
    reports_root = tmp_path / "reports"

    validation_dir = reports_root / "validation"
    metadata_dir = reports_root / "metadata"
    individual_dir = metadata_dir / "individual"
    lineage_dir = reports_root / "lineage"

    validation_file = validation_dir / "reports_validation.json"
    metadata_file = metadata_dir / "reports_metadata.json"
    lineage_file = lineage_dir / "reports_lineage.json"

    validation_dir.mkdir(parents=True)

    source_pdf = tmp_path / "report_001.pdf"
    source_pdf.write_bytes(b"synthetic-pdf-content")

    validation_result = {
        "file_name": "report_001.pdf",
        "file_path": str(source_pdf),
        "file_size_bytes": source_pdf.stat().st_size,
        "sha256": "a" * 64,
        "page_count": 1,
        "is_pdf": True,
        "is_readable": True,
        "is_encrypted": False,
        "has_extractable_text": True,
        "is_valid": True,
        "is_duplicate": False,
        "errors": [],
        "warnings": []
    }

    import json

    validation_file.write_text(
        json.dumps([validation_result]),
        encoding="utf-8"
    )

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
        metadata_file
    )

    metadata = create_report_metadata.create_report_metadata()

    assert len(metadata) == 1

    assert metadata[0]["file_name"] == validation_result["file_name"]
    assert metadata[0]["validation"]["is_valid"] is True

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
        metadata_file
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

    lineage = track_report_lineage.track_report_lineage()

    assert len(lineage) == 1

    assert lineage[0]["file_name"] == metadata[0]["file_name"]

    assert (
        lineage[0]["integrity"]["sha256"]
        == metadata[0]["file_information"]["sha256"]
    )

    assert lineage[0]["final_status"] == "valid"
