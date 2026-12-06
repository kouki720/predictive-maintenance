
import json
import re
from pathlib import Path
from datetime import datetime

from pypdf import PdfReader

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = Path(get_path("paths.reports.valid"))
OUTPUT_DIR = Path(get_path("paths.reports.extracted"))
OUTPUT_FILE = Path(get_path("paths.reports.reports_extracted"))

EXPECTED_REPORTS = 31

SECTION_NAMES = {
    1: "header",
    2: "equipment",
    3: "operating_conditions",
    4: "technical_measurements",
    5: "technical_findings",
    6: "diagnosis",
    7: "recommendations",
}


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(pdf_path):
    """Extract text from every page of a PDF."""

    reader = PdfReader(str(pdf_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        pages.append({
            "page": page_number,
            "text": page_text.strip()
        })

    full_text = "\n\n".join(
        page["text"] for page in pages
    )

    return {
        "page_count": len(reader.pages),
        "pages": pages,
        "full_text": full_text.strip()
    }


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """Normalize whitespace without changing the original wording."""

    text = text.replace("\xa0", " ")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# SECTION EXTRACTION
# ============================================================

def extract_sections(text):
    """
    Split the report into its seven numbered sections.
    The original section wording is preserved.
    """

    lines = text.splitlines()

    sections = {}
    current_section = None
    current_content = []

    heading_pattern = re.compile(
        r"^\s*([1-7])\s*[\.\-–)]\s*(.+?)\s*$"
    )

    for line in lines:

        match = heading_pattern.match(line)

        if match:

            if current_section is not None:
                sections[current_section] = normalize_text(
                    "\n".join(current_content)
                )

            section_number = int(match.group(1))

            current_section = section_number
            current_content = []

        elif current_section is not None:
            current_content.append(line)

    if current_section is not None:
        sections[current_section] = normalize_text(
            "\n".join(current_content)
        )

    result = {}

    for number, name in SECTION_NAMES.items():
        result[name] = sections.get(number, "")

    return result


# ============================================================
# METADATA EXTRACTION
# ============================================================

def extract_field(pattern, text):
    """Extract the first matching field."""

    match = re.search(
        pattern,
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    return match.group(1).strip() if match else None


def extract_metadata(text, filename):

    report_id = extract_field(
        r"Identifiant du rapport\s*:\s*(.+)",
        text
    )

    period_start = extract_field(
        r"Période analysée\s*:\s*du\s*"
        r"(\d{4}-\d{2}-\d{2})",
        text
    )

    period_end = extract_field(
        r"Période analysée\s*:\s*du\s*"
        r"\d{4}-\d{2}-\d{2}\s+au\s*"
        r"(\d{4}-\d{2}-\d{2})",
        text
    )

    service = extract_field(
        r"Service\s*:\s*(.+)",
        text
    )

    issue_date = extract_field(
        r"Date d'émission\s*:\s*(.+)",
        text
    )

    equipment_name = extract_field(
        r"Désignation\s*:\s*(.+)",
        text
    )

    equipment_type = extract_field(
        r"Type\s*:\s*(.+)",
        text
    )

    equipment_location = extract_field(
        r"Localisation\s*:\s*(.+)",
        text
    )

    return {
        "report_id": report_id,
        "filename": filename,

        "period": {
            "start": period_start,
            "end": period_end
        },

        "service": service,
        "issue_date": issue_date,

        "equipment": {
            "designation": equipment_name,
            "type": equipment_type,
            "location": equipment_location
        }
    }


# ============================================================
# SEMANTIC TEXT PREPARATION
# ============================================================

def prepare_semantic_text(sections):

    selected_sections = [
        "operating_conditions",
        "technical_measurements",
        "technical_findings",
        "diagnosis",
        "recommendations"
    ]

    parts = []

    for section_name in selected_sections:

        content = sections.get(section_name, "")

        if content:
            parts.append(
                f"{section_name.upper()}:\n{content}"
            )

    return "\n\n".join(parts)


# ============================================================
# REPORT PROCESSING
# ============================================================

def process_report(pdf_path):

    print(f"Processing: {pdf_path.name}")

    extracted = extract_pdf_text(pdf_path)

    full_text = normalize_text(
        extracted["full_text"]
    )

    sections = extract_sections(full_text)

    metadata = extract_metadata(
        full_text,
        pdf_path.name
    )

    missing_sections = [
        name
        for name, content in sections.items()
        if not content
    ]

    semantic_text = prepare_semantic_text(
        sections
    )

    warnings = []

    if not full_text:
        warnings.append("No extractable text")

    if missing_sections:
        warnings.append(
            "Missing sections: " +
            ", ".join(missing_sections)
        )

    if not metadata["report_id"]:
        warnings.append("Missing report identifier")

    if not metadata["period"]["start"]:
        warnings.append("Missing period start")

    if not metadata["period"]["end"]:
        warnings.append("Missing period end")

    return {
        "metadata": metadata,

        "document": {
            "page_count": extracted["page_count"],
            "character_count": len(full_text),
            "full_text": full_text
        },

        "sections": sections,

        "semantic_text": semantic_text,

        "quality": {
            "is_text_extractable": bool(full_text),
            "missing_sections": missing_sections,
            "warnings": warnings
        }
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("TECHNICAL REPORT EXTRACTION")
    print("=" * 60)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Reports directory not found: {INPUT_DIR}"
        )

    pdf_files = sorted(
        INPUT_DIR.glob("*.pdf"),
        key=lambda path: path.name.lower()
    )

    if not pdf_files:
        raise RuntimeError(
            "No PDF reports found in the input directory."
        )

    print(f"PDF reports found: {len(pdf_files)}")

    if len(pdf_files) != EXPECTED_REPORTS:
        print(
            f"WARNING: Expected {EXPECTED_REPORTS} reports, "
            f"found {len(pdf_files)}."
        )

    reports = []
    processing_errors = []

    for pdf_path in pdf_files:

        try:
            report = process_report(pdf_path)
            reports.append(report)

        except Exception as error:

            processing_errors.append({
                "filename": pdf_path.name,
                "error": str(error)
            })

            print(f"ERROR: {pdf_path.name}: {error}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "project": "predictive-maintenance",
        "extraction_date": datetime.now().isoformat(
            timespec="seconds"
        ),

        "summary": {
            "expected_reports": EXPECTED_REPORTS,
            "total_reports_found": len(pdf_files),
            "successfully_processed": len(reports),
            "processing_errors": len(processing_errors)
        },

        "reports": reports,

        "processing_errors": processing_errors
    }

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)

    print(f"Found: {len(pdf_files)}")
    print(f"Processed: {len(reports)}")
    print(f"Errors: {len(processing_errors)}")

    print(f"\nOutput: {OUTPUT_FILE}")

    print("\nSECTION VALIDATION")

    for report in reports:

        missing = report["quality"]["missing_sections"]

        if missing:
            print(
                f"{report['metadata']['filename']}: "
                f"Missing {missing}"
            )

    print("\nExtraction completed.")


if __name__ == "__main__":
    main()
