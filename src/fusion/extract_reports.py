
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
OUTPUT_FILE = Path(get_path("paths.reports.reports_extracted"))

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
# TEXT EXTRACTION
# ============================================================

def extract_pdf_text(pdf_path):

    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDF")

    pages = []

    for number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        pages.append({
            "page": number,
            "text": text.strip()
        })

    full_text = "\n\n".join(
        page["text"] for page in pages
    )

    return {
        "page_count": len(reader.pages),
        "full_text": full_text
    }


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = text.replace("\xa0", " ")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# FIELD EXTRACTION
# ============================================================

def extract_field(pattern, text):

    match = re.search(
        pattern,
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    return match.group(1).strip() if match else None


# ============================================================
# DATE NORMALIZATION
# ============================================================

def normalize_date(value):

    if not value:
        return None

    value = value.strip()

    formats = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
    ]

    for fmt in formats:

        try:
            return datetime.strptime(
                value, fmt
            ).date().isoformat()

        except ValueError:
            continue

    return None


# ============================================================
# SECTION EXTRACTION
# ============================================================

def extract_sections(text):

    sections = {}
    current_section = None
    current_content = []

    pattern = re.compile(
        r"^\s*([1-7])\s*[.\-–)]\s*(.+?)\s*$"
    )

    for line in text.splitlines():

        match = pattern.match(line)

        if match:

            number = int(match.group(1))

            if current_section is not None:
                sections[current_section] = normalize_text(
                    "\n".join(current_content)
                )

            current_section = number
            current_content = []

        elif current_section is not None:
            current_content.append(line)

    if current_section is not None:
        sections[current_section] = normalize_text(
            "\n".join(current_content)
        )

    return {
        name: sections.get(number, "")
        for number, name in SECTION_NAMES.items()
    }


# ============================================================
# METADATA EXTRACTION
# ============================================================

def extract_metadata(text, filename):

    report_id = extract_field(
        r"Identifiant\s+du\s+rapport\s*:\s*(.+)",
        text
    )

    period_start_raw = extract_field(
        r"Période\s+analysée\s*:\s*du\s*"
        r"(\d{4}-\d{2}-\d{2})",
        text
    )

    period_end_raw = extract_field(
        r"Période\s+analysée\s*:\s*du\s*"
        r"\d{4}-\d{2}-\d{2}\s+au\s*"
        r"(\d{4}-\d{2}-\d{2})",
        text
    )

    service = extract_field(
        r"Service\s*:\s*(.+)",
        text
    )

    issue_date_raw = extract_field(
        r"Date\s+d['’]émission\s*:\s*(.+)",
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

    period_start = normalize_date(period_start_raw)
    period_end = normalize_date(period_end_raw)

    issue_date = normalize_date(issue_date_raw)

    issue_date_basis = "explicit" if issue_date else "unknown"

    if (
        issue_date is None
        and issue_date_raw
        and "fin de période analysée" in issue_date_raw.lower()
        and period_end
    ):
        issue_date = period_end
        issue_date_basis = "period_end_inferred"

    return {
        "report_id": report_id,
        "filename": filename,

        "period": {
            "start": period_start,
            "end": period_end
        },

        "service": service,

        "issue_date_raw": issue_date_raw,
        "issue_date": issue_date,
        "issue_date_basis": issue_date_basis,

        # Actual availability is not established by the PDF.
        "availability_date": None,
        "availability_verified": False,

        "equipment": {
            "designation": equipment_name,
            "type": equipment_type,
            "location": equipment_location
        }
    }


# ============================================================
# SEMANTIC TEXT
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

    for name in selected_sections:

        content = sections.get(name, "")

        if content:
            parts.append(
                f"{name.upper()}:\n{content}"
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

    semantic_text = prepare_semantic_text(
        sections
    )

    missing_sections = [
        name
        for name, content in sections.items()
        if not content
    ]

    warnings = []

    if not full_text:
        warnings.append("No extractable text")

    if not metadata["report_id"]:
        warnings.append("Missing report ID")

    if not metadata["period"]["start"]:
        warnings.append("Missing period start")

    if not metadata["period"]["end"]:
        warnings.append("Missing period end")

    if not metadata["issue_date"]:
        warnings.append("Unknown issue date")

    if missing_sections:
        warnings.append(
            "Missing sections: " + ", ".join(missing_sections)
        )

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
            f"Directory not found: {INPUT_DIR}"
        )

    # Dynamic discovery: no fixed number of reports.
    pdf_files = sorted(
        INPUT_DIR.glob("*.pdf"),
        key=lambda path: path.name.lower()
    )

    if not pdf_files:
        raise RuntimeError("No PDF files found.")

    print(f"PDF reports found: {len(pdf_files)}")

    reports = []
    errors = []

    for pdf_path in pdf_files:

        try:
            reports.append(
                process_report(pdf_path)
            )

        except Exception as error:

            errors.append({
                "filename": pdf_path.name,
                "error": str(error)
            })

            print(f"ERROR: {pdf_path.name}: {error}")

    # Detect duplicate report IDs.
    report_ids = [
        report["metadata"]["report_id"]
        for report in reports
        if report["metadata"]["report_id"]
    ]

    duplicate_ids = sorted({
        report_id
        for report_id in report_ids
        if report_ids.count(report_id) > 1
    })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "project": "predictive-maintenance",

        "extraction_date": datetime.now().isoformat(
            timespec="seconds"
        ),

        "summary": {
            "total_reports_found": len(pdf_files),
            "successfully_processed": len(reports),
            "processing_errors": len(errors),
            "duplicate_report_ids": duplicate_ids,

            "reports_with_issue_date": sum(
                bool(r["metadata"]["issue_date"])
                for r in reports
            ),

            "reports_with_inferred_issue_date": sum(
                r["metadata"]["issue_date_basis"]
                == "period_end_inferred"
                for r in reports
            ),

            "reports_with_unknown_issue_date": sum(
                r["metadata"]["issue_date_basis"] == "unknown"
                for r in reports
            )
        },

        "reports": reports,
        "processing_errors": errors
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
    print(f"Errors: {len(errors)}")
    print(f"Duplicate IDs: {duplicate_ids}")

    print(
        "Issue dates detected: "
        f"{result['summary']['reports_with_issue_date']}"
    )

    print(
        "Issue dates inferred: "
        f"{result['summary']['reports_with_inferred_issue_date']}"
    )

    print(
        "Issue dates unknown: "
        f"{result['summary']['reports_with_unknown_issue_date']}"
    )

    print(f"\nOutput: {OUTPUT_FILE}")
    print("\nExtraction completed.")


if __name__ == "__main__":
    main()
