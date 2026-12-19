
"""
FUSION V2 - EXTRACTION TEXTUELLE DES RAPPORTS PDF

Objectifs :
- Extraire le texte intégral de chaque PDF.
- Identifier les métadonnées principales.
- Séparer le contenu en sept sections textuelles.
- Ne pas extraire les statistiques numériques.
- Ne pas extraire les comptes NORMAL / RECOVERING / BROKEN.
- Conserver les nombres uniquement dans le texte original.
"""

import json
import re
from datetime import datetime
from pathlib import Path

from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PDF_DIR = PROJECT_ROOT / "datasets" / "reports" / "valid"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
)

OUTPUT_FILE = OUTPUT_DIR / "reports_structured.json"


EXPECTED_SECTIONS = {
    "header": [
        "EN-TÊTE DU RAPPORT",
        "ENTETE DU RAPPORT",
    ],
    "equipment": [
        "IDENTIFICATION DE L'ÉQUIPEMENT",
        "IDENTIFICATION DE L'EQUIPEMENT",
    ],
    "operating_conditions": [
        "CONDITIONS DE FONCTIONNEMENT",
    ],
    "technical_measurements": [
        "RELEVÉS ET MESURES TECHNIQUES",
        "RELEVES ET MESURES TECHNIQUES",
    ],
    "technical_findings": [
        "CONSTATATIONS TECHNIQUES",
    ],
    "diagnosis": [
        "DIAGNOSTIC ET ÉVALUATION TECHNIQUE",
        "DIAGNOSTIC ET EVALUATION TECHNIQUE",
    ],
    "recommendations": [
        "ACTIONS ET RECOMMANDATIONS",
    ],
}


def normalize_heading(text):
    """Normalise les titres pour faciliter leur détection."""

    text = text.upper()
    text = text.replace("’", "'")
    text = text.replace("É", "E")
    text = re.sub(r"\s+", " ", text)

    return text.strip(" \t\r\n:-—")


def extract_pdf_text(pdf_path):
    """Extrait le texte de toutes les pages du PDF."""

    reader = PdfReader(str(pdf_path))

    pages = []

    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return "\n".join(pages), len(reader.pages)


def find_section_positions(full_text):
    """Identifie les positions des sept titres."""

    lines = full_text.splitlines()

    normalized_titles = []

    for key, variants in EXPECTED_SECTIONS.items():
        for variant in variants:
            normalized_titles.append(
                (key, normalize_heading(variant))
            )

    positions = []
    detected_keys = set()

    for line_index, line in enumerate(lines):

        candidate = re.sub(
            r"^\s*\d+\s*[\.\):-]?\s*",
            "",
            line
        )

        candidate = normalize_heading(candidate)

        for key, title in normalized_titles:

            if candidate == title or candidate.startswith(title + " "):

                if key not in detected_keys:
                    positions.append((line_index, key))
                    detected_keys.add(key)

                break

    positions.sort(key=lambda item: item[0])

    return positions, lines


def split_sections(full_text):
    """
    Sépare le rapport en sections textuelles.

    Aucun calcul ou parsing statistique n'est effectué.
    """

    positions, lines = find_section_positions(full_text)

    sections = {
        key: ""
        for key in EXPECTED_SECTIONS
    }

    detected_sections = []

    for index, (start_line, section_key) in enumerate(positions):

        if index + 1 < len(positions):
            end_line = positions[index + 1][0]
        else:
            end_line = len(lines)

        section_text = "\n".join(
            lines[start_line:end_line]
        ).strip()

        sections[section_key] = section_text

        detected_sections.append(section_key)

    return sections, detected_sections


def extract_field(pattern, text):
    """Extrait un champ textuel simple."""

    match = re.search(
        pattern,
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    return match.group(1).strip() if match else None


def extract_metadata(full_text, filename, pdf_path, page_count):

    report_id = extract_field(
        r"Identifiant\s+du\s+rapport\s*:\s*([^\r\n]+)",
        full_text
    )

    start_date = extract_field(
        r"Période\s+analysée\s*:\s*du\s*(\d{4}-\d{2}-\d{2})",
        full_text
    )

    end_date = extract_field(
        r"Période\s+analysée\s*:.*?\bau\s*(\d{4}-\d{2}-\d{2})",
        full_text
    )

    service = extract_field(
        r"Service\s*:\s*([^\r\n]+)",
        full_text
    )

    issue_date_raw = extract_field(
        r"Date\s+d['’]émission\s*:\s*([^\r\n]+)",
        full_text
    )

    designation = extract_field(
        r"Désignation\s*:\s*([^\r\n]+)",
        full_text
    )

    equipment_type = extract_field(
        r"Type\s*:\s*([^\r\n]+)",
        full_text
    )

    location = extract_field(
        r"Localisation\s*:\s*([^\r\n]+)",
        full_text
    )

    issue_date = None
    issue_date_basis = None

    if issue_date_raw:

        date_match = re.search(
            r"\d{4}-\d{2}-\d{2}",
            issue_date_raw
        )

        if date_match:
            issue_date = date_match.group(0)
            issue_date_basis = "explicit"

        elif (
            "fin de période" in issue_date_raw.lower()
            and end_date
        ):
            issue_date = end_date
            issue_date_basis = "period_end_inferred"

    return {
        "report_id": report_id,
        "filename": filename,
        "pdf_path": str(pdf_path.relative_to(PROJECT_ROOT)),
        "page_count": page_count,

        "period": {
            "start": start_date,
            "end": end_date,
        },

        "service": service,

        "issue_date_raw": issue_date_raw,
        "issue_date": issue_date,
        "issue_date_basis": issue_date_basis,

        # Ne pas supposer que le rapport était disponible
        # à la date de fin de sa période.
        "availability_date": None,
        "availability_verified": False,

        "equipment": {
            "designation": designation,
            "type": equipment_type,
            "location": location,
        },
    }


def process_report(pdf_path):

    full_text, page_count = extract_pdf_text(pdf_path)

    sections, detected_sections = split_sections(full_text)

    metadata = extract_metadata(
        full_text,
        pdf_path.name,
        pdf_path,
        page_count
    )

    return {
        "metadata": metadata,

        "sections": sections,

        "section_headings_detected": detected_sections,

        "full_text": full_text,

        "quality": {
            "text_extracted": bool(full_text.strip()),

            "detected_sections_count": len(detected_sections),

            "expected_sections_count": len(EXPECTED_SECTIONS),

            "missing_sections": [
                key
                for key in EXPECTED_SECTIONS
                if not sections[key].strip()
            ],
        },
    }


def main():

    print("=" * 65)
    print("FUSION V2 - EXTRACTION TEXTUELLE DES RAPPORTS")
    print("=" * 65)

    if not PDF_DIR.exists():
        raise FileNotFoundError(
            f"Dossier PDF introuvable : {PDF_DIR}"
        )

    pdf_files = sorted(
        PDF_DIR.glob("*.pdf"),
        key=lambda path: (
            int(re.search(r"\d+", path.stem).group())
            if re.search(r"\d+", path.stem)
            else 10**9,
            path.name.lower(),
        )
    )

    reports = []
    errors = []

    for pdf_path in pdf_files:

        try:

            report = process_report(pdf_path)

            reports.append(report)

            metadata = report["metadata"]

            print(
                f"[OK] {pdf_path.name} | "
                f"Sections : "
                f"{report['quality']['detected_sections_count']}/7 | "
                f"Période : "
                f"{metadata['period']['start']} -> "
                f"{metadata['period']['end']}"
            )

        except Exception as error:

            errors.append({
                "filename": pdf_path.name,
                "error": str(error),
            })

            print(
                f"[ERREUR] {pdf_path.name}: {error}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = {

        "project": "predictive-maintenance",

        "pipeline": "fusion_v2_pdf_text_extraction",

        "extraction_method": (
            "pypdf_text_extraction_and_section_segmentation"
        ),

        "model_used": None,

        "generated_at": datetime.now().astimezone().isoformat(),

        "summary": {

            "total_reports_found": len(pdf_files),

            "successfully_processed": len(reports),

            "processing_errors": len(errors),

            "reports_with_period": sum(
                bool(
                    report["metadata"]["period"]["start"]
                    and report["metadata"]["period"]["end"]
                )
                for report in reports
            ),

            "reports_with_all_7_sections": sum(
                report["quality"]["detected_sections_count"] == 7
                for report in reports
            ),

            "structured_statistics_extracted": False,

            "operating_status_counts_extracted": False,
        },

        "reports": reports,

        "processing_errors": errors,
    }

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print("RÉSULTAT")
    print("=" * 65)

    print(f"PDF trouvés              : {len(pdf_files)}")
    print(f"PDF traités              : {len(reports)}")
    print(f"Erreurs                  : {len(errors)}")

    print(
        "Rapports avec période    : "
        f"{output['summary']['reports_with_period']}"
    )

    print(
        "Rapports avec 7 sections : "
        f"{output['summary']['reports_with_all_7_sections']}"
    )

    print("Statistiques structurées : NON")
    print("Comptes des états        : NON")

    print(f"\nJSON généré : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
