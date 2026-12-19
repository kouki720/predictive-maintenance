
"""
FUSION V2 - AUDIT DE L'EXTRACTION TEXTUELLE

Vérifie :
- Les métadonnées.
- Les sept sections textuelles.
- Le texte intégral.
- Les doublons.
- Les périodes et leurs chevauchements.

Ne vérifie pas les statistiques numériques :
elles ne sont volontairement plus extraites.
"""

import json

from collections import Counter
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "reports_structured.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "reports_audit.txt"
)


EXPECTED_SECTIONS = [
    "header",
    "equipment",
    "operating_conditions",
    "technical_measurements",
    "technical_findings",
    "diagnosis",
    "recommendations",
]


def is_missing(value):

    return value is None or (
        isinstance(value, str)
        and not value.strip()
    )


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"JSON introuvable : {INPUT_FILE}"
        )

    with INPUT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    reports = data.get("reports", [])

    lines = [
        "=" * 65,
        "AUDIT - EXTRACTION TEXTUELLE DES RAPPORTS",
        "=" * 65,
        f"Nombre de rapports : {len(reports)}",
    ]

    missing_metadata = Counter()
    missing_sections = Counter()

    reports_without_full_text = []

    ids = []
    filenames = []
    periods = []
    invalid_periods = []

    for report in reports:

        metadata = report.get("metadata", {})

        period = metadata.get("period") or {}

        equipment = metadata.get("equipment") or {}

        sections = report.get("sections") or {}

        filename = metadata.get(
            "filename",
            "UNKNOWN"
        )

        fields = {

            "report_id": metadata.get("report_id"),

            "filename": metadata.get("filename"),

            "period.start": period.get("start"),

            "period.end": period.get("end"),

            "service": metadata.get("service"),

            "equipment.designation": equipment.get(
                "designation"
            ),

            "equipment.type": equipment.get("type"),
        }

        for field, value in fields.items():

            if is_missing(value):
                missing_metadata[field] += 1

        for section in EXPECTED_SECTIONS:

            if is_missing(sections.get(section)):
                missing_sections[section] += 1

        if is_missing(report.get("full_text")):
            reports_without_full_text.append(filename)

        if metadata.get("report_id"):
            ids.append(metadata["report_id"])

        filenames.append(filename)

        start = period.get("start")
        end = period.get("end")

        if start and end:

            try:

                start_date = date.fromisoformat(start)

                end_date = date.fromisoformat(end)

                if end_date < start_date:
                    invalid_periods.append(filename)

                else:
                    periods.append(
                        (start_date, end_date, filename)
                    )

            except ValueError:

                invalid_periods.append(filename)

        else:

            invalid_periods.append(filename)

    duplicate_ids = [
        value
        for value, count in Counter(ids).items()
        if count > 1
    ]

    duplicate_filenames = [
        value
        for value, count in Counter(filenames).items()
        if count > 1
    ]

    periods.sort(
        key=lambda item: item[0]
    )

    overlaps = []
    gaps = []

    for previous, current in zip(
        periods,
        periods[1:]
    ):

        _, previous_end, previous_file = previous

        current_start, _, current_file = current

        if current_start <= previous_end:

            overlaps.append(
                f"{previous_file} / {current_file}: "
                f"{current_start} <= {previous_end}"
            )

        elif (current_start - previous_end).days > 1:

            gaps.append(
                f"{previous_file} -> {current_file}: "
                f"{previous_end} -> {current_start}"
            )

    duration_counts = Counter(
        (end - start).days + 1
        for start, end, _ in periods
    )

    # --------------------------------------------------
    # 1. METADATA
    # --------------------------------------------------

    lines.extend([
        "",
        "-" * 65,
        "1. MÉTADONNÉES MANQUANTES",
        "-" * 65,
    ])

    if missing_metadata:

        for field, count in missing_metadata.items():

            lines.append(
                f"{field}: {count}/{len(reports)}"
            )

    else:

        lines.append("Aucun champ manquant.")

    # --------------------------------------------------
    # 2. SECTIONS
    # --------------------------------------------------

    lines.extend([
        "",
        "-" * 65,
        "2. SECTIONS TEXTUELLES",
        "-" * 65,
    ])

    for section in EXPECTED_SECTIONS:

        present = len(reports) - missing_sections[section]

        lines.append(
            f"{section}: {present}/{len(reports)} présentes"
        )

    # --------------------------------------------------
    # 3. FULL TEXT
    # --------------------------------------------------

    lines.extend([
        "",
        "-" * 65,
        "3. TEXTE INTÉGRAL",
        "-" * 65,
        f"Rapports sans texte : {len(reports_without_full_text)}",
    ])

    for filename in reports_without_full_text:

        lines.append(f"- {filename}")

    # --------------------------------------------------
    # 4. DUPLICATES
    # --------------------------------------------------

    lines.extend([
        "",
        "-" * 65,
        "4. DOUBLONS",
        "-" * 65,
        f"Identifiants dupliqués : {duplicate_ids}",
        f"Noms de fichiers dupliqués : {duplicate_filenames}",
    ])

    # --------------------------------------------------
    # 5. PERIODS
    # --------------------------------------------------

    lines.extend([
        "",
        "-" * 65,
        "5. PÉRIODES",
        "-" * 65,
    ])

    for duration, count in sorted(duration_counts.items()):

        lines.append(
            f"{duration} jour(s) : {count} rapport(s)"
        )

    lines.append(
        f"Périodes invalides : {invalid_periods}"
    )

    lines.append(
        f"Chevauchements : {len(overlaps)}"
    )

    for overlap in overlaps:

        lines.append(f"- {overlap}")

    lines.append(
        f"Discontinuités : {len(gaps)}"
    )

    for gap in gaps:

        lines.append(f"- {gap}")

    # --------------------------------------------------
    # 6. NON-EXTRACTION DES STATISTIQUES
    # --------------------------------------------------

    lines.extend([
        "",
        "-" * 65,
        "6. CHAMPS VOLONTAIREMENT NON EXTRAITS",
        "-" * 65,
        "Statistiques numériques structurées : NON EXTRAITES.",
        "Comptes NORMAL / RECOVERING / BROKEN : NON EXTRAITS.",
        "Les nombres restent dans le texte original.",
        "",
        "=" * 65,
        "FIN DE L'AUDIT",
        "=" * 65,
    ])

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_text = "\n".join(lines)

    OUTPUT_FILE.write_text(
        report_text,
        encoding="utf-8"
    )

    print(report_text)

    print(
        f"\nAudit enregistré : {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
