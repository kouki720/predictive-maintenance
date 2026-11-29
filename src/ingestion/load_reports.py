
from __future__ import annotations

from pathlib import Path

import gdown

from src.common.config_loader import get_path, get_value


# ============================================================
# CONFIGURATION
# ============================================================

DRIVE_FOLDER_URL = get_value("sources.reports_drive_folder_url")
STAGING_DIR = get_path("paths.datasets.staging")


# ============================================================
# EXISTING REPORTS
# ============================================================

def get_existing_reports() -> list[Path]:
    """Return existing PDF reports."""

    if not STAGING_DIR.exists():
        return []

    return sorted(
        path
        for path in STAGING_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".pdf"
        and path.stat().st_size > 0
    )


# ============================================================
# DOWNLOAD NEW REPORTS
# ============================================================

def download_reports() -> None:
    """Download only PDF reports whose names do not exist in staging."""

    print("\n" + "=" * 60)
    print("PDF REPORTS ACQUISITION")
    print("=" * 60)

    if not DRIVE_FOLDER_URL:
        raise ValueError(
            "Google Drive folder URL is missing from params.yaml."
        )

    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    existing_reports = get_existing_reports()

    existing_names = {
        report.name.lower()
        for report in existing_reports
    }

    print(f"Existing PDF reports: {len(existing_reports)}")

    # --------------------------------------------------------
    # Retrieve Google Drive listing WITHOUT downloading files
    # --------------------------------------------------------

    print("\nReading Google Drive folder contents...")

    drive_files = gdown.download_folder(
        url=DRIVE_FOLDER_URL,
        output=str(STAGING_DIR),
        quiet=True,
        use_cookies=False,
        skip_download=True,
    )

    if drive_files is None:
        raise RuntimeError(
            "Unable to retrieve Google Drive folder contents."
        )

    added_count = 0
    skipped_count = 0

    # --------------------------------------------------------
    # Compare names BEFORE downloading
    # --------------------------------------------------------

    for drive_file in drive_files:

        file_name = Path(drive_file.path).name

        if Path(file_name).suffix.lower() != ".pdf":
            continue

        if file_name.lower() in existing_names:
            skipped_count += 1
            print(f"Already exists - download skipped: {file_name}")
            continue

        destination = STAGING_DIR / file_name

        print(f"\nDownloading new report: {file_name}")

        result = gdown.download(
            id=drive_file.id,
            output=str(destination),
            quiet=False,
            use_cookies=False,
        )

        if result is None or not destination.is_file():
            raise RuntimeError(
                f"Failed to download: {file_name}"
            )

        existing_names.add(file_name.lower())
        added_count += 1

        print(f"Downloaded: {file_name}")

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    final_reports = get_existing_reports()

    print("\n" + "=" * 60)
    print("PDF REPORTS ACQUISITION COMPLETED")
    print("=" * 60)

    print(f"New reports downloaded: {added_count}")
    print(f"Existing reports skipped: {skipped_count}")
    print(f"Total PDF reports: {len(final_reports)}")
    print(f"Staging directory: {STAGING_DIR}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    download_reports()


if __name__ == "__main__":
    main()
