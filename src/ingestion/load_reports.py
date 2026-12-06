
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
# EXISTING LOCAL REPORTS
# ============================================================

def get_existing_reports() -> list[Path]:
    """Return existing non-empty PDF reports in staging."""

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
# DOWNLOAD AND DELETE REPORTS
# ============================================================

def download_reports() -> None:
    """Synchronize local PDF filenames with Google Drive."""

    print("\n" + "=" * 60)
    print("PDF REPORTS SYNCHRONIZATION")
    print("=" * 60)

    if not DRIVE_FOLDER_URL:
        raise ValueError(
            "Google Drive folder URL is missing from params.yaml."
        )

    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Retrieve local reports
    # --------------------------------------------------------

    local_reports = get_existing_reports()

    local_names = {
        report.name.lower()
        for report in local_reports
    }

    print(f"\nExisting local PDF reports: {len(local_reports)}")

    # --------------------------------------------------------
    # 2. Retrieve Google Drive listing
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
            "Unable to retrieve Google Drive folder contents. "
            "Synchronization cancelled."
        )

    # Keep only PDF files and compare their names.
    drive_pdfs = [
        drive_file
        for drive_file in drive_files
        if Path(drive_file.path).suffix.lower() == ".pdf"
    ]

    # Safety: do not delete local files if Drive returns no PDFs.
    # This avoids accidental deletion after an unexpected empty listing.
    if not drive_pdfs:
        raise RuntimeError(
            "No PDF reports found in Google Drive. "
            "No local files were deleted. "
            "Please verify the Drive folder and its permissions."
        )

    drive_names = {
        Path(drive_file.path).name.lower()
        for drive_file in drive_pdfs
    }

    print(f"PDF reports found in Google Drive: {len(drive_pdfs)}")

    added_count = 0
    skipped_count = 0
    deleted_count = 0

    # --------------------------------------------------------
    # 3. Download new reports
    # --------------------------------------------------------

    print("\nChecking for new reports...")

    for drive_file in drive_pdfs:

        file_name = Path(drive_file.path).name

        if file_name.lower() in local_names:
            skipped_count += 1
            print(f"Already exists - skipped: {file_name}")
            continue

        destination = STAGING_DIR / file_name

        print(f"\nDownloading new report: {file_name}")

        result = gdown.download(
            id=drive_file.id,
            output=str(destination),
            quiet=False,
            use_cookies=False,
        )

        if (
            result is None
            or not destination.is_file()
            or destination.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Failed to download or validate: {file_name}"
            )

        local_names.add(file_name.lower())
        added_count += 1

        print(f"Downloaded: {file_name}")

    # --------------------------------------------------------
    # 4. Delete local reports absent from Google Drive
    # --------------------------------------------------------

    print("\nChecking for obsolete local reports...")

    for local_report in get_existing_reports():

        if local_report.name.lower() not in drive_names:

            print(f"Deleting local report: {local_report.name}")

            local_report.unlink()
            deleted_count += 1

    # --------------------------------------------------------
    # 5. Final verification
    # --------------------------------------------------------

    final_reports = get_existing_reports()

    print("\n" + "=" * 60)
    print("PDF REPORTS SYNCHRONIZATION COMPLETED")
    print("=" * 60)

    print(f"New reports downloaded : {added_count}")
    print(f"Existing reports kept  : {skipped_count}")
    print(f"Obsolete reports deleted: {deleted_count}")
    print(f"Total local PDF reports: {len(final_reports)}")
    print(f"Staging directory      : {STAGING_DIR}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    download_reports()


if __name__ == "__main__":
    main()
