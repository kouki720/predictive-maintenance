
from pathlib import Path
import shutil

from src.common.config_loader import get_path
from src.dashboard.services.statistics_service import StatisticsService


class PDFReportsService:
    """Manage PDF reports and access generated statistics."""

    CATEGORIES = ("valid", "invalid", "duplicates", "staging")

    def __init__(self):
        self.statistics_service = StatisticsService()
        self.reports_data = None
        self.staging_dir = get_path("paths.datasets.staging")

    def load(self):
        """Reload PDF report information from statistics JSON."""

        data = self.statistics_service.load()
        pdf_reports = data.get("pdf_reports")

        if not isinstance(pdf_reports, dict):
            raise ValueError(
                "Invalid statistics JSON: missing pdf_reports section."
            )

        files = pdf_reports.get("files", [])
        categories = pdf_reports.get("by_category", {})

        if not isinstance(files, list):
            raise ValueError(
                "Invalid statistics JSON: pdf_reports.files must be a list."
            )

        if not isinstance(categories, dict):
            categories = {}

        self.reports_data = {
            "total_pdfs": pdf_reports.get("total_pdfs", len(files)),
            "by_category": categories,
            "files": files,
        }

        return self.reports_data

    def get_data(self):
        if self.reports_data is None:
            return self.load()

        return self.reports_data

    def get_staging_reports(self):
        """Return PDFs currently present in the staging directory."""

        if not self.staging_dir.exists():
            return []

        reports = []

        for path in sorted(self.staging_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() != ".pdf":
                continue

            reports.append({
                "name": path.name,
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "category": "staging",
            })

        return reports

    def get_files(self, category="all", search=""):
        """Return statistics reports and staging PDFs."""

        statistics_files = self.get_data()["files"]
        staging_files = self.get_staging_reports()

        # Avoid displaying the same filename twice.
        known_names = {
            report.get("name", "").lower()
            for report in statistics_files
            if isinstance(report, dict)
        }

        files = list(statistics_files)

        for report in staging_files:
            if report["name"].lower() not in known_names:
                files.append(report)

        search = search.strip().lower()
        results = []

        for report in files:
            if not isinstance(report, dict):
                continue

            report_category = report.get("category", "unknown")
            report_name = report.get("name", "")

            if category != "all" and report_category != category:
                continue

            if search and search not in report_name.lower():
                continue

            results.append(report)

        return sorted(
            results,
            key=lambda report: report.get("name", "").lower(),
        )

    def upload_pdf(self, source_path, requested_name):
        """
        Copy a selected PDF into staging using the requested name.
        Existing filenames are rejected.
        """

        source = Path(source_path)

        if not source.is_file():
            raise FileNotFoundError("The selected PDF file does not exist.")

        if source.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are accepted.")

        if source.stat().st_size == 0:
            raise ValueError("The selected PDF file is empty.")

        requested_name = requested_name.strip()

        if not requested_name:
            raise ValueError("Please enter a name for the PDF.")

        # Accept a name with or without the .pdf extension.
        if not requested_name.lower().endswith(".pdf"):
            requested_name += ".pdf"

        # Prevent paths and invalid Windows filename characters.
        invalid_characters = '<>:"/\\|?*'

        if (
            Path(requested_name).name != requested_name
            or any(char in requested_name for char in invalid_characters)
            or requested_name.endswith((" ", "."))
        ):
            raise ValueError("The PDF filename contains invalid characters.")

        self.staging_dir.mkdir(parents=True, exist_ok=True)

        existing_names = {
            path.name.lower()
            for path in self.staging_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        }

        if requested_name.lower() in existing_names:
            raise FileExistsError(
                f"A PDF named '{requested_name}' already exists. "
                "Choose another name."
            )

        destination = self.staging_dir / requested_name

        shutil.copy2(source, destination)

        return destination

    def get_category_count(self, category):
        """Return the number of reports in a statistics category."""

        category_data = self.get_data()["by_category"].get(
            category,
            {},
        )

        if isinstance(category_data, dict):
            return category_data.get("count", 0)

        if isinstance(category_data, int):
            return category_data

        return 0

    def get_total_count(self):
        """Return the number of unique reports displayed."""

        return len(self.get_files(category="all"))

    @staticmethod
    def format_bytes(size):
        size = float(size or 0)

        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.2f} {unit}"

            size /= 1024

    @staticmethod
    def get_file_path(report):
        path = report.get("path")

        if not path:
            return None

        return Path(path)
