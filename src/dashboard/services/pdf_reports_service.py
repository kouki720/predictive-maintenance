from pathlib import Path
import shutil

from src.dashboard.services.statistics_service import StatisticsService


# ============================================================
# CONFIGURATION EXACTE DES CHEMINS (Basé sur ton inspection)
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Les fichiers uploadés vont dans datasets/staging/reports
STAGING_DIR = PROJECT_ROOT / "datasets" / "staging" / "reports"
# Les fichiers validés par DVC vont dans datasets/reports/valid
DVC_VALID_DIR = PROJECT_ROOT / "datasets" / "reports" / "valid"


class PDFReportsService:
    """Manage PDF reports and access generated statistics."""

    CATEGORIES = ("valid", "invalid", "duplicates", "staging")

    def __init__(self):
        self.statistics_service = StatisticsService()
        self.reports_data = None
        
        # On force les chemins absolus basés sur le projet
        self.staging_dir = STAGING_DIR.resolve()
        self.valid_dir = DVC_VALID_DIR.resolve()

    # ========================================================
    # LOAD STATISTICS
    # ========================================================

    def load(self):
        data = self.statistics_service.load()
        pdf_reports = data.get("pdf_reports")

        if not isinstance(pdf_reports, dict):
            raise ValueError("Invalid statistics JSON: missing pdf_reports section.")

        files = pdf_reports.get("files", [])
        categories = pdf_reports.get("by_category", {})

        if not isinstance(files, list):
            raise ValueError("Invalid statistics JSON: pdf_reports.files must be a list.")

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

    # ========================================================
    # LOCAL STAGING REPORTS
    # ========================================================

    def get_staging_reports(self):
        if not self.staging_dir.exists():
            return []

        reports = []
        for path in sorted(self.staging_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() != ".pdf":
                continue

            reports.append({
                "name": path.name,
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "category": "staging",
            })

        return reports

    # ========================================================
    # GET REPORT FILES
    # ========================================================

    def get_files(self, category="all", search=""):
        statistics_files = self.get_data()["files"]
        staging_files = self.get_staging_reports()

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

    # ========================================================
    # UPLOAD PDF TO LOCAL STAGING
    # ========================================================

    def upload_pdf(self, source_path, requested_name):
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

        if not requested_name.lower().endswith(".pdf"):
            requested_name += ".pdf"

        invalid_characters = '<>:"/\\|?*'

        if (
            Path(requested_name).name != requested_name
            or any(char in requested_name for char in invalid_characters)
            or requested_name.endswith((" ", "."))
        ):
            raise ValueError("The PDF filename contains invalid characters.")

        # On s'assure que le dossier de staging existe
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        existing_names = {
            path.name.lower()
            for path in self.staging_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        }

        if requested_name.lower() in existing_names:
            raise FileExistsError(
                f"A PDF named '{requested_name}' already exists. Choose another name."
            )

        destination = self.staging_dir / requested_name
        shutil.copy2(source, destination)
        return destination

    # ========================================================
    # RESOLVE LOCAL FILE PATH
    # ========================================================

    def get_file_path(self, report):
        """
        Cherche le fichier réel dans :
        1. datasets/staging/reports
        2. datasets/reports/valid
        3. Le chemin fourni par les stats
        """
        if not isinstance(report, dict):
            return None

        report_name = report.get("name")
        if not report_name:
            return None

        # 1. Chercher dans le staging
        if self.staging_dir.exists():
            for candidate in self.staging_dir.rglob("*"):
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() == ".pdf"
                    and candidate.name.lower() == report_name.lower()
                ):
                    return candidate

        # 2. Chercher dans le dossier valid de DVC
        if self.valid_dir.exists():
            for candidate in self.valid_dir.rglob("*"):
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() == ".pdf"
                    and candidate.name.lower() == report_name.lower()
                ):
                    return candidate

        # 3. Fallback : le chemin fourni par le rapport
        path = report.get("path")
        if path:
            candidate = Path(path)
            if candidate.is_file() and candidate.suffix.lower() == ".pdf":
                return candidate

        return None

    # ========================================================
    # DELETE LOCAL PDF
    # ========================================================

    def delete_pdf(self, report):
        """
        Supprime un PDF local (staging ou valid).
        """

        if not isinstance(report, dict):
            raise ValueError("Invalid report selection.")

        path = self.get_file_path(report)

        if path is None or not path.is_file():
            raise FileNotFoundError("The selected local PDF does not exist.")

        if path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files can be deleted.")

        # Suppression physique
        try:
            path.unlink()
        except Exception as e:
            raise OSError(f"Could not delete the file physically: {e}")

        return path

    # ========================================================
    # CATEGORY STATISTICS
    # ========================================================

    def get_category_count(self, category):
        category_data = self.get_data()["by_category"].get(category, {})

        if isinstance(category_data, dict):
            return category_data.get("count", 0)

        if isinstance(category_data, int):
            return category_data

        return 0

    def get_total_count(self):
        return len(self.get_files(category="all"))

    # ========================================================
    # FORMAT FILE SIZE
    # ========================================================

    @staticmethod
    def format_bytes(size):
        size = float(size or 0)

        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.2f} {unit}"
            size /= 1024