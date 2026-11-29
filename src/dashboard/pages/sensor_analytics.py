
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from src.dashboard.services.statistics_service import StatisticsService


class SensorAnalyticsPage(tk.Frame):
    """Sensor analytics dashboard and DVC operations."""

    def __init__(self, parent, colors):
        super().__init__(parent, bg=colors["background"])

        self.colors = colors
        self.statistics_service = StatisticsService()
        self.project_root = Path(__file__).resolve().parents[3]

        self.dvc_running = False
        self.datasets_data = {}
        self.status_data = {}
        self.sensor_data = {}

        self._build_interface()
        self.load_statistics()

    # ---------------------------------------------------------
    # INTERFACE
    # ---------------------------------------------------------

    def _build_interface(self):
        self._build_actions()
        self._build_summary()
        self._build_datasets_table()
        self._build_sensor_analysis()
        self._build_logs()

    def _build_actions(self):
        frame = tk.Frame(self, bg=self.colors["background"])
        frame.pack(fill="x", pady=(10, 15))

        tk.Label(
            frame,
            text="Pipeline & Data Operations",
            bg=self.colors["background"],
            fg=self.colors["text"],
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")

        buttons = tk.Frame(frame, bg=self.colors["background"])
        buttons.pack(fill="x", pady=(12, 0))

        self.repro_button = tk.Button(
            buttons,
            text="▶  Run DVC Repro",
            command=self.run_dvc_repro,
            bg=self.colors["primary"],
            fg="white",
            activebackground=self.colors["primary_hover"],
            activeforeground="white",
            relief="flat",
            padx=18,
            pady=10,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.repro_button.pack(side="left", padx=(0, 10))

        self.push_button = tk.Button(
            buttons,
            text="↑  DVC Push",
            command=self.run_dvc_push,
            bg=self.colors["surface"],
            fg=self.colors["text"],
            activebackground=self.colors["surface_hover"],
            activeforeground=self.colors["text"],
            relief="flat",
            padx=18,
            pady=10,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.push_button.pack(side="left", padx=(0, 10))

        refresh_button = tk.Button(
            buttons,
            text="↻  Refresh Statistics",
            command=self.load_statistics,
            bg=self.colors["surface"],
            fg=self.colors["text"],
            activebackground=self.colors["surface_hover"],
            activeforeground=self.colors["text"],
            relief="flat",
            padx=18,
            pady=10,
            cursor="hand2",
            font=("Segoe UI", 9),
        )
        refresh_button.pack(side="left")

        self.status_label = tk.Label(
            buttons,
            text="Ready",
            bg=self.colors["background"],
            fg=self.colors["muted"],
            font=("Segoe UI", 9),
        )
        self.status_label.pack(side="right", padx=5)

    def _build_summary(self):
        self.summary_frame = tk.Frame(
            self,
            bg=self.colors["background"],
        )
        self.summary_frame.pack(fill="x", pady=(0, 15))

        self.summary_values = {}

        cards = [
            ("datasets", "DATASETS"),
            ("rows", "TOTAL ROWS"),
            ("missing", "MISSING VALUES"),
            ("duplicates", "DUPLICATE ROWS"),
        ]

        for index, (key, title) in enumerate(cards):
            card = tk.Frame(
                self.summary_frame,
                bg=self.colors["surface"],
                highlightbackground=self.colors["border"],
                highlightthickness=1,
                padx=16,
                pady=14,
            )
            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if index == 0 else 8, 0),
            )

            tk.Label(
                card,
                text=title,
                bg=self.colors["surface"],
                fg=self.colors["muted"],
                font=("Segoe UI", 8, "bold"),
            ).pack(anchor="w")

            value = tk.Label(
                card,
                text="—",
                bg=self.colors["surface"],
                fg=self.colors["text"],
                font=("Segoe UI", 19, "bold"),
            )
            value.pack(anchor="w", pady=(7, 0))

            self.summary_values[key] = value

    def _build_datasets_table(self):
        container = tk.Frame(
            self,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=15,
            pady=12,
        )
        container.pack(fill="x", pady=(0, 15))

        tk.Label(
            container,
            text="Dataset Overview",
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        columns = (
            "dataset",
            "rows",
            "columns",
            "missing",
            "duplicates",
            "size",
        )

        self.datasets_tree = ttk.Treeview(
            container,
            columns=columns,
            show="headings",
            height=5,
        )

        headings = {
            "dataset": "Dataset",
            "rows": "Rows",
            "columns": "Columns",
            "missing": "Missing",
            "duplicates": "Duplicates",
            "size": "File Size",
        }

        widths = {
            "dataset": 190,
            "rows": 110,
            "columns": 90,
            "missing": 110,
            "duplicates": 110,
            "size": 110,
        }

        for column in columns:
            self.datasets_tree.heading(
                column,
                text=headings[column],
            )
            self.datasets_tree.column(
                column,
                width=widths[column],
                anchor="center",
            )

        self.datasets_tree.pack(fill="x")

        self.datasets_tree.tag_configure(
            "unavailable",
            foreground=self.colors["muted"],
        )

    def _build_sensor_analysis(self):
        container = tk.Frame(
            self,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=15,
            pady=12,
        )
        container.pack(fill="both", expand=True, pady=(0, 15))

        tk.Label(
            container,
            text="Sensor Analysis by Machine Status",
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")

        tk.Label(
            container,
            text=(
                "Descriptive statistics and IQR outlier candidates "
                "from sensor_temporal."
            ),
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 10))

        columns = (
            "sensor",
            "status",
            "missing",
            "missing_pct",
            "mean",
            "median",
            "min",
            "max",
            "outliers",
        )

        self.sensor_tree = ttk.Treeview(
            container,
            columns=columns,
            show="headings",
            height=8,
        )

        headings = {
            "sensor": "Sensor",
            "status": "Machine Status",
            "missing": "Missing",
            "missing_pct": "Missing %",
            "mean": "Mean",
            "median": "Median",
            "min": "Min",
            "max": "Max",
            "outliers": "IQR Candidates",
        }

        widths = {
            "sensor": 150,
            "status": 120,
            "missing": 80,
            "missing_pct": 90,
            "mean": 100,
            "median": 100,
            "min": 90,
            "max": 90,
            "outliers": 110,
        }

        for column in columns:
            self.sensor_tree.heading(
                column,
                text=headings[column],
            )
            self.sensor_tree.column(
                column,
                width=widths[column],
                anchor="center",
            )

        scrollbar = ttk.Scrollbar(
            container,
            orient="vertical",
            command=self.sensor_tree.yview,
        )
        self.sensor_tree.configure(yscrollcommand=scrollbar.set)

        self.sensor_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _build_logs(self):
        container = tk.Frame(
            self,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        container.pack(fill="x")

        tk.Label(
            container,
            text="DVC Execution Logs",
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        self.log_text = tk.Text(
            container,
            height=7,
            bg="#080E1A",
            fg="#CBD5E1",
            insertbackground="white",
            relief="flat",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
        )
        self.log_text.pack(fill="x")

    # ---------------------------------------------------------
    # STATISTICS
    # ---------------------------------------------------------

    def load_statistics(self):
        try:
            data = self.statistics_service.load()

            self.datasets_data = data.get("datasets", {})
            self.status_data = data.get(
                "sensor_status_analysis",
                {},
            )

            self._update_summary()
            self._update_datasets_table()
            self._update_sensor_table()

            generated_at = data.get("generated_at", "Unknown")
            self.status_label.config(
                text=f"Statistics loaded · {generated_at}",
                fg=self.colors["success"],
            )

        except (FileNotFoundError, ValueError, OSError) as error:
            self.status_label.config(
                text="Statistics unavailable",
                fg="#F87171",
            )
            self._append_log(f"[STATISTICS ERROR] {error}")

    def _update_summary(self):
        available = [
            dataset
            for dataset in self.datasets_data.values()
            if isinstance(dataset, dict)
            and dataset.get("available") is True
        ]

        total_rows = sum(
            dataset.get("rows", 0)
            for dataset in available
        )

        total_missing = sum(
            dataset.get("missing_values_total", 0)
            for dataset in available
        )

        total_duplicates = sum(
            dataset.get("duplicate_rows", 0)
            for dataset in available
        )

        self.summary_values["datasets"].config(
            text=str(len(available))
        )
        self.summary_values["rows"].config(
            text=f"{total_rows:,}"
        )
        self.summary_values["missing"].config(
            text=f"{total_missing:,}"
        )
        self.summary_values["duplicates"].config(
            text=f"{total_duplicates:,}"
        )

    def _update_datasets_table(self):
        for item in self.datasets_tree.get_children():
            self.datasets_tree.delete(item)

        for name, dataset in self.datasets_data.items():
            if not isinstance(dataset, dict):
                continue

            if not dataset.get("available"):
                self.datasets_tree.insert(
                    "",
                    "end",
                    values=(
                        name,
                        "—",
                        "—",
                        "—",
                        "—",
                        "Unavailable",
                    ),
                    tags=("unavailable",),
                )
                continue

            size = self.statistics_service.format_bytes(
                dataset.get("file_size_bytes", 0)
            )

            self.datasets_tree.insert(
                "",
                "end",
                values=(
                    name,
                    f"{dataset.get('rows', 0):,}",
                    dataset.get("columns_count", 0),
                    f"{dataset.get('missing_values_total', 0):,}",
                    f"{dataset.get('duplicate_rows', 0):,}",
                    size,
                ),
            )

    def _update_sensor_table(self):
        for item in self.sensor_tree.get_children():
            self.sensor_tree.delete(item)

        if not self.status_data.get("available"):
            self._append_log(
                "[INFO] Sensor status analysis is unavailable."
            )
            return

        sensors = self.status_data.get("sensors", {})

        for sensor_name, sensor_info in sensors.items():
            missing = sensor_info.get("missing_by_status", {})
            statistics = sensor_info.get("statistics_by_status", {})
            outliers = sensor_info.get(
                "outlier_candidates_by_status",
                {},
            )

            statuses = sorted(
                set(missing) | set(statistics) | set(outliers)
            )

            for status in statuses:
                missing_info = missing.get(status, {})
                stats_info = statistics.get(status)
                outlier_count = outliers.get(status, 0)

                if stats_info is None:
                    mean = median = minimum = maximum = "—"
                else:
                    mean = self._format_value(stats_info.get("mean"))
                    median = self._format_value(stats_info.get("median"))
                    minimum = self._format_value(stats_info.get("min"))
                    maximum = self._format_value(stats_info.get("max"))

                self.sensor_tree.insert(
                    "",
                    "end",
                    values=(
                        sensor_name,
                        status,
                        f"{missing_info.get('missing_values', 0):,}",
                        f"{missing_info.get('missing_percentage', 0):.2f}%",
                        mean,
                        median,
                        minimum,
                        maximum,
                        f"{outlier_count:,}",
                    ),
                )

    @staticmethod
    def _format_value(value):
        if value is None:
            return "—"

        if isinstance(value, (int, float)):
            return f"{value:,.3f}"

        return str(value)

    # ---------------------------------------------------------
    # DVC OPERATIONS
    # ---------------------------------------------------------

    def run_dvc_repro(self):
        self._start_dvc_command(
            "DVC REPRO",
            ["repro"],
            refresh_statistics=True,
        )

    def run_dvc_push(self):
        self._start_dvc_command(
            "DVC PUSH",
            ["push"],
            refresh_statistics=False,
        )

    def _start_dvc_command(
        self,
        operation,
        arguments,
        refresh_statistics=False,
    ):
        if self.dvc_running:
            return

        confirmed = messagebox.askyesno(
            operation,
            f"Do you want to execute: dvc {' '.join(arguments)} ?",
            parent=self,
        )

        if not confirmed:
            return

        self.dvc_running = True
        self.repro_button.config(state="disabled")
        self.push_button.config(state="disabled")

        self.status_label.config(
            text=f"Running {operation}...",
            fg="#FBBF24",
        )

        self._clear_logs()
        self._append_log(
            f"$ dvc {' '.join(arguments)}\n"
        )

        thread = threading.Thread(
            target=self._execute_dvc,
            args=(operation, arguments, refresh_statistics),
            daemon=True,
        )
        thread.start()

    def _execute_dvc(
        self,
        operation,
        arguments,
        refresh_statistics,
    ):
        return_code = -1

        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "dvc",
                    *arguments,
                ],
                cwd=str(self.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            for line in process.stdout:
                self._schedule_ui(self._append_log, line)

            return_code = process.wait()

        except Exception as error:
            self._schedule_ui(
                self._append_log,
                f"[ERROR] {error}\n",
            )

        self._schedule_ui(
            self._on_dvc_finished,
            operation,
            return_code,
            refresh_statistics,
        )

    def _on_dvc_finished(
        self,
        operation,
        return_code,
        refresh_statistics,
    ):
        self.dvc_running = False
        self.repro_button.config(state="normal")
        self.push_button.config(state="normal")

        if return_code == 0:
            self._append_log(
                f"\n[SUCCESS] {operation} completed successfully.\n"
            )

            self.status_label.config(
                text=f"{operation} completed",
                fg=self.colors["success"],
            )

            if refresh_statistics:
                self._append_log(
                    "[INFO] Reloading generated statistics...\n"
                )
                self.load_statistics()

        else:
            self._append_log(
                f"\n[ERROR] {operation} failed. Exit code: {return_code}\n"
            )

            self.status_label.config(
                text=f"{operation} failed",
                fg="#F87171",
            )

    # ---------------------------------------------------------
    # LOG HELPERS
    # ---------------------------------------------------------

    def _append_log(self, text):
        self.log_text.config(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _clear_logs(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

    def _schedule_ui(self, callback, *args):
        try:
            self.after(0, callback, *args)
        except tk.TclError:
            # The page may have been destroyed during navigation.
            pass
