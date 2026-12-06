import os
import sys
import subprocess
import threading
import tkinter as tk

from pathlib import Path
from tkinter import ttk, messagebox, filedialog

from src.dashboard.services.pdf_reports_service import PDFReportsService


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class PDFReportsPage(tk.Frame):
    """Dashboard page for browsing, uploading and managing PDF reports."""

    def __init__(self, parent, colors):

        super().__init__(
            parent,
            bg=colors["background"],
        )

        self.colors = colors
        self.service = PDFReportsService()

        self.selected_report = None
        self.category_filter = "all"
        self.search_value = tk.StringVar()

        self.upload_name = tk.StringVar()
        self.selected_source = tk.StringVar()

        self.dvc_running = False
        self.visible_reports = []

        self._configure_styles()
        self._build_interface()
        self._load_reports()

    # ========================================================
    # STYLES
    # ========================================================

    def _configure_styles(self):

        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(
            "Reports.Treeview",
            background=self.colors["surface"],
            foreground=self.colors["text"],
            fieldbackground=self.colors["surface"],
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 9),
        )

        style.configure(
            "Reports.Treeview.Heading",
            background=self.colors["sidebar"],
            foreground=self.colors["text"],
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )

        style.map(
            "Reports.Treeview",
            background=[("selected", self.colors["primary"])],
            foreground=[("selected", "#FFFFFF")],
        )

        style.configure(
            "Reports.TCombobox",
            fieldbackground=self.colors["surface"],
            background=self.colors["surface"],
            foreground=self.colors["text"],
            arrowcolor=self.colors["text"],
        )

    # ========================================================
    # MAIN INTERFACE
    # ========================================================

    def _build_interface(self):

        self._build_heading()
        self._build_upload_panel()
        self._build_summary_cards()
        self._build_filters()

        self._build_details_panel()
        self._build_reports_table()

    # ========================================================
    # HEADING
    # ========================================================

    def _build_heading(self):

        heading = tk.Frame(
            self,
            bg=self.colors["background"],
        )

        heading.pack(
            fill="x",
            pady=(4, 6),
        )

        tk.Label(
            heading,
            text="PDF Reports",
            bg=self.colors["background"],
            fg=self.colors["text"],
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")

        tk.Label(
            heading,
            text="Browse, upload, inspect and manage PDF reports.",
            bg=self.colors["background"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8),
        ).pack(
            anchor="w",
            pady=(1, 0),
        )

    # ========================================================
    # PDF UPLOAD PANEL (compact)
    # ========================================================

    def _build_upload_panel(self):

        panel = tk.Frame(
            self,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=10,
            pady=6,
        )

        panel.pack(
            fill="x",
            pady=(0, 6),
        )

        header_row = tk.Frame(panel, bg=self.colors["surface"])
        header_row.pack(fill="x")

        tk.Label(
            header_row,
            text="UPLOAD A NEW PDF",
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

        self.upload_status = tk.Label(
            header_row,
            text="Enter a PDF name and select a file.",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8),
        )

        self.upload_status.pack(side="right")

        controls = tk.Frame(
            panel,
            bg=self.colors["surface"],
        )

        controls.pack(
            fill="x",
            pady=(4, 0),
        )

        self.upload_entry = tk.Entry(
            controls,
            textvariable=self.upload_name,
            bg=self.colors["background"],
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            relief="flat",
            font=("Segoe UI", 9),
            width=25,
        )

        self.upload_entry.pack(
            side="left",
            ipady=3,
            padx=(0, 6),
        )

        self.browse_button = tk.Button(
            controls,
            text="Choose PDF",
            command=self._choose_pdf,
            bg=self.colors["sidebar"],
            fg=self.colors["text"],
            activebackground=self.colors["surface_hover"],
            relief="flat",
            bd=0,
            padx=10,
            pady=3,
            cursor="hand2",
            font=("Segoe UI", 9),
        )

        self.browse_button.pack(
            side="left",
            padx=(0, 6),
        )

        self.upload_button = tk.Button(
            controls,
            text="Load PDF & Run DVC",
            command=self._upload_and_run_dvc,
            bg=self.colors["primary"],
            fg="#FFFFFF",
            activebackground=self.colors["primary_hover"],
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=12,
            pady=3,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )

        self.upload_button.pack(side="left")

        logs_header = tk.Frame(panel, bg=self.colors["surface"])
        logs_header.pack(fill="x", pady=(4, 2))

        tk.Label(
            logs_header,
            text="DVC EXECUTION LOGS",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=("Segoe UI", 7, "bold"),
        ).pack(side="left")

        self.dvc_log = tk.Text(
            panel,
            height=4,
            bg=self.colors["background"],
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            relief="flat",
            font=("Consolas", 8),
            wrap="word",
            state="disabled",
        )

        self.dvc_log.pack(fill="x")

    # ========================================================
    # PDF SELECTION
    # ========================================================

    def _choose_pdf(self):

        if self.dvc_running:
            return

        source = filedialog.askopenfilename(
            parent=self,
            title="Select a PDF report",
            filetypes=[("PDF files", "*.pdf")],
        )

        if not source:
            return

        self.selected_source.set(source)

        if not self.upload_name.get().strip():
            self.upload_name.set(Path(source).stem)

        self.upload_status.config(
            text=f"Selected: {Path(source).name}"
        )

    # ========================================================
    # DVC LOGS
    # ========================================================

    def _append_dvc_log(self, line):

        self.dvc_log.config(state="normal")
        self.dvc_log.insert("end", line)
        self.dvc_log.see("end")
        self.dvc_log.config(state="disabled")

    def _clear_dvc_log(self):

        self.dvc_log.config(state="normal")
        self.dvc_log.delete("1.0", "end")
        self.dvc_log.config(state="disabled")

    # ========================================================
    # CONTROLS
    # ========================================================

    def _set_upload_controls(self, enabled):

        state = "normal" if enabled else "disabled"

        self.upload_entry.config(state=state)
        self.browse_button.config(state=state)
        self.upload_button.config(state=state)

    def _set_report_action_controls(self, enabled):

        if not enabled:
            self.open_button.config(state="disabled")
            self.delete_button.config(state="disabled")
            return

        if not self.selected_report:
            self.open_button.config(state="disabled")
            self.delete_button.config(state="disabled")
            return

        path = self.service.get_file_path(self.selected_report)

        exists = (
            path is not None
            and path.is_file()
            and path.suffix.lower() == ".pdf"
        )

        self.open_button.config(state="normal" if exists else "disabled")
        self.delete_button.config(state="normal" if exists else "disabled")

    # ========================================================
    # UPLOAD PDF AND LAUNCH DVC
    # ========================================================

    def _upload_and_run_dvc(self):

        if self.dvc_running:
            return

        source = self.selected_source.get()
        requested_name = self.upload_name.get().strip()

        if not source:
            messagebox.showwarning("PDF Upload", "Please select a PDF file first.", parent=self)
            return

        if not requested_name:
            messagebox.showwarning("PDF Upload", "Please enter a name for the PDF.", parent=self)
            return

        try:
            destination = self.service.upload_pdf(
                source_path=source,
                requested_name=requested_name,
            )
        except (ValueError, FileNotFoundError, FileExistsError, OSError) as error:
            messagebox.showerror("PDF Upload Error", str(error), parent=self)
            return

        self._start_dvc(
            operation="LOAD",
            message=f"PDF copied to local staging: {destination.name}",
        )

    # ========================================================
    # DELETE LOCAL PDF AND LAUNCH DVC
    # ========================================================

    def _delete_selected_report(self):

        if self.dvc_running:
            return

        if not self.selected_report:
            return

        report_name = self.selected_report.get("name", "Unknown PDF")

        confirmed = messagebox.askyesno(
            "Delete Local PDF",
            (
                f"Do you want to delete '{report_name}' "
                "from the local directory?\n\n"
                "The original Google Drive file will not be deleted."
            ),
            parent=self,
        )

        if not confirmed:
            return

        try:
            deleted_path = self.service.delete_pdf(self.selected_report)
        except (ValueError, FileNotFoundError, OSError) as error:
            messagebox.showerror("PDF Deletion Error", str(error), parent=self)
            return

        self.selected_report = None

        self._start_dvc(
            operation="DELETE",
            message=f"Local PDF deleted: {deleted_path.name}",
        )

    # ========================================================
    # START DVC
    # ========================================================

    def _start_dvc(self, operation, message):

        if self.dvc_running:
            return

        self._clear_dvc_log()

        self.upload_status.config(text=f"{message}. Starting DVC...")

        self._append_dvc_log(
            f"{message}\n\n"
            "Launching DVC stage: load_reports\n"
            "Command: python -m dvc repro --force load_reports\n\n"
        )

        self.dvc_running = True

        self._set_upload_controls(False)
        self._set_report_action_controls(False)

        worker = threading.Thread(
            target=self._run_dvc_process,
            daemon=True,
        )
        worker.start()

    # ========================================================
    # DVC PROCESS
    # ========================================================

    def _run_dvc_process(self):

        process = None

        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "dvc",
                    "repro",
                    "--force",
                    "load_reports",
                ],
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            if process.stdout is not None:
                for line in process.stdout:
                    self.after(0, self._append_dvc_log, line)

            return_code = process.wait()
            self.after(0, self._on_dvc_finished, return_code)

        except Exception as error:

            if process is not None and process.poll() is None:
                process.kill()
                process.wait()

            self.after(0, self._on_dvc_error, str(error))

    # ========================================================
    # DVC COMPLETION
    # ========================================================

    def _on_dvc_finished(self, return_code):

        self.dvc_running = False
        self._set_upload_controls(True)

        if return_code == 0:
            self._append_dvc_log("\nDVC completed successfully.\n")
            self.upload_status.config(text="Report operation and DVC execution completed successfully.")
            self.selected_source.set("")
            self.upload_name.set("")
            self._load_reports()
            self._append_dvc_log("\nPDF reports list refreshed successfully.\n")

            messagebox.showinfo(
                "PDF Reports",
                "The report operation completed successfully.\n\nDVC stage load_reports was executed.",
                parent=self,
            )

        else:
            self.upload_status.config(text=f"DVC failed with exit code {return_code}.")
            self._append_dvc_log(f"\nDVC failed. Exit code: {return_code}\n")
            self._set_report_action_controls(True)
            messagebox.showerror(
                "DVC Error",
                f"DVC execution failed with exit code {return_code}.\nCheck the execution logs.",
                parent=self,
            )

    def _on_dvc_error(self, error):

        self.dvc_running = False
        self._set_upload_controls(True)
        self._set_report_action_controls(True)
        self.upload_status.config(text="An error occurred while launching DVC.")
        self._append_dvc_log(f"\nExecution error: {error}\n")
        messagebox.showerror("DVC Execution Error", error, parent=self)

    # ========================================================
    # SUMMARY CARDS (compactes)
    # ========================================================

    def _build_summary_cards(self):

        self.summary_frame = tk.Frame(self, bg=self.colors["background"])
        self.summary_frame.pack(fill="x", pady=(0, 6))

        self.summary_values = {}

        cards = [
            ("Total", "total"),
            ("Valid", "valid"),
            ("Invalid", "invalid"),
            ("Duplicates", "duplicates"),
        ]

        for index, (label, key) in enumerate(cards):
            card = tk.Frame(
                self.summary_frame,
                bg=self.colors["surface"],
                highlightbackground=self.colors["border"],
                highlightthickness=1,
                padx=10,
                pady=5,
            )
            card.pack(side="left", fill="both", expand=True, padx=(0 if index == 0 else 8, 0))

            tk.Label(
                card,
                text=label.upper(),
                bg=self.colors["surface"],
                fg=self.colors["muted"],
                font=("Segoe UI", 7, "bold"),
            ).pack(anchor="w")

            value = tk.Label(
                card,
                text="—",
                bg=self.colors["surface"],
                fg=self.colors["text"],
                font=("Segoe UI", 13, "bold"),
            )
            value.pack(anchor="w", pady=(1, 0))

            self.summary_values[key] = value

    # ========================================================
    # FILTERS (compacts)
    # ========================================================

    def _build_filters(self):

        filters = tk.Frame(self, bg=self.colors["background"])
        filters.pack(fill="x", pady=(0, 6))

        tk.Label(
            filters,
            text="Category",
            bg=self.colors["background"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 6))

        self.category_combo = ttk.Combobox(
            filters,
            values=["all", "valid", "invalid", "duplicates", "staging"],
            state="readonly",
            width=14,
            style="Reports.TCombobox",
            font=("Segoe UI", 8),
        )
        self.category_combo.set("all")
        self.category_combo.pack(side="left")
        self.category_combo.bind("<<ComboboxSelected>>", self._on_category_changed)

        tk.Label(
            filters,
            text="Search",
            bg=self.colors["background"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(16, 6))

        search_entry = tk.Entry(
            filters,
            textvariable=self.search_value,
            bg=self.colors["surface"],
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            relief="flat",
            font=("Segoe UI", 8),
            width=26,
        )
        search_entry.pack(side="left", ipady=3)
        search_entry.bind("<KeyRelease>", lambda event: self._refresh_table())

        self.refresh_button = tk.Button(
            filters,
            text="Refresh",
            command=self._load_reports,
            bg=self.colors["primary"],
            fg="#FFFFFF",
            activebackground=self.colors["primary_hover"],
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=12,
            pady=3,
            cursor="hand2",
            font=("Segoe UI", 8, "bold"),
        )
        self.refresh_button.pack(side="right")

    # ========================================================
    # REPORTS TABLE
    # ========================================================

    def _build_reports_table(self):

        container = tk.Frame(
            self,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
        )
        container.pack(fill="both", expand=True, pady=(0, 6))

        title_bar = tk.Frame(container, bg=self.colors["surface"])
        title_bar.pack(fill="x", padx=10, pady=4)

        tk.Label(
            title_bar,
            text="REPORT LIBRARY",
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

        self.results_label = tk.Label(
            title_bar,
            text="0 reports",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8),
        )
        self.results_label.pack(side="right")

        table_frame = tk.Frame(container, bg=self.colors["surface"])
        table_frame.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        columns = ("name", "category", "size", "location")

        self.tree = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            style="Reports.Treeview",
            selectmode="browse",
            height=22,
        )

        self.tree.heading("name", text="FILE NAME")
        self.tree.heading("category", text="CATEGORY")
        self.tree.heading("size", text="SIZE")
        self.tree.heading("location", text="FILE STATUS")

        self.tree.column("name", width=240, minwidth=150)
        self.tree.column("category", width=110, anchor="center")
        self.tree.column("size", width=100, anchor="center")
        self.tree.column("location", width=130, anchor="center")

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.tree.bind("<<TreeviewSelect>>", self._on_report_selected)

    # ========================================================
    # DETAILS PANEL (compact, ancré en bas)
    # ========================================================

    def _build_details_panel(self):

        details = tk.Frame(
            self,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=10,
            pady=6,
        )
        details.pack(fill="x", side="bottom")

        top_row = tk.Frame(details, bg=self.colors["surface"])
        top_row.pack(fill="x")

        tk.Label(
            top_row,
            text="SELECTED REPORT",
            bg=self.colors["surface"],
            fg=self.colors["primary"],
            font=("Segoe UI", 7, "bold"),
        ).pack(side="left")

        buttons = tk.Frame(top_row, bg=self.colors["surface"])
        buttons.pack(side="right")

        self.open_button = tk.Button(
            buttons,
            text="Open PDF",
            command=self._open_selected_report,
            state="disabled",
            bg=self.colors["primary"],
            fg="#FFFFFF",
            activebackground=self.colors["primary_hover"],
            activeforeground="#FFFFFF",
            disabledforeground=self.colors["muted"],
            relief="flat",
            bd=0,
            padx=12,
            pady=3,
            cursor="hand2",
            font=("Segoe UI", 8, "bold"),
        )
        self.open_button.pack(side="left", padx=(0, 6))

        self.delete_button = tk.Button(
            buttons,
            text="Delete Local PDF",
            command=self._delete_selected_report,
            state="disabled",
            bg="#DC2626",
            fg="#FFFFFF",
            activebackground="#B91C1C",
            activeforeground="#FFFFFF",
            disabledforeground=self.colors["muted"],
            relief="flat",
            bd=0,
            padx=12,
            pady=3,
            cursor="hand2",
            font=("Segoe UI", 8, "bold"),
        )
        self.delete_button.pack(side="left")

        self.detail_name = tk.Label(
            details,
            text="No report selected",
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 10, "bold"),
        )
        self.detail_name.pack(anchor="w", pady=(4, 1))

        self.detail_path = tk.Label(
            details,
            text="Select a report from the list to inspect its details.",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8),
            justify="left",
            wraplength=850,
        )
        self.detail_path.pack(anchor="w")

    # ========================================================
    # LOAD REPORTS
    # ========================================================

    def _load_reports(self):

        if self.dvc_running:
            return

        try:
            self.service.load()
            self._update_summary()
            self._refresh_table()
        except (FileNotFoundError, ValueError, OSError) as error:
            messagebox.showerror("PDF Reports Error", str(error), parent=self)

    def _update_summary(self):

        self.summary_values["total"].config(text=str(self.service.get_total_count()))

        for category in ("valid", "invalid", "duplicates"):
            count = self.service.get_category_count(category)
            self.summary_values[category].config(text=str(count))

    # ========================================================
    # TABLE FILTERING
    # ========================================================

    def _on_category_changed(self, event=None):
        self._refresh_table()

    def _refresh_table(self):

        if self.service.reports_data is None:
            return

        for item in self.tree.get_children():
            self.tree.delete(item)

        category = self.category_combo.get()
        search = self.search_value.get()

        reports = self.service.get_files(category=category, search=search)

        for index, report in enumerate(reports):

            path = self.service.get_file_path(report)

            exists = (
                path is not None
                and path.is_file()
                and path.suffix.lower() == ".pdf"
            )

            status = "Available" if exists else "Missing"
            size = self.service.format_bytes(report.get("size_bytes", 0))

            if exists:
                size = self.service.format_bytes(path.stat().st_size)

            self.tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    report.get("name", "Unknown"),
                    report.get("category", "Unknown"),
                    size,
                    status,
                ),
            )

        self.results_label.config(text=f"{len(reports)} reports")

        self.selected_report = None
        self.detail_name.config(text="No report selected")
        self.detail_path.config(text="Select a report from the list to inspect its details.")
        self.open_button.config(state="disabled")
        self.delete_button.config(state="disabled")

        self.visible_reports = reports

    # ========================================================
    # REPORT SELECTION
    # ========================================================

    def _on_report_selected(self, event=None):

        selection = self.tree.selection()

        if not selection:
            return

        index = int(selection[0])

        if index >= len(self.visible_reports):
            return

        report = self.visible_reports[index]
        self.selected_report = report

        path = self.service.get_file_path(report)

        exists = (
            path is not None
            and path.is_file()
            and path.suffix.lower() == ".pdf"
        )

        self.detail_name.config(text=report.get("name", "Unknown report"))
        self.detail_path.config(
            text=(
                f"Category: {report.get('category', 'Unknown')}   |   "
                f"Path: {path if path else 'Not available'}   |   "
                f"Status: {'Available' if exists else 'File missing or invalid'}"
            )
        )

        self._set_report_action_controls(enabled=not self.dvc_running)

    # ========================================================
    # OPEN LOCAL PDF
    # ========================================================

    def _open_selected_report(self):

        if self.dvc_running:
            return

        if not self.selected_report:
            return

        path = self.service.get_file_path(self.selected_report)

        if (
            path is None
            or not path.is_file()
            or path.suffix.lower() != ".pdf"
        ):
            messagebox.showerror(
                "Cannot open PDF",
                "The selected local PDF file does not exist or is invalid.",
                parent=self,
            )
            return

        try:
            os.startfile(str(path))
        except OSError as error:
            messagebox.showerror(
                "Cannot open PDF",
                f"Windows could not open this file:\n{error}",
                parent=self,
            )