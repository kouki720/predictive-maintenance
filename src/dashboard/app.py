
import tkinter as tk
from tkinter import ttk
from src.dashboard.pages.sensor_analytics import SensorAnalyticsPage
from src.dashboard.pages.dataset_explorer import DatasetExplorerPage
from src.dashboard.pages.pdf_reports import PDFReportsPage

class PredictiveMaintenanceApp(tk.Tk):
    """Main desktop application."""

    COLORS = {
        "background": "#0B1120",
        "sidebar": "#111827",
        "surface": "#172033",
        "surface_hover": "#202C42",
        "border": "#263449",
        "primary": "#3B82F6",
        "primary_hover": "#2563EB",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "success": "#22C55E",
    }

    PAGES = {
        "Dataset Explorer": {
            "icon": "▦",
            "description": "Explore and inspect your datasets",
        },
        "PDF Reports": {
            "icon": "▤",
            "description": "Browse validation and processing reports",
        },
        "Sensor Analytics": {
            "icon": "⌁",
            "description": "Analyze sensor behavior and data quality",
        },
    }

    def __init__(self):
        super().__init__()

        self.title("Predictive Maintenance | Dashboard")
        self.geometry("1440x900")
        self.minsize(1100, 700)
        self.configure(bg=self.COLORS["background"])

        self.current_page = None
        self.nav_buttons = {}

        self._configure_styles()
        self._build_layout()
        self.show_page("Dataset Explorer")

    def _configure_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(
            "App.TFrame",
            background=self.COLORS["background"],
        )

        style.configure(
            "Surface.TFrame",
            background=self.COLORS["surface"],
        )

        style.configure(
            "App.TLabel",
            background=self.COLORS["background"],
            foreground=self.COLORS["text"],
            font=("Segoe UI", 10),
        )

        style.configure(
            "Muted.TLabel",
            background=self.COLORS["background"],
            foreground=self.COLORS["muted"],
            font=("Segoe UI", 9),
        )

    def _build_layout(self):
        self.sidebar = tk.Frame(
            self,
            bg=self.COLORS["sidebar"],
            width=245,
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        self.main_area = tk.Frame(
            self,
            bg=self.COLORS["background"],
        )
        self.main_area.pack(
            side="right",
            fill="both",
            expand=True,
        )

        self._build_sidebar()
        self._build_header()

        self.content = tk.Frame(
            self.main_area,
            bg=self.COLORS["background"],
        )
        self.content.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=(10, 25),
        )

    def _build_sidebar(self):
        brand = tk.Frame(
            self.sidebar,
            bg=self.COLORS["sidebar"],
        )
        brand.pack(fill="x", padx=22, pady=(28, 35))

        tk.Label(
            brand,
            text="◈  PREDICTIVE",
            bg=self.COLORS["sidebar"],
            fg=self.COLORS["text"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")

        tk.Label(
            brand,
            text="     MAINTENANCE",
            bg=self.COLORS["sidebar"],
            fg=self.COLORS["primary"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(3, 0))

        tk.Label(
            self.sidebar,
            text="WORKSPACE",
            bg=self.COLORS["sidebar"],
            fg=self.COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=24, pady=(0, 12))

        for page_name, page_info in self.PAGES.items():
            button = tk.Button(
                self.sidebar,
                text=f"  {page_info['icon']}    {page_name}",
                command=lambda name=page_name: self.show_page(name),
                anchor="w",
                relief="flat",
                bd=0,
                padx=12,
                pady=13,
                cursor="hand2",
                bg=self.COLORS["sidebar"],
                fg=self.COLORS["muted"],
                activebackground=self.COLORS["surface_hover"],
                activeforeground=self.COLORS["text"],
                font=("Segoe UI", 10),
            )
            button.pack(fill="x", padx=12, pady=3)

            self.nav_buttons[page_name] = button

        bottom = tk.Frame(
            self.sidebar,
            bg=self.COLORS["sidebar"],
        )
        bottom.pack(side="bottom", fill="x", padx=22, pady=25)

        tk.Frame(
            bottom,
            bg=self.COLORS["border"],
            height=1,
        ).pack(fill="x", pady=(0, 15))

        tk.Label(
            bottom,
            text="PROJECT VERSION",
            bg=self.COLORS["sidebar"],
            fg=self.COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")

        tk.Label(
            bottom,
            text="Predictive Maintenance v1.0",
            bg=self.COLORS["sidebar"],
            fg=self.COLORS["text"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(5, 0))

    def _build_header(self):
        header = tk.Frame(
            self.main_area,
            bg=self.COLORS["background"],
            height=90,
        )
        header.pack(fill="x", padx=30, pady=(20, 5))
        header.pack_propagate(False)

        left = tk.Frame(
            header,
            bg=self.COLORS["background"],
        )
        left.pack(side="left", fill="y")

        self.page_title = tk.Label(
            left,
            text="Dataset Explorer",
            bg=self.COLORS["background"],
            fg=self.COLORS["text"],
            font=("Segoe UI", 21, "bold"),
        )
        self.page_title.pack(anchor="w")

        self.page_description = tk.Label(
            left,
            text="Explore and inspect your datasets",
            bg=self.COLORS["background"],
            fg=self.COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self.page_description.pack(anchor="w", pady=(5, 0))

        status = tk.Frame(
            header,
            bg=self.COLORS["surface"],
            padx=13,
            pady=9,
        )
        status.pack(side="right", pady=12)

        tk.Label(
            status,
            text="●",
            bg=self.COLORS["surface"],
            fg=self.COLORS["success"],
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(0, 7))

        tk.Label(
            status,
            text="Dashboard ready",
            bg=self.COLORS["surface"],
            fg=self.COLORS["text"],
            font=("Segoe UI", 9),
        ).pack(side="left")

    def show_page(self, page_name):
        self.current_page = page_name

        page_info = self.PAGES[page_name]

        self.page_title.config(text=page_name)
        self.page_description.config(
            text=page_info["description"]
        )

        for name, button in self.nav_buttons.items():
            if name == page_name:
                button.config(
                    bg=self.COLORS["primary"],
                    fg="#FFFFFF",
                    activebackground=self.COLORS["primary_hover"],
                    activeforeground="#FFFFFF",
                    font=("Segoe UI", 10, "bold"),
                )
            else:
                button.config(
                    bg=self.COLORS["sidebar"],
                    fg=self.COLORS["muted"],
                    activebackground=self.COLORS["surface_hover"],
                    activeforeground=self.COLORS["text"],
                    font=("Segoe UI", 10),
                )

        for widget in self.content.winfo_children():
            widget.destroy()

        self._render_page(page_name)

    def _render_page(self, page_name):
        """Render the selected dashboard page."""

        if page_name == "Dataset Explorer":
            page = DatasetExplorerPage(
                self.content,
                self.COLORS,
            )
            page.pack(fill="both", expand=True)

        elif page_name == "PDF Reports":
           page = PDFReportsPage(
                self.content,
                self.COLORS,
            )
           page.pack(fill="both", expand=True)

        elif page_name == "Sensor Analytics":
            page = SensorAnalyticsPage(
                self.content,
                self.COLORS,
            )
            page.pack(fill="both", expand=True)

    def _render_placeholder(self, title, description, items):
        heading = tk.Frame(
            self.content,
            bg=self.COLORS["background"],
        )
        heading.pack(fill="x", pady=(15, 20))

        tk.Label(
            heading,
            text=title,
            bg=self.COLORS["background"],
            fg=self.COLORS["text"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")

        tk.Label(
            heading,
            text=description,
            bg=self.COLORS["background"],
            fg=self.COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(7, 0))

        cards = tk.Frame(
            self.content,
            bg=self.COLORS["background"],
        )
        cards.pack(fill="x", pady=10)

        for index, item in enumerate(items):
            card = tk.Frame(
                cards,
                bg=self.COLORS["surface"],
                highlightbackground=self.COLORS["border"],
                highlightthickness=1,
                padx=18,
                pady=20,
            )
            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if index == 0 else 10, 0),
            )

            tk.Label(
                card,
                text=item,
                bg=self.COLORS["surface"],
                fg=self.COLORS["text"],
                font=("Segoe UI", 11, "bold"),
            ).pack(anchor="w")

            tk.Label(
                card,
                text="Awaiting data integration",
                bg=self.COLORS["surface"],
                fg=self.COLORS["muted"],
                font=("Segoe UI", 9),
            ).pack(anchor="w", pady=(12, 0))

        info = tk.Frame(
            self.content,
            bg=self.COLORS["surface"],
            highlightbackground=self.COLORS["border"],
            highlightthickness=1,
            padx=22,
            pady=22,
        )
        info.pack(fill="both", expand=True, pady=(20, 0))

        tk.Label(
            info,
            text="PAGE INITIALIZED",
            bg=self.COLORS["surface"],
            fg=self.COLORS["primary"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

        tk.Label(
            info,
            text="The interface is ready.",
            bg=self.COLORS["surface"],
            fg=self.COLORS["text"],
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w", pady=(12, 5))

        tk.Label(
            info,
            text="The next step is to connect this page to the real project data.",
            bg=self.COLORS["surface"],
            fg=self.COLORS["muted"],
            font=("Segoe UI", 10),
        ).pack(anchor="w")


def run_app():
    app = PredictiveMaintenanceApp()
    app.mainloop()
