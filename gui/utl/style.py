"""Central visual system for the technical desktop interface."""

from __future__ import annotations

from tkinter import ttk

try:
    import ttkbootstrap as tb
except ImportError:  # pragma: no cover - exercised before optional dependency install
    tb = None


COLORS = {
    "background": "#F4F6F8",
    "surface": "#FFFFFF",
    "surface_alt": "#E9EEF2",
    "text": "#20252B",
    "muted": "#66717C",
    "border": "#CBD3DA",
    "primary": "#176B87",
    "primary_active": "#12556B",
    "success": "#27864B",
    "warning": "#B7791F",
    "danger": "#B42318",
    "selection": "#D9EDF4",
    "matrix": "#F8FAFB",
}

FONTS = {
    "body": ("Segoe UI", 10),
    "body_bold": ("Segoe UI Semibold", 10),
    "section": ("Segoe UI Semibold", 12),
    "title": ("Segoe UI Semibold", 16),
    "small": ("Segoe UI", 9),
    "matrix": ("Consolas", 9),
}


class StyleAPP:
    """Configure ttkbootstrap/ttk with one restrained engineering palette."""

    def __init__(self, root) -> None:
        self.root = root
        if tb is not None:
            try:
                self.style = tb.Style(theme="flatly")
            except Exception:
                self.style = ttk.Style(root)
        else:
            self.style = ttk.Style(root)
            available = self.style.theme_names()
            self.style.theme_use("clam" if "clam" in available else available[0])

        root.configure(background=COLORS["background"])
        self._configure_base()
        self._configure_named_styles()

    def _configure_base(self) -> None:
        style = self.style
        style.configure(
            ".",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=FONTS["body"],
        )
        style.configure("TFrame", background=COLORS["background"])
        style.configure("TLabel", background=COLORS["background"], foreground=COLORS["text"])
        style.configure("TButton", padding=(12, 7), font=FONTS["body_bold"])
        style.configure("TEntry", padding=6)
        style.configure("TCombobox", padding=5)
        style.configure("TSpinbox", padding=5)
        style.configure("TNotebook", background=COLORS["background"], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            padding=(14, 8),
            font=FONTS["body_bold"],
        )
        style.configure(
            "Treeview",
            background=COLORS["surface"],
            fieldbackground=COLORS["surface"],
            foreground=COLORS["text"],
            rowheight=28,
            bordercolor=COLORS["border"],
            font=FONTS["body"],
        )
        style.configure(
            "Treeview.Heading",
            background=COLORS["surface_alt"],
            foreground=COLORS["text"],
            font=FONTS["body_bold"],
            padding=(8, 7),
        )
        style.map(
            "Treeview",
            background=[("selected", COLORS["selection"])],
            foreground=[("selected", COLORS["text"])],
        )
        style.configure(
            "TLabelframe",
            background=COLORS["surface"],
            bordercolor=COLORS["border"],
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "TLabelframe.Label",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            font=FONTS["body_bold"],
        )

    def _configure_named_styles(self) -> None:
        style = self.style
        style.configure("App.TFrame", background=COLORS["background"])
        style.configure("Surface.TFrame", background=COLORS["surface"])
        style.configure("Sidebar.TFrame", background="#17313B")
        style.configure("Topbar.TFrame", background=COLORS["surface"])
        style.configure("Statusbar.TFrame", background=COLORS["surface_alt"])
        style.configure(
            "Topbar.Title.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            font=FONTS["title"],
        )
        style.configure(
            "Topbar.Muted.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["muted"],
            font=FONTS["small"],
        )
        style.configure(
            "Topbar.Value.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            font=FONTS["body_bold"],
        )
        style.configure(
            "Statusbar.TLabel",
            background=COLORS["surface_alt"],
            foreground=COLORS["muted"],
            font=FONTS["small"],
        )
        style.configure(
            "Statusbar.Warning.TLabel",
            background=COLORS["surface_alt"],
            foreground=COLORS["danger"],
            font=FONTS["small"],
        )

        style.configure(
            "Title.TLabel",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=FONTS["title"],
        )
        style.configure(
            "Section.TLabel",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=FONTS["section"],
        )
        style.configure(
            "Surface.Section.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            font=FONTS["section"],
        )
        style.configure(
            "Muted.TLabel",
            background=COLORS["background"],
            foreground=COLORS["muted"],
            font=FONTS["small"],
        )
        style.configure(
            "Surface.Muted.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["muted"],
            font=FONTS["small"],
        )
        style.configure(
            "Sidebar.Title.TLabel",
            background="#17313B",
            foreground="#FFFFFF",
            font=FONTS["section"],
        )
        style.configure(
            "Sidebar.Muted.TLabel",
            background="#17313B",
            foreground="#AFC2CA",
            font=FONTS["small"],
        )

        self._button_style("Primary.TButton", COLORS["primary"], "#FFFFFF", COLORS["primary_active"])
        self._button_style("Secondary.TButton", COLORS["surface_alt"], COLORS["text"], COLORS["border"])
        self._button_style("Danger.TButton", COLORS["danger"], "#FFFFFF", "#8F1C13")
        self._button_style("Success.TButton", COLORS["success"], "#FFFFFF", "#1F6B3C")
        self._button_style("Sidebar.TButton", "#17313B", "#E8F0F3", "#244B5A")
        self._button_style("Sidebar.Active.TButton", COLORS["primary"], "#FFFFFF", COLORS["primary"])

        style.configure("Valid.TEntry", fieldbackground="#F2FBF5", bordercolor=COLORS["success"])
        style.configure("Invalid.TEntry", fieldbackground="#FFF1F0", bordercolor=COLORS["danger"])
        style.configure("Valid.TCombobox", fieldbackground="#F2FBF5")
        style.configure("Invalid.TCombobox", fieldbackground="#FFF1F0")
        style.configure("Small.TLabel", background=COLORS["background"], font=FONTS["body"])
        style.configure("Input.TLabel", background=COLORS["surface"], font=FONTS["body"])
        style.configure("InputSmall.TLabel", background=COLORS["surface"], font=FONTS["small"])

    def _button_style(self, name: str, background: str, foreground: str, active: str) -> None:
        self.style.configure(
            name,
            background=background,
            foreground=foreground,
            bordercolor=background,
            padding=(12, 8),
            font=FONTS["body_bold"],
        )
        self.style.map(
            name,
            background=[("pressed", active), ("active", active)],
            foreground=[("disabled", COLORS["muted"])],
        )


__all__ = ["COLORS", "FONTS", "StyleAPP"]
