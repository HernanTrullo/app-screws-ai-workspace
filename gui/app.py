"""Main research workbench shell."""

from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from core.robotics import RobotRepository, RobotSpec
from gui.components.iaWorkspace import IAWorkspace
from gui.components.scientificWorkspace import ScientificWorkspace
from gui.components.traditionalWorkspace import TraditionalWorkspace
from gui.state import ApplicationState
from gui.utl.icons import IconRegistry
from gui.utl.style import COLORS, FONTS, StyleAPP


class SettingsWorkspace(ttk.Frame):
    """Small diagnostics surface for the active canonical configuration."""

    def __init__(self, parent, app_state: ApplicationState):
        super().__init__(parent, style="App.TFrame")
        self.app_state = app_state
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        ttk.Label(self, text="Configuración", style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(4, 4)
        )
        ttk.Label(
            self,
            text="Estado del registro canónico y preferencias de la sesión.",
            style="Muted.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(0, 12))

        surface = ttk.Frame(self, style="Surface.TFrame", padding=16)
        surface.grid(row=2, column=0, sticky="nsew")
        surface.columnconfigure(1, weight=1)
        labels = ("Robot", "DOF", "Convención", "Registro", "Tema")
        self.values = []
        for row, label in enumerate(labels):
            ttk.Label(surface, text=label, style="Surface.Muted.TLabel").grid(
                row=row, column=0, sticky="w", padx=(0, 24), pady=7
            )
            value = ttk.Label(surface, text="", style="Surface.Section.TLabel")
            value.grid(row=row, column=1, sticky="w", pady=7)
            self.values.append(value)
        app_state.subscribe_robot(self._on_robot_changed)

    def _on_robot_changed(self, robot: RobotSpec) -> None:
        values = (
            robot.name,
            str(robot.dof),
            robot.convention,
            str(self.app_state.repository.config_path),
            "flatly (claro)",
        )
        for label, value in zip(self.values, values):
            label.configure(text=value)


class App(ttk.Frame):
    """Sidebar shell with a single robot context shared by every workspace."""

    VIEW_TITLES = {
        "screws": "Screws / POE",
        "ia": "Aprendizaje estadístico",
        "traditional": "Khalil-Kleinfinger",
        "settings": "Configuración",
    }

    def __init__(self, root):
        super().__init__(root, style="App.TFrame")
        self.root = root
        self.style = StyleAPP(root)
        self.icons = IconRegistry(root)
        self.app_state = ApplicationState(root)
        self.views: dict[str, ttk.Frame] = {}
        self.nav_buttons: dict[str, ttk.Button] = {}
        self.current_view = ""

        self.root.title("Screws Research Workbench")
        self.root.minsize(1180, 700)
        self.root.geometry("1366x768")
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_shell()
        self.pack(expand=True, fill="both")
        self.show_view("screws")

    def _build_shell(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, minsize=220)

        sidebar = ttk.Frame(self, style="Sidebar.TFrame", width=220, padding=(14, 18))
        sidebar.grid(row=0, column=0, rowspan=3, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.columnconfigure(0, weight=1)
        sidebar.rowconfigure(7, weight=1)
        ttk.Label(sidebar, text="SCREWS", style="Sidebar.Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            sidebar,
            text="Research Workbench",
            style="Sidebar.Muted.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(0, 24))

        items = (
            ("screws", "Screws", "screws"),
            ("ia", "IA", "ai"),
            ("traditional", "Tradicional", "traditional"),
            ("settings", "Configuración", "settings"),
        )
        for row, (view_id, label, icon_name) in enumerate(items, start=2):
            image = self.icons.get(icon_name)
            button = ttk.Button(
                sidebar,
                text=label,
                image=image or "",
                compound="left",
                style="Sidebar.TButton",
                command=lambda selected=view_id: self.show_view(selected),
            )
            button.grid(row=row, column=0, sticky="ew", pady=3)
            self.nav_buttons[view_id] = button

        ttk.Label(
            sidebar,
            text="POE/Screws es la fuente\ncinemática canónica.",
            justify="left",
            style="Sidebar.Muted.TLabel",
        ).grid(row=8, column=0, sticky="sw")

        self._build_topbar()
        self.content = ttk.Frame(self, style="App.TFrame", padding=(12, 10))
        self.content.grid(row=1, column=1, sticky="nsew")
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)
        self._build_statusbar()

    def _build_topbar(self) -> None:
        topbar = ttk.Frame(self, style="Topbar.TFrame", padding=(14, 9))
        topbar.grid(row=0, column=1, sticky="ew")
        topbar.columnconfigure(1, weight=1)
        self.view_title = ttk.Label(topbar, text="", style="Topbar.Title.TLabel")
        self.view_title.grid(row=0, column=0, rowspan=2, sticky="w", padx=(0, 24))

        context = ttk.Frame(topbar, style="Topbar.TFrame")
        context.grid(row=0, column=1, rowspan=2, sticky="e")
        ttk.Label(context, text="Robot", style="Topbar.Muted.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.robot_selector = ttk.Combobox(
            context,
            textvariable=self.app_state.robot_id,
            values=self.app_state.available_robots,
            state="readonly",
            width=12,
        )
        self.robot_selector.grid(row=1, column=0, padx=(0, 14))
        self.robot_selector.bind("<<ComboboxSelected>>", self._select_robot)

        ttk.Label(context, text="DOF", style="Topbar.Muted.TLabel").grid(
            row=0, column=1, sticky="w"
        )
        ttk.Label(context, textvariable=self.app_state.dof, style="Topbar.Value.TLabel").grid(
            row=1, column=1, sticky="w", padx=(0, 14)
        )
        ttk.Label(context, text="Convención", style="Topbar.Muted.TLabel").grid(
            row=0, column=2, sticky="w"
        )
        ttk.Label(
            context,
            textvariable=self.app_state.convention,
            style="Topbar.Value.TLabel",
        ).grid(row=1, column=2, sticky="w", padx=(0, 14))
        ttk.Label(context, text="Modelo", style="Topbar.Muted.TLabel").grid(
            row=0, column=3, sticky="w"
        )
        ttk.Label(
            context,
            textvariable=self.app_state.model_status,
            style="Topbar.Value.TLabel",
        ).grid(row=1, column=3, sticky="w", padx=(0, 14))

        load_icon = self.icons.get("load")
        ttk.Button(
            context,
            text="Cargar",
            image=load_icon or "",
            compound="left",
            style="Secondary.TButton",
            command=self.load_registry,
        ).grid(row=0, column=4, rowspan=2, padx=3)
        save_icon = self.icons.get("save")
        ttk.Button(
            context,
            text="Guardar",
            image=save_icon or "",
            compound="left",
            style="Secondary.TButton",
            command=self.save_robot,
        ).grid(row=0, column=5, rowspan=2, padx=3)

    def _build_statusbar(self) -> None:
        statusbar = ttk.Frame(self, style="Statusbar.TFrame", padding=(12, 6))
        statusbar.grid(row=2, column=1, sticky="ew")
        statusbar.columnconfigure(1, weight=1)
        ttk.Label(
            statusbar,
            textvariable=self.app_state.status,
            style="Statusbar.TLabel",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            statusbar,
            textvariable=self.app_state.warning,
            style="Statusbar.Warning.TLabel",
        ).grid(row=0, column=1, sticky="w", padx=16)
        ttk.Progressbar(
            statusbar,
            variable=self.app_state.progress,
            maximum=100,
            length=150,
        ).grid(row=0, column=2, padx=10)
        ttk.Label(
            statusbar,
            textvariable=self.app_state.elapsed,
            style="Statusbar.TLabel",
        ).grid(row=0, column=3, sticky="e")

    def show_view(self, view_id: str) -> None:
        if view_id == self.current_view:
            return
        if view_id not in self.views:
            factories = {
                "screws": ScientificWorkspace,
                "ia": IAWorkspace,
                "traditional": TraditionalWorkspace,
                "settings": SettingsWorkspace,
            }
            self.views[view_id] = factories[view_id](self.content, self.app_state)
            self.views[view_id].grid(row=0, column=0, sticky="nsew")

        for name, view in self.views.items():
            if name == view_id:
                view.tkraise()
        for name, button in self.nav_buttons.items():
            button.configure(
                style="Sidebar.Active.TButton" if name == view_id else "Sidebar.TButton"
            )
        self.current_view = view_id
        self.view_title.configure(text=self.VIEW_TITLES[view_id])

    def _select_robot(self, _event=None) -> None:
        try:
            self.app_state.set_robot(self.robot_selector.get())
        except Exception as exc:
            messagebox.showerror("Robot", str(exc), parent=self)

    def load_registry(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Cargar registro canónico",
            filetypes=(("JSON", "*.json"),),
        )
        if not path:
            return
        try:
            repository = RobotRepository(path)
            robot_ids = repository.list_robot_ids()
            if not robot_ids:
                raise ValueError("El registro no contiene robots")
            for robot_id in robot_ids:
                errors = repository.validate(robot_id)
                if errors:
                    raise ValueError(f"{robot_id}: " + "; ".join(errors))
            self.app_state.repository = repository
            self.robot_selector.configure(values=robot_ids)
            self.app_state.set_robot(robot_ids[0])
            self.app_state.set_ready(f"Registro cargado: {Path(path).name}")
        except Exception as exc:
            self.app_state.set_error(str(exc))
            messagebox.showerror("Cargar registro", str(exc), parent=self)

    def save_robot(self) -> None:
        robot = self.app_state.robot
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Guardar robot canónico",
            initialfile=f"{robot.id.lower()}_robot.json",
            defaultextension=".json",
            filetypes=(("JSON", "*.json"),),
        )
        if not path:
            return
        data = {
            robot.id: {
                "name": robot.name,
                "description": robot.description,
                "n_joints": robot.dof,
                "joint_types": list(robot.joint_types),
                "points": robot.points.T.tolist(),
                "axes": robot.axes.T.tolist(),
                "hst0": robot.hst0.tolist(),
                "convention": robot.convention,
                "joint_limits": {
                    "lower": robot.joint_limits["lower"].tolist(),
                    "upper": robot.joint_limits["upper"].tolist(),
                },
                "metadata": robot.metadata,
            }
        }
        try:
            Path(path).write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self.app_state.set_ready(f"Robot guardado: {Path(path).name}")
        except Exception as exc:
            self.app_state.set_error(str(exc))
            messagebox.showerror("Guardar robot", str(exc), parent=self)

    def on_close(self) -> None:
        if messagebox.askokcancel("Salir", "¿Desea cerrar la aplicación?", parent=self):
            self.root.destroy()


__all__ = ["App", "SettingsWorkspace"]
