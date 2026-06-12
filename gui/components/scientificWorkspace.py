"""Integrated Screws workspace for FK, IK, Jacobian and manipulability."""

from __future__ import annotations

from queue import Empty, Queue
from threading import Thread
import textwrap
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from core.robotics import (
    ConfigurationAnalysis,
    IKAnalysis,
    RobotSpec,
    analyze_configuration,
    analyze_inverse_kinematics,
    poe_to_khalil,
)
from gui.state import ApplicationState
from gui.utl.style import COLORS, FONTS


class ScientificWorkspace(ttk.Frame):
    """Dense engineering workspace backed by the canonical Screws API."""

    def __init__(self, parent, app_state: ApplicationState):
        super().__init__(parent, style="App.TFrame")
        self.app_state = app_state
        self.robot: RobotSpec = app_state.robot
        self.joint_entries: list[ttk.Entry] = []
        self.current_analysis: ConfigurationAnalysis | None = None
        self.current_ik: IKAnalysis | None = None
        self._ik_resize_job: str | None = None
        self._busy = False

        self._build_layout()
        self.app_state.subscribe_robot(self._on_robot_changed)

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        action_bar = ttk.Frame(self, style="Surface.TFrame", padding=(14, 10))
        action_bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        action_bar.columnconfigure(5, weight=1)

        ttk.Label(action_bar, text="Análisis Screws", style="Surface.Section.TLabel").grid(
            row=0, column=0, padx=(0, 16)
        )
        self.fk_button = ttk.Button(
            action_bar,
            text="Calcular FK",
            style="Primary.TButton",
            command=self.calculate_fk,
        )
        self.fk_button.grid(row=0, column=1, padx=4)
        self.ik_button = ttk.Button(
            action_bar,
            text="Resolver IK",
            style="Secondary.TButton",
            command=self.calculate_ik,
        )
        self.ik_button.grid(row=0, column=2, padx=4)
        ttk.Button(
            action_bar,
            text="Convertir a Khalil",
            style="Secondary.TButton",
            command=self.convert_to_khalil,
        ).grid(row=0, column=3, padx=4)
        ttk.Button(
            action_bar,
            text="Restablecer",
            style="Secondary.TButton",
            command=self.reset_configuration,
        ).grid(row=0, column=4, padx=4)
        self.analysis_state = ttk.Label(
            action_bar,
            text="",
            style="Surface.Muted.TLabel",
        )
        self.analysis_state.grid(row=0, column=5, sticky="e")

        self.panes = ttk.Panedwindow(self, orient="horizontal")
        self.panes.grid(row=1, column=0, sticky="nsew")

        inspector = ttk.Frame(self.panes, style="Surface.TFrame", padding=10, width=390)
        results = ttk.Frame(self.panes, style="Surface.TFrame", padding=10)
        self.panes.add(inspector)
        self.panes.add(results)

        self._build_inspector(inspector)
        self._build_results(results)

    def _build_inspector(self, parent: ttk.Frame) -> None:
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        ttk.Label(parent, text="Inspector del robot", style="Surface.Section.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )

        self.inspector_tabs = ttk.Notebook(parent)
        self.inspector_tabs.grid(row=1, column=0, sticky="nsew")

        self.joints_tab = ttk.Frame(self.inspector_tabs, style="Surface.TFrame", padding=12)
        self.geometry_tab = ttk.Frame(self.inspector_tabs, style="Surface.TFrame", padding=8)
        self.khalil_tab = ttk.Frame(self.inspector_tabs, style="Surface.TFrame", padding=8)
        self.home_tab = ttk.Frame(self.inspector_tabs, style="Surface.TFrame", padding=12)
        self.inspector_tabs.add(self.joints_tab, text="Articulaciones")
        self.inspector_tabs.add(self.geometry_tab, text="Geometría")
        self.inspector_tabs.add(self.khalil_tab, text="Khalil")
        self.inspector_tabs.add(self.home_tab, text="Hst0")

        self.joints_tab.columnconfigure(1, weight=1)

        geometry_columns = ("joint", "px", "py", "pz", "wx", "wy", "wz")
        self.geometry_tree = ttk.Treeview(
            self.geometry_tab,
            columns=geometry_columns,
            show="headings",
            height=10,
        )
        for column in geometry_columns:
            self.geometry_tree.heading(column, text=column.upper())
            self.geometry_tree.column(column, width=58, anchor="center", stretch=True)
        self.geometry_tree.pack(fill="both", expand=True)

        self.khalil_tab.rowconfigure(1, weight=1)
        self.khalil_tab.columnconfigure(0, weight=1)
        self.khalil_status = ttk.Label(
            self.khalil_tab,
            text="Conversión pendiente",
            style="Surface.Muted.TLabel",
            wraplength=340,
        )
        self.khalil_status.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        khalil_columns = ("joint", "sigma", "alpha", "d", "theta", "r")
        self.khalil_tree = ttk.Treeview(
            self.khalil_tab,
            columns=khalil_columns,
            show="headings",
            height=9,
        )
        for column in khalil_columns:
            self.khalil_tree.heading(column, text=column.upper())
            self.khalil_tree.column(column, width=62, anchor="center", stretch=True)
        self.khalil_tree.grid(row=1, column=0, sticky="nsew")

        self.home_text = tk.Text(
            self.home_tab,
            height=10,
            wrap="none",
            font=FONTS["matrix"],
            background=COLORS["matrix"],
            foreground=COLORS["text"],
            relief="flat",
            padx=10,
            pady=10,
        )
        self.home_text.pack(fill="both", expand=True)
        self.home_text.configure(state="disabled")

    def _build_results(self, parent: ttk.Frame) -> None:
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        ttk.Label(parent, text="Resultados científicos", style="Surface.Section.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )

        self.result_tabs = ttk.Notebook(parent)
        self.result_tabs.grid(row=1, column=0, sticky="nsew")

        self.summary_tab = ttk.Frame(self.result_tabs, style="Surface.TFrame", padding=10)
        self.ik_tab = ttk.Frame(self.result_tabs, style="Surface.TFrame", padding=10)
        self.ik_charts_tab = ttk.Frame(
            self.result_tabs,
            style="Surface.TFrame",
            padding=10,
        )
        self.jacobian_tab = ttk.Frame(self.result_tabs, style="Surface.TFrame", padding=10)
        self.manipulability_tab = ttk.Frame(self.result_tabs, style="Surface.TFrame", padding=10)
        self.log_tab = ttk.Frame(self.result_tabs, style="Surface.TFrame", padding=10)
        self.result_tabs.add(self.summary_tab, text="Resumen")
        self.result_tabs.add(self.ik_tab, text="IK")
        self.result_tabs.add(self.ik_charts_tab, text="Gráficos IK")
        self.result_tabs.add(self.jacobian_tab, text="Jacobiano")
        self.result_tabs.add(self.manipulability_tab, text="Manipulabilidad")
        self.result_tabs.add(self.log_tab, text="Log")

        self._build_summary_tab()
        self._build_ik_tab()
        self._build_ik_charts_tab()
        self._build_jacobian_tab()
        self._build_manipulability_tab()
        self._build_log_tab()

    def _build_summary_tab(self) -> None:
        self.summary_tab.rowconfigure(1, weight=1)
        self.summary_tab.columnconfigure(0, weight=1)

        metrics = ttk.Frame(self.summary_tab, style="Surface.TFrame")
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for column in range(4):
            metrics.columnconfigure(column, weight=1)

        self.position_label = self._metric(metrics, 0, "TCP", "x=0  y=0  z=0")
        self.manip_label = self._metric(metrics, 1, "Manipulabilidad", "0")
        self.dimension_label = self._metric(metrics, 2, "Dimensión efectiva", "0")
        self.frame_label = self._metric(metrics, 3, "Marco", "space")

        self.robot_figure = Figure(figsize=(7, 4.8), dpi=100, facecolor=COLORS["surface"])
        self.robot_axis = self.robot_figure.add_subplot(111, projection="3d")
        self.robot_canvas = FigureCanvasTkAgg(self.robot_figure, master=self.summary_tab)
        self.robot_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")

    def _metric(self, parent: ttk.Frame, column: int, title: str, value: str) -> ttk.Label:
        frame = ttk.Frame(parent, style="Surface.TFrame", padding=(10, 5))
        frame.grid(row=0, column=column, sticky="ew", padx=3)
        ttk.Label(frame, text=title, style="Surface.Muted.TLabel").pack(anchor="w")
        label = ttk.Label(frame, text=value, style="Surface.Section.TLabel")
        label.pack(anchor="w")
        return label

    def _build_ik_tab(self) -> None:
        self.ik_tab.rowconfigure(0, weight=1)
        self.ik_tab.columnconfigure(0, weight=1)

        self.ik_tree = ttk.Treeview(self.ik_tab, show="headings")
        self.ik_tree.grid(row=0, column=0, sticky="nsew")
        y_scrollbar = ttk.Scrollbar(
            self.ik_tab,
            orient="vertical",
            command=self.ik_tree.yview,
        )
        y_scrollbar.grid(row=0, column=1, sticky="ns")
        x_scrollbar = ttk.Scrollbar(
            self.ik_tab,
            orient="horizontal",
            command=self.ik_tree.xview,
        )
        x_scrollbar.grid(row=1, column=0, sticky="ew")
        self.ik_tree.configure(
            yscrollcommand=y_scrollbar.set,
            xscrollcommand=x_scrollbar.set,
        )

    def _build_ik_charts_tab(self) -> None:
        self.ik_charts_tab.rowconfigure(0, weight=1)
        self.ik_charts_tab.columnconfigure(0, weight=1)

        self.ik_figure = Figure(figsize=(7, 5), dpi=100, facecolor=COLORS["surface"])
        self.ik_error_axis = self.ik_figure.add_subplot(211)
        self.ik_manip_axis = self.ik_figure.add_subplot(
            212,
            sharex=self.ik_error_axis,
        )
        self.ik_axis = self.ik_error_axis
        self.ik_canvas = FigureCanvasTkAgg(
            self.ik_figure,
            master=self.ik_charts_tab,
        )
        self.ik_canvas.get_tk_widget().grid(
            row=0,
            column=0,
            sticky="nsew",
        )
        self.ik_canvas.get_tk_widget().bind(
            "<Configure>",
            self._schedule_ik_chart_layout,
            add="+",
        )

    def _build_jacobian_tab(self) -> None:
        self.jacobian_text = tk.Text(
            self.jacobian_tab,
            wrap="none",
            font=FONTS["matrix"],
            background=COLORS["matrix"],
            foreground=COLORS["text"],
            relief="flat",
            padx=12,
            pady=12,
        )
        y_scroll = ttk.Scrollbar(self.jacobian_tab, orient="vertical", command=self.jacobian_text.yview)
        x_scroll = ttk.Scrollbar(self.jacobian_tab, orient="horizontal", command=self.jacobian_text.xview)
        self.jacobian_text.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        self.jacobian_text.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.jacobian_tab.rowconfigure(0, weight=1)
        self.jacobian_tab.columnconfigure(0, weight=1)

    def _build_manipulability_tab(self) -> None:
        self.manip_figure = Figure(figsize=(7, 4), dpi=100, facecolor=COLORS["surface"])
        self.manip_axis = self.manip_figure.add_subplot(111)
        self.manip_canvas = FigureCanvasTkAgg(self.manip_figure, master=self.manipulability_tab)
        self.manip_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_log_tab(self) -> None:
        self.log_text = tk.Text(
            self.log_tab,
            wrap="word",
            font=FONTS["matrix"],
            background=COLORS["matrix"],
            foreground=COLORS["text"],
            relief="flat",
            padx=12,
            pady=12,
        )
        self.log_text.pack(fill="both", expand=True)
        self.log_text.tag_configure("success", foreground=COLORS["success"])
        self.log_text.tag_configure("warning", foreground=COLORS["warning"])
        self.log_text.tag_configure("error", foreground=COLORS["danger"])

    def _on_robot_changed(self, robot: RobotSpec) -> None:
        self.robot = robot
        self._populate_joint_inputs()
        self._populate_geometry()
        self._set_matrix_text(self.home_text, robot.hst0)
        self._clear_khalil()
        self._configure_ik_columns()
        self.calculate_fk()

    def _populate_joint_inputs(self) -> None:
        for widget in self.joints_tab.winfo_children():
            widget.destroy()
        self.joint_entries.clear()

        ttk.Label(self.joints_tab, text="Joint", style="Surface.Muted.TLabel").grid(
            row=0, column=0, sticky="w", padx=4, pady=(0, 6)
        )
        ttk.Label(self.joints_tab, text="Valor", style="Surface.Muted.TLabel").grid(
            row=0, column=1, sticky="w", padx=4, pady=(0, 6)
        )
        ttk.Label(self.joints_tab, text="Unidad", style="Surface.Muted.TLabel").grid(
            row=0, column=2, sticky="w", padx=4, pady=(0, 6)
        )

        for i, joint_type in enumerate(self.robot.joint_types):
            ttk.Label(self.joints_tab, text=f"q{i + 1} ({joint_type})").grid(
                row=i + 1, column=0, sticky="w", padx=4, pady=4
            )
            entry = ttk.Entry(self.joints_tab)
            entry.insert(0, "0.0")
            entry.grid(row=i + 1, column=1, sticky="ew", padx=4, pady=4)
            entry.bind("<Return>", lambda _event: self.calculate_fk())
            self.joint_entries.append(entry)
            ttk.Label(
                self.joints_tab,
                text="rad" if joint_type == "R" else "m",
                style="Surface.Muted.TLabel",
            ).grid(row=i + 1, column=2, sticky="w", padx=4)

    def _populate_geometry(self) -> None:
        self.geometry_tree.delete(*self.geometry_tree.get_children())
        for i in range(self.robot.dof):
            values = [f"q{i + 1}"]
            values.extend(f"{value:.4f}" for value in self.robot.points[:, i])
            values.extend(f"{value:.4f}" for value in self.robot.axes[:, i])
            self.geometry_tree.insert("", "end", values=values)

    def _configure_ik_columns(self) -> None:
        columns = [f"q{i + 1}" for i in range(self.robot.dof)]
        columns.extend(["pos_error", "rot_error", "manip", "status"])
        self.ik_tree.configure(columns=columns)
        for column in columns:
            self.ik_tree.heading(column, text=column.replace("_", " ").upper())
            if column.startswith("q"):
                width = 78
            elif column == "status":
                width = 128
            else:
                width = 116
            self.ik_tree.column(
                column,
                width=width,
                minwidth=width,
                anchor="center",
                stretch=False,
            )
        self.ik_tree.delete(*self.ik_tree.get_children())

    def _read_q(self) -> np.ndarray:
        values = []
        for i, entry in enumerate(self.joint_entries):
            try:
                entry.configure(style="TEntry")
                values.append(float(entry.get()))
            except ValueError as exc:
                entry.configure(style="Invalid.TEntry")
                raise ValueError(f"q{i + 1} no es numérico") from exc
        return np.asarray(values, dtype=float)

    def reset_configuration(self) -> None:
        for entry in self.joint_entries:
            entry.delete(0, tk.END)
            entry.insert(0, "0.0")
            entry.configure(style="TEntry")
        self.calculate_fk()

    def calculate_fk(self) -> None:
        try:
            started = time.perf_counter()
            analysis = analyze_configuration(self.robot, self._read_q())
            self._show_configuration(analysis)
            elapsed = time.perf_counter() - started
            self.app_state.set_ready("FK y Jacobiano actualizados", elapsed)
            self.analysis_state.configure(text=f"Actualizado en {elapsed * 1000:.1f} ms")
            self._log("FK, Jacobiano y manipulabilidad actualizados", "success")
        except Exception as exc:
            self.app_state.set_error(str(exc))
            self._log(str(exc), "error")
            messagebox.showerror("Análisis Screws", str(exc), parent=self)

    def calculate_ik(self) -> None:
        if self.current_analysis is None or self._busy:
            return
        target = self.current_analysis.pose.copy()
        self._run_async(
            "Resolviendo cinemática inversa...",
            lambda: analyze_inverse_kinematics(self.robot, target),
            self._show_ik,
        )

    def convert_to_khalil(self) -> None:
        if self._busy:
            return
        self._run_async(
            "Convirtiendo POE a Khalil-Kleinfinger...",
            lambda: poe_to_khalil(self.robot, samples=100, seed=42, tolerance=1e-8),
            self._show_khalil,
        )

    def _run_async(self, message: str, operation, callback) -> None:
        self._busy = True
        self.fk_button.configure(state="disabled")
        self.ik_button.configure(state="disabled")
        self.app_state.set_busy(message)
        started = time.perf_counter()
        events = Queue()

        def worker() -> None:
            try:
                result = operation()
                events.put(("result", result))
            except Exception as exc:
                events.put(("error", exc))

        Thread(target=worker, daemon=True).start()
        self.after(25, self._poll_async, events, callback, started)

    def _poll_async(self, events: Queue, callback, started: float) -> None:
        try:
            kind, payload = events.get_nowait()
        except Empty:
            self.after(25, self._poll_async, events, callback, started)
            return
        if kind == "result":
            self._finish_async(callback, payload, started)
        else:
            self._fail_async(payload)

    def _finish_async(self, callback, result, started: float) -> None:
        self._busy = False
        self.fk_button.configure(state="normal")
        self.ik_button.configure(state="normal")
        callback(result)
        self.app_state.set_ready("Operación completada", time.perf_counter() - started)

    def _fail_async(self, error: Exception) -> None:
        self._busy = False
        self.fk_button.configure(state="normal")
        self.ik_button.configure(state="normal")
        self.app_state.set_error(str(error))
        self._log(str(error), "error")
        messagebox.showerror("Análisis Screws", str(error), parent=self)

    def _show_configuration(self, analysis: ConfigurationAnalysis) -> None:
        self.current_analysis = analysis
        position = analysis.pose[:3, 3]
        self.position_label.configure(
            text=f"x={position[0]:.4f}  y={position[1]:.4f}  z={position[2]:.4f}"
        )
        self.manip_label.configure(text=f"{analysis.manipulability.value:.6g}")
        self.dimension_label.configure(text=str(analysis.manipulability.effective_dimension))
        self.frame_label.configure(text=analysis.manipulability.jacobian_frame)
        self._set_matrix_text(self.jacobian_text, analysis.jacobian)
        self._plot_robot(analysis)
        self._plot_singular_values(analysis)

    def _plot_robot(self, analysis: ConfigurationAnalysis) -> None:
        axis = self.robot_axis
        axis.clear()
        points = analysis.joint_positions
        plot_bounds = [points]
        axis.plot(points[0], points[1], points[2], "-o", color=COLORS["primary"], linewidth=2)
        axis.scatter(
            [points[0, -1]],
            [points[1, -1]],
            [points[2, -1]],
            color=COLORS["danger"],
            s=45,
            label="TCP",
        )
        for i in range(self.robot.dof):
            origin = analysis.joint_axis_origins[:, i]
            direction = analysis.joint_axes[:, i]
            axis.quiver(
                origin[0],
                origin[1],
                origin[2],
                direction[0],
                direction[1],
                direction[2],
                length=0.08,
                color=COLORS["warning"],
                normalize=True,
            )

        guide_label_added = False
        carriage_label_added = False
        lower_limits = self.robot.joint_limits.get("lower")
        upper_limits = self.robot.joint_limits.get("upper")
        for i, joint_type in enumerate(self.robot.joint_types):
            if joint_type.upper() != "P":
                continue

            origin = analysis.joint_axis_origins[:, i]
            direction = analysis.joint_axes[:, i]
            if lower_limits is not None and upper_limits is not None:
                lower = float(lower_limits[i])
                upper = float(upper_limits[i])
                if np.isfinite(lower) and np.isfinite(upper):
                    guide = np.column_stack(
                        (origin + direction * lower, origin + direction * upper)
                    )
                    plot_bounds.append(guide)
                    axis.plot(
                        guide[0],
                        guide[1],
                        guide[2],
                        color=COLORS["muted"],
                        linewidth=2.2,
                        linestyle="--",
                        alpha=0.85,
                        label=None if guide_label_added else "Guía prismática",
                    )
                    guide_label_added = True

            carriage = points[:, i]
            displacement = np.column_stack((origin, carriage))
            plot_bounds.append(displacement)
            axis.plot(
                displacement[0],
                displacement[1],
                displacement[2],
                color=COLORS["primary"],
                linewidth=4,
                solid_capstyle="round",
            )
            axis.scatter(
                [carriage[0]],
                [carriage[1]],
                [carriage[2]],
                color=COLORS["warning"],
                marker="s",
                s=48,
                depthshade=False,
                label=None if carriage_label_added else "Carro prismático",
            )
            carriage_label_added = True

        axis.set_xlabel("X [m]")
        axis.set_ylabel("Y [m]")
        axis.set_zlabel("Z [m]")
        axis.set_title(f"{self.robot.name} · configuración actual", fontsize=10)
        axis.grid(True, alpha=0.25)
        self._equalize_3d(axis, np.column_stack(plot_bounds))
        axis.legend(loc="upper right", fontsize=8)
        self.robot_figure.tight_layout()
        self.robot_canvas.draw_idle()

    @staticmethod
    def _equalize_3d(axis, points: np.ndarray) -> None:
        minimum = np.min(points, axis=1)
        maximum = np.max(points, axis=1)
        center = (minimum + maximum) / 2
        radius = max(float(np.max(maximum - minimum)) / 2, 0.1)
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_zlim(center[2] - radius, center[2] + radius)

    def _plot_singular_values(self, analysis: ConfigurationAnalysis) -> None:
        axis = self.manip_axis
        axis.clear()
        singular_values = analysis.manipulability.singular_values
        axis.bar(
            np.arange(1, len(singular_values) + 1),
            singular_values,
            color=COLORS["primary"],
        )
        axis.axhline(
            analysis.manipulability.tolerance,
            color=COLORS["danger"],
            linestyle="--",
            linewidth=1,
            label="Tolerancia SVD",
        )
        axis.set_title(
            f"Valores singulares · w={analysis.manipulability.value:.6g}",
            fontsize=11,
        )
        axis.set_xlabel("Índice")
        axis.set_ylabel("σ")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="upper right")
        self.manip_figure.tight_layout()
        self.manip_canvas.draw_idle()

    def _show_ik(self, analysis: IKAnalysis) -> None:
        self.current_ik = analysis
        self.ik_tree.delete(*self.ik_tree.get_children())
        for i, solution in enumerate(analysis.solutions):
            values = [f"{value:.6f}" for value in solution]
            values.extend(
                [
                    f"{analysis.position_errors[i]:.3e}",
                    f"{analysis.orientation_errors[i]:.3e}",
                    f"{analysis.manipulability[i]:.5g}",
                    str(analysis.status[i]),
                ]
            )
            tags = ("valid",) if analysis.valid_mask[i] else ("invalid",)
            self.ik_tree.insert("", "end", values=values, tags=tags)
        self.ik_tree.tag_configure("valid", foreground=COLORS["success"])
        self.ik_tree.tag_configure("invalid", foreground=COLORS["danger"])

        error_axis = self.ik_error_axis
        manip_axis = self.ik_manip_axis
        error_axis.clear()
        manip_axis.clear()
        indices = np.arange(1, len(analysis.solutions) + 1)
        bar_colors = [
            COLORS["success"] if valid else COLORS["danger"]
            for valid in analysis.valid_mask
        ]
        error_axis.bar(
            indices,
            analysis.position_errors * 1000.0,
            color=bar_colors,
            width=0.68,
        )
        error_axis.set_title("Error posicional", loc="left", fontsize=9, pad=3)
        error_axis.set_ylabel("mm", fontsize=8, labelpad=5)
        error_axis.yaxis.set_major_formatter(
            FuncFormatter(self._format_scientific_tick)
        )
        error_axis.yaxis.get_offset_text().set_visible(False)
        error_axis.grid(axis="y", alpha=0.22)
        error_axis.tick_params(axis="both", labelsize=8)
        error_axis.tick_params(axis="x", labelbottom=False)

        manip_values, manip_ylabel, manip_title = self._format_manipulability_series(
            analysis.manipulability
        )
        manip_axis.plot(
            indices,
            manip_values,
            color=COLORS["warning"],
            marker="o",
            markersize=4,
            linewidth=1.6,
        )
        self._set_responsive_axis_text(
            manip_axis,
            title=manip_title,
            xlabel="Solución IK",
            ylabel=manip_ylabel,
        )
        manip_axis.yaxis.set_major_formatter(
            FuncFormatter(self._format_scientific_tick)
        )
        manip_axis.yaxis.get_offset_text().set_visible(False)
        manip_axis.grid(axis="y", alpha=0.22)
        manip_axis.tick_params(axis="both", labelsize=8)

        self._set_responsive_axis_text(
            error_axis,
            title="Error posicional",
            ylabel="mm",
        )

        if len(indices):
            tick_step = max(1, int(np.ceil(len(indices) / 10)))
            visible_ticks = indices[::tick_step]
            manip_axis.set_xticks(visible_ticks)
            manip_axis.set_xticklabels([str(int(value)) for value in visible_ticks])
            error_axis.set_xlim(0.35, len(indices) + 0.65)

        self._apply_ik_chart_layout()
        self.ik_canvas.draw_idle()
        self.result_tabs.select(self.ik_tab)
        self._log(
            f"IK: {int(np.sum(analysis.valid_mask))} soluciones válidas de {len(analysis.solutions)}",
            "success",
        )

    @staticmethod
    def _format_manipulability_series(
        values: np.ndarray,
    ) -> tuple[np.ndarray, str, str]:
        """Avoid Matplotlib's opaque offset notation for nearly equal values."""
        series = np.asarray(values, dtype=float)
        finite = series[np.isfinite(series)]
        if finite.size == 0:
            return series, "w", "Manipulabilidad"

        reference = float(np.mean(finite))
        spread = float(np.ptp(finite))
        tiny_relative_spread = spread <= max(abs(reference) * 1e-8, 1e-15)
        if finite.size > 1 and tiny_relative_spread:
            return (
                series - reference,
                "Δw",
                f"Manipulabilidad · Δw respecto a w₀={reference:.10g}",
            )
        return series, "w", "Manipulabilidad"

    @staticmethod
    def _wrap_chart_text(value: str, width_pixels: int) -> str:
        characters = max(18, min(70, int(width_pixels / 8.5)))
        return textwrap.fill(
            value,
            width=characters,
            break_long_words=False,
            break_on_hyphens=False,
        )

    def _set_responsive_axis_text(
        self,
        axis,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
    ) -> None:
        if title is not None:
            axis._responsive_title = title
        if xlabel is not None:
            axis._responsive_xlabel = xlabel
        if ylabel is not None:
            axis._responsive_ylabel = ylabel
        self._wrap_axis_text(axis, self._ik_chart_width())

    def _ik_chart_width(self) -> int:
        widget = self.ik_canvas.get_tk_widget()
        return max(widget.winfo_width(), 420)

    def _wrap_axis_text(self, axis, width_pixels: int) -> None:
        title = getattr(axis, "_responsive_title", axis.get_title())
        xlabel = getattr(axis, "_responsive_xlabel", axis.get_xlabel())
        ylabel = getattr(axis, "_responsive_ylabel", axis.get_ylabel())
        wrapped_title = self._wrap_chart_text(title, width_pixels)
        title_artist = getattr(axis, "_responsive_title_artist", None)
        if title_artist is not None and title_artist in axis.texts:
            title_artist.remove()
        axis._responsive_title_artist = None
        axis.set_title(
            wrapped_title,
            loc="left",
            fontsize=9,
            pad=4,
            wrap=True,
        )
        axis.set_xlabel(
            self._wrap_chart_text(xlabel, width_pixels),
            fontsize=8,
            labelpad=4,
            wrap=True,
        )
        axis.set_ylabel(
            self._wrap_chart_text(ylabel, max(width_pixels // 2, 180)),
            fontsize=8,
            labelpad=5,
            wrap=True,
        )

    def _schedule_ik_chart_layout(self, _event=None) -> None:
        if self._ik_resize_job is not None:
            self.after_cancel(self._ik_resize_job)
        self._ik_resize_job = self.after(80, self._apply_ik_chart_layout)

    def _apply_ik_chart_layout(self) -> None:
        self._ik_resize_job = None
        width = self._ik_chart_width()
        self._wrap_axis_text(self.ik_error_axis, width)
        self._wrap_axis_text(self.ik_manip_axis, width)
        compact = width < 620
        very_compact = width < 500
        self.ik_figure.subplots_adjust(
            left=0.21 if very_compact else (0.17 if compact else 0.13),
            right=0.95 if very_compact else (0.96 if compact else 0.97),
            bottom=0.18 if compact else 0.14,
            top=0.94,
            hspace=0.52 if very_compact else (0.47 if compact else 0.42),
        )
        self.ik_canvas.draw_idle()

    @staticmethod
    def _format_scientific_tick(value: float, _position=None) -> str:
        """Keep scientific notation attached to ticks instead of a floating offset."""
        if abs(value) < 1e-18:
            return "0"
        absolute = abs(value)
        if absolute < 1e-3 or absolute >= 1e4:
            return f"{value:.1e}"
        return f"{value:.6g}"

    def _show_khalil(self, result) -> None:
        model = result.khalil_model
        self.khalil_tree.delete(*self.khalil_tree.get_children())
        if model is None:
            self.khalil_status.configure(text="No se produjo un modelo Khalil")
            return

        for i in range(model.dof):
            self.khalil_tree.insert(
                "",
                "end",
                values=(
                    f"q{i + 1}",
                    int(model.sigma[i]),
                    f"{model.alpha[i]:.6f}",
                    f"{model.d[i]:.6f}",
                    f"{model.theta[i]:.6f}",
                    f"{model.r[i]:.6f}",
                ),
            )

        status = "VALIDADA" if result.validated else "EXPERIMENTAL NO VALIDADA"
        details = (
            f"{status} · pos={result.max_position_error:.3e} m · "
            f"rot={result.max_orientation_error:.3e}"
        )
        if result.ambiguities:
            details += " · Ambigüedades: " + ", ".join(result.ambiguities)
        self.khalil_status.configure(text=details)
        self.app_state.warning.set("" if result.validated else details)
        self.inspector_tabs.select(self.khalil_tab)
        self._log(details, "success" if result.validated else "warning")

    def _clear_khalil(self) -> None:
        self.khalil_tree.delete(*self.khalil_tree.get_children())
        self.khalil_status.configure(text="Conversión pendiente")

    @staticmethod
    def _set_matrix_text(widget: tk.Text, matrix: np.ndarray) -> None:
        lines = [" ".join(f"{value: .8f}" for value in row) for row in np.asarray(matrix)]
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert("1.0", "\n".join(lines))
        widget.configure(state="disabled")

    def _log(self, message: str, tag: str | None = None) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n", tag)
        self.log_text.see(tk.END)


__all__ = ["ScientificWorkspace"]
