"""Editable Khalil-Kleinfinger workspace linked to canonical POE."""

from __future__ import annotations

from queue import Empty, Queue
from threading import Thread
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from core.robotics import (
    KhalilModel,
    RobotSpec,
    fk_khalil,
    fk_poe,
    khalil_to_robot_spec,
    poe_to_khalil,
)
from gui.state import ApplicationState
from gui.utl.style import COLORS, FONTS


class TraditionalWorkspace(ttk.Frame):
    """Khalil table, conversion validation and side-by-side FK comparison."""

    def __init__(self, parent, app_state: ApplicationState):
        super().__init__(parent, style="App.TFrame")
        self.app_state = app_state
        self.robot: RobotSpec = app_state.robot
        self.conversion = None
        self.parameter_rows: list[dict[str, tk.StringVar]] = []
        self.q_entries: list[ttk.Entry] = []
        self._busy = False

        self._build_layout()
        self.app_state.subscribe_robot(self._on_robot_changed)

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        actions = ttk.Frame(self, style="Surface.TFrame", padding=(14, 10))
        actions.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        actions.columnconfigure(4, weight=1)
        ttk.Label(actions, text="Khalil-Kleinfinger", style="Surface.Section.TLabel").grid(
            row=0, column=0, padx=(0, 16)
        )
        self.convert_button = ttk.Button(
            actions,
            text="Convertir desde POE",
            style="Primary.TButton",
            command=self.convert_from_poe,
        )
        self.convert_button.grid(row=0, column=1, padx=4)
        self.sync_button = ttk.Button(
            actions,
            text="Sincronizar tabla",
            style="Secondary.TButton",
            command=self.sync_validated_conversion,
            state="disabled",
        )
        self.sync_button.grid(row=0, column=2, padx=4)
        ttk.Button(
            actions,
            text="Validar tabla",
            style="Secondary.TButton",
            command=self.validate_edited_model,
        ).grid(row=0, column=3, padx=4)
        self.validation_label = ttk.Label(
            actions, text="Conversión pendiente", style="Surface.Muted.TLabel"
        )
        self.validation_label.grid(row=0, column=4, sticky="e")

        panes = ttk.Panedwindow(self, orient="horizontal")
        panes.grid(row=1, column=0, sticky="nsew")
        editor = ttk.Frame(panes, style="Surface.TFrame", padding=12, width=620)
        comparison = ttk.Frame(panes, style="Surface.TFrame", padding=12)
        panes.add(editor)
        panes.add(comparison)
        self._build_editor(editor)
        self._build_comparison(comparison)

    def _build_editor(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)
        ttk.Label(parent, text="Parámetros editables", style="Surface.Section.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            parent,
            text="RotX(alpha) · TransX(d) · RotZ(theta) · TransZ(r)",
            style="Surface.Muted.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 10))

        self.table = ttk.Frame(parent, style="Surface.TFrame")
        self.table.grid(row=2, column=0, sticky="nsew")

    def _build_comparison(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(3, weight=1)
        ttk.Label(parent, text="Comparación FK", style="Surface.Section.TLabel").grid(
            row=0, column=0, sticky="w"
        )

        self.q_frame = ttk.Frame(parent, style="Surface.TFrame")
        self.q_frame.grid(row=1, column=0, sticky="ew", pady=(10, 8))

        ttk.Button(
            parent,
            text="Comparar Khalil vs POE",
            style="Primary.TButton",
            command=self.compare_fk,
        ).grid(row=2, column=0, sticky="w", pady=(0, 8))

        self.result_text = tk.Text(
            parent,
            wrap="none",
            font=FONTS["matrix"],
            background=COLORS["matrix"],
            foreground=COLORS["text"],
            relief="flat",
            padx=12,
            pady=12,
        )
        self.result_text.grid(row=3, column=0, sticky="nsew")
        self.result_text.configure(state="disabled")

    def _on_robot_changed(self, robot: RobotSpec) -> None:
        self.robot = robot
        self.conversion = None
        self.sync_button.configure(state="disabled")
        self.validation_label.configure(text="Conversión pendiente")
        self._build_parameter_rows()
        self._build_q_rows()
        self._set_result(
            f"Robot activo: {robot.name}\n"
            f"DOF: {robot.dof}\n"
            "La tabla se sincroniza únicamente después de validar la equivalencia FK."
        )
        self.after_idle(self.convert_from_poe)

    def _build_parameter_rows(self) -> None:
        for child in self.table.winfo_children():
            child.destroy()
        self.parameter_rows.clear()
        headers = ("Joint", "Tipo", "alpha [rad]", "d [m]", "theta [rad]", "r [m]")
        for column, header in enumerate(headers):
            ttk.Label(self.table, text=header, style="Surface.Muted.TLabel").grid(
                row=0, column=column, sticky="ew", padx=3, pady=(0, 6)
            )
            self.table.columnconfigure(column, weight=1 if column > 1 else 0)

        for index, joint_type in enumerate(self.robot.joint_types):
            variables = {
                "type": tk.StringVar(value=joint_type),
                "alpha": tk.StringVar(value=""),
                "d": tk.StringVar(value=""),
                "theta": tk.StringVar(value=""),
                "r": tk.StringVar(value=""),
            }
            self.parameter_rows.append(variables)
            ttk.Label(self.table, text=f"q{index + 1}").grid(
                row=index + 1, column=0, padx=3, pady=4
            )
            ttk.Combobox(
                self.table,
                textvariable=variables["type"],
                values=("R", "P"),
                state="readonly",
                width=5,
            ).grid(row=index + 1, column=1, sticky="ew", padx=3, pady=4)
            for column, key in enumerate(("alpha", "d", "theta", "r"), start=2):
                ttk.Entry(self.table, textvariable=variables[key], width=13).grid(
                    row=index + 1, column=column, sticky="ew", padx=3, pady=4
                )

    def _build_q_rows(self) -> None:
        for child in self.q_frame.winfo_children():
            child.destroy()
        self.q_entries.clear()
        for index, joint_type in enumerate(self.robot.joint_types):
            frame = ttk.Frame(self.q_frame, style="Surface.TFrame")
            frame.grid(row=index // 3, column=index % 3, sticky="ew", padx=(0, 12), pady=4)
            ttk.Label(frame, text=f"q{index + 1} ({'rad' if joint_type == 'R' else 'm'})").pack(
                side="left", padx=(0, 5)
            )
            entry = ttk.Entry(frame, width=10)
            entry.insert(0, "0.0")
            entry.pack(side="left")
            self.q_entries.append(entry)

    def convert_from_poe(self) -> None:
        if self._busy:
            return
        self._run_async(
            "Convirtiendo POE a Khalil-Kleinfinger...",
            lambda: poe_to_khalil(self.robot, samples=100, seed=42, tolerance=1e-8),
            self._show_conversion,
        )

    def sync_validated_conversion(self) -> None:
        if self.conversion is None or not self.conversion.validated:
            return
        self._populate_model(self.conversion.khalil_model)
        self.validation_label.configure(text="Tabla sincronizada con POE")
        self.app_state.warning.set("")

    def validate_edited_model(self) -> None:
        if self._busy:
            return
        try:
            model = self._read_model()
        except ValueError as exc:
            messagebox.showerror("Tabla Khalil", str(exc), parent=self)
            return
        self._run_async(
            "Validando Khalil hacia POE...",
            lambda: khalil_to_robot_spec(model, samples=100, seed=42, tolerance=1e-8),
            self._show_edited_validation,
        )

    def compare_fk(self) -> None:
        try:
            model = self._read_model()
            q = np.array([float(entry.get()) for entry in self.q_entries], dtype=float)
            khalil_pose = fk_khalil(model, q)
            poe_pose = fk_poe(self.robot, q)
            position_error = np.linalg.norm(khalil_pose[:3, 3] - poe_pose[:3, 3])
            orientation_error = np.linalg.norm(
                khalil_pose[:3, :3] - poe_pose[:3, :3], ord="fro"
            )
            self._set_result(
                "FK Khalil\n"
                f"{self._matrix_string(khalil_pose)}\n\n"
                "FK POE / Screws\n"
                f"{self._matrix_string(poe_pose)}\n\n"
                f"Error posición: {position_error:.6e} m\n"
                f"Error orientación: {orientation_error:.6e}"
            )
        except Exception as exc:
            messagebox.showerror("Comparación FK", str(exc), parent=self)

    def _read_model(self) -> KhalilModel:
        if self.conversion is None or self.conversion.khalil_model is None:
            raise ValueError("Primero convierta y valide el robot activo")
        try:
            sigma = np.array(
                [0 if row["type"].get() == "R" else 1 for row in self.parameter_rows],
                dtype=int,
            )
            values = {
                key: np.array([float(row[key].get()) for row in self.parameter_rows])
                for key in ("alpha", "d", "theta", "r")
            }
        except ValueError as exc:
            raise ValueError("Todos los parámetros Khalil deben ser numéricos") from exc

        source = self.conversion.khalil_model
        return KhalilModel(
            id=self.robot.id,
            name=self.robot.name,
            sigma=sigma,
            alpha=values["alpha"],
            d=values["d"],
            theta=values["theta"],
            r=values["r"],
            base_transform=source.base_transform,
            tool_transform=source.tool_transform,
            metadata=source.metadata,
        )

    def _populate_model(self, model: KhalilModel | None) -> None:
        if model is None:
            return
        for index, row in enumerate(self.parameter_rows):
            row["type"].set(model.joint_types[index])
            row["alpha"].set(f"{model.alpha[index]:.10g}")
            row["d"].set(f"{model.d[index]:.10g}")
            row["theta"].set(f"{model.theta[index]:.10g}")
            row["r"].set(f"{model.r[index]:.10g}")

    def _show_conversion(self, result) -> None:
        self.conversion = result
        status = "VALIDADA" if result.validated else "NO VALIDADA"
        message = (
            f"{status} · posición={result.max_position_error:.3e} m · "
            f"orientación={result.max_orientation_error:.3e}"
        )
        if result.ambiguities:
            message += " · " + ", ".join(result.ambiguities)
        self.validation_label.configure(text=message)
        self.sync_button.configure(state="normal" if result.validated else "disabled")
        if result.validated:
            self.sync_validated_conversion()
        else:
            self.app_state.warning.set(message)
        self._set_result(message)

    def _show_edited_validation(self, result) -> None:
        status = "VALIDADA" if result.validated else "NO VALIDADA"
        message = (
            f"Tabla {status}\n"
            f"Error posición: {result.max_position_error:.6e} m\n"
            f"Error orientación: {result.max_orientation_error:.6e}\n"
            f"Muestras: {result.samples}"
        )
        self.validation_label.configure(text=f"Tabla {status}")
        self._set_result(message)
        self.app_state.warning.set("" if result.validated else message)

    def _run_async(self, status: str, operation, callback) -> None:
        self._busy = True
        self.convert_button.configure(state="disabled")
        self.app_state.set_busy(status)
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
        self.convert_button.configure(state="normal")
        callback(result)
        self.app_state.set_ready("Conversión completada", time.perf_counter() - started)

    def _fail_async(self, error: Exception) -> None:
        self._busy = False
        self.convert_button.configure(state="normal")
        self.app_state.set_error(str(error))
        messagebox.showerror("Conversión Khalil", str(error), parent=self)

    def _set_result(self, value: str) -> None:
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", value)
        self.result_text.configure(state="disabled")

    @staticmethod
    def _matrix_string(matrix: np.ndarray) -> str:
        return "\n".join(" ".join(f"{value: .8f}" for value in row) for row in matrix)


__all__ = ["TraditionalWorkspace"]
