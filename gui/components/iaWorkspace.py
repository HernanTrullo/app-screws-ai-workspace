"""Research-oriented IA workflow backed by canonical robot datasets."""

from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from core.datasets import generate_poe_dataset, save_dataset_mat
from core.robotics import RobotSpec, fk_poe
from gui.state import ApplicationState
from gui.utl.style import COLORS, FONTS


class IAWorkspace(ttk.Frame):
    """Dataset, model, training and evaluation workflow in one workspace."""

    def __init__(self, parent, app_state: ApplicationState):
        super().__init__(parent, style="App.TFrame")
        self.app_state = app_state
        self.robot: RobotSpec = app_state.robot
        self.datasets: list[dict] = []
        self.models: list[dict] = []
        self.predictors: dict[tuple[str, bool], object] = {}
        self._async_events: Queue | None = None
        self._busy = False

        self._build_layout()
        self.app_state.subscribe_robot(self._on_robot_changed)
        self.after_idle(self.refresh)

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        actions = ttk.Frame(self, style="Surface.TFrame", padding=(14, 10))
        actions.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        actions.columnconfigure(2, weight=1)
        ttk.Label(actions, text="Flujo de IA", style="Surface.Section.TLabel").grid(
            row=0, column=0, padx=(0, 16)
        )
        ttk.Button(
            actions,
            text="Actualizar registros",
            style="Secondary.TButton",
            command=self.refresh,
        ).grid(row=0, column=1)
        self.context_label = ttk.Label(actions, text="", style="Surface.Muted.TLabel")
        self.context_label.grid(row=0, column=2, sticky="e")

        self.tabs = ttk.Notebook(self)
        self.tabs.grid(row=1, column=0, sticky="nsew")
        self.dataset_tab = ttk.Frame(self.tabs, style="Surface.TFrame", padding=12)
        self.models_tab = ttk.Frame(self.tabs, style="Surface.TFrame", padding=12)
        self.training_tab = ttk.Frame(self.tabs, style="Surface.TFrame", padding=12)
        self.evaluation_tab = ttk.Frame(self.tabs, style="Surface.TFrame", padding=12)
        self.log_tab = ttk.Frame(self.tabs, style="Surface.TFrame", padding=12)
        self.tabs.add(self.dataset_tab, text="Dataset")
        self.tabs.add(self.models_tab, text="Configuración")
        self.tabs.add(self.training_tab, text="Entrenamiento")
        self.tabs.add(self.evaluation_tab, text="Evaluación")
        self.tabs.add(self.log_tab, text="Log")
        self._build_dataset_tab()
        self._build_models_tab()
        self._build_training_tab()
        self._build_evaluation_tab()
        self._build_log_tab()

    def _build_dataset_tab(self) -> None:
        self.dataset_tab.columnconfigure(0, weight=1)
        self.dataset_tab.rowconfigure(2, weight=1)
        controls = ttk.Frame(self.dataset_tab, style="Surface.TFrame")
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ttk.Label(controls, text="Muestras").grid(row=0, column=0, padx=(0, 5))
        self.samples_var = tk.StringVar(value="10000")
        ttk.Spinbox(
            controls,
            from_=10,
            to=10_000_000,
            textvariable=self.samples_var,
            width=12,
        ).grid(row=0, column=1, padx=(0, 12))
        ttk.Label(controls, text="Semilla").grid(row=0, column=2, padx=(0, 5))
        self.seed_var = tk.StringVar(value="42")
        ttk.Spinbox(
            controls, from_=0, to=2_147_483_647, textvariable=self.seed_var, width=10
        ).grid(row=0, column=3, padx=(0, 12))
        self.generate_button = ttk.Button(
            controls,
            text="Generar con POE",
            style="Primary.TButton",
            command=self.generate_dataset,
        )
        self.generate_button.grid(row=0, column=4)

        ttk.Label(
            self.dataset_tab,
            text="Datasets disponibles",
            style="Surface.Section.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 6))
        columns = ("file", "size", "path")
        self.dataset_tree = ttk.Treeview(
            self.dataset_tab, columns=columns, show="headings", selectmode="browse"
        )
        self.dataset_tree.heading("file", text="ARCHIVO")
        self.dataset_tree.heading("size", text="TAMAÑO")
        self.dataset_tree.heading("path", text="RUTA")
        self.dataset_tree.column("file", width=260)
        self.dataset_tree.column("size", width=100, anchor="e")
        self.dataset_tree.column("path", width=520)
        self.dataset_tree.grid(row=2, column=0, sticky="nsew")

    def _build_models_tab(self) -> None:
        self.models_tab.columnconfigure(0, weight=1)
        self.models_tab.rowconfigure(1, weight=1)
        ttk.Label(
            self.models_tab,
            text="Registro de modelos MDN",
            style="Surface.Section.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))
        columns = ("robot", "input", "output", "mixtures", "status", "description")
        self.models_tree = ttk.Treeview(self.models_tab, columns=columns, show="headings")
        headings = {
            "robot": "ROBOT",
            "input": "ENTRADA",
            "output": "SALIDA",
            "mixtures": "MEZCLAS",
            "status": "ESTADO",
            "description": "DESCRIPCIÓN",
        }
        for column in columns:
            self.models_tree.heading(column, text=headings[column])
            self.models_tree.column(
                column,
                width=95 if column != "description" else 360,
                anchor="center" if column != "description" else "w",
            )
        self.models_tree.grid(row=1, column=0, sticky="nsew")
        self.models_tree.tag_configure("valid", foreground=COLORS["success"])
        self.models_tree.tag_configure("invalid", foreground=COLORS["danger"])

    def _build_training_tab(self) -> None:
        self.training_tab.columnconfigure(1, weight=1)
        ttk.Label(
            self.training_tab,
            text="Configuración de entrenamiento",
            style="Surface.Section.TLabel",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        labels = ("Dataset", "Épocas", "Batch size", "Learning rate")
        for row, label in enumerate(labels, start=1):
            ttk.Label(self.training_tab, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 12), pady=6
            )
        self.training_dataset_var = tk.StringVar()
        self.training_dataset = ttk.Combobox(
            self.training_tab,
            textvariable=self.training_dataset_var,
            state="readonly",
        )
        self.training_dataset.grid(row=1, column=1, sticky="ew", pady=6)
        self.epochs_var = tk.StringVar(value="100")
        self.batch_var = tk.StringVar(value="256")
        self.learning_rate_var = tk.StringVar(value="0.001")
        ttk.Spinbox(
            self.training_tab, from_=1, to=10000, textvariable=self.epochs_var
        ).grid(row=2, column=1, sticky="ew", pady=6)
        ttk.Spinbox(
            self.training_tab, from_=1, to=10000, textvariable=self.batch_var
        ).grid(row=3, column=1, sticky="ew", pady=6)
        ttk.Entry(self.training_tab, textvariable=self.learning_rate_var).grid(
            row=4, column=1, sticky="ew", pady=6
        )
        self.train_button = ttk.Button(
            self.training_tab,
            text="Iniciar entrenamiento",
            style="Primary.TButton",
            command=self.train_model,
        )
        self.train_button.grid(row=5, column=1, sticky="e", pady=(14, 0))

    def _build_evaluation_tab(self) -> None:
        self.evaluation_tab.columnconfigure(1, weight=1)
        self.evaluation_tab.rowconfigure(5, weight=1)
        ttk.Label(
            self.evaluation_tab,
            text="Evaluación de IK con modelo registrado",
            style="Surface.Section.TLabel",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        self.target_vars = [tk.StringVar(value="0.0") for _ in range(3)]
        for row, (axis, variable) in enumerate(zip(("x", "y", "z"), self.target_vars), start=1):
            ttk.Label(self.evaluation_tab, text=f"{axis} [m]").grid(
                row=row, column=0, sticky="w", padx=(0, 12), pady=5
            )
            ttk.Entry(self.evaluation_tab, textvariable=variable).grid(
                row=row, column=1, sticky="ew", pady=5
            )

        self.refinement_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            self.evaluation_tab,
            text="Usar refinamiento numérico",
            variable=self.refinement_var,
        ).grid(row=4, column=0, sticky="w", pady=(10, 8))
        self.evaluate_button = ttk.Button(
            self.evaluation_tab,
            text="Evaluar objetivo",
            style="Primary.TButton",
            command=self.evaluate_model,
        )
        self.evaluate_button.grid(row=4, column=1, sticky="e", pady=(10, 8))

        self.evaluation_text = tk.Text(
            self.evaluation_tab,
            wrap="none",
            font=FONTS["matrix"],
            background=COLORS["matrix"],
            foreground=COLORS["text"],
            relief="flat",
            padx=12,
            pady=12,
        )
        self.evaluation_text.grid(row=5, column=0, columnspan=2, sticky="nsew")
        self.evaluation_text.configure(state="disabled")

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

    def _on_robot_changed(self, robot: RobotSpec) -> None:
        self.robot = robot
        model_id = self._model_id(robot)
        self.context_label.configure(text=f"{robot.name} · modelo IA: {model_id}")
        self._set_evaluation(
            f"Robot activo: {robot.name}\n"
            f"Modelo esperado: {model_id}\n"
            "Defina una posición objetivo para evaluar la predicción."
        )

    def refresh(self) -> None:
        self._refresh_datasets()
        self._refresh_models()

    def _refresh_datasets(self) -> None:
        try:
            from controller.controller_ia import get_available_datasets

            self.datasets = get_available_datasets()
        except Exception as exc:
            self.datasets = []
            self._log(f"No fue posible leer datasets: {exc}")

        self.dataset_tree.delete(*self.dataset_tree.get_children())
        for dataset in self.datasets:
            self.dataset_tree.insert(
                "",
                "end",
                values=(
                    dataset["filename"],
                    f"{dataset['size'] / (1024 * 1024):.2f} MB",
                    dataset["path"],
                ),
            )
        names = [dataset["filename"] for dataset in self.datasets]
        self.training_dataset.configure(values=names)
        if names and self.training_dataset_var.get() not in names:
            self.training_dataset_var.set(names[0])

    def _refresh_models(self) -> None:
        try:
            from controller.controller_ia_models import ModelRegistry

            self.models = ModelRegistry().get_models_info()
        except Exception as exc:
            self.models = []
            self._log(f"No fue posible leer el registro de modelos: {exc}")

        self.models_tree.delete(*self.models_tree.get_children())
        for model in self.models:
            valid = bool(model.get("files_valid"))
            self.models_tree.insert(
                "",
                "end",
                values=(
                    model.get("name", ""),
                    model.get("input_dim", "N/A"),
                    model.get("output_dim", "N/A"),
                    model.get("num_mixtures", "N/A"),
                    "LISTO" if valid else "INCOMPLETO",
                    model.get("description", ""),
                ),
                tags=("valid" if valid else "invalid",),
            )
        current = next(
            (model for model in self.models if model.get("name") == self._model_id(self.robot)),
            None,
        )
        self.app_state.model_status.set(
            "Modelo listo" if current and current.get("files_valid") else "Modelo no disponible"
        )

    def generate_dataset(self) -> None:
        if self._busy:
            return
        try:
            samples = int(self.samples_var.get())
            seed = int(self.seed_var.get())
            if samples <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Dataset", "Muestras y semilla deben ser enteros válidos", parent=self
            )
            return

        path = filedialog.asksaveasfilename(
            parent=self,
            title="Guardar dataset POE",
            initialdir=str(Path("data") / "data_articular_cartesiano"),
            initialfile=f"{self.robot.id.lower()}_poe_{samples}.mat",
            defaultextension=".mat",
            filetypes=(("MATLAB", "*.mat"),),
        )
        if not path:
            return
        robot = self.robot

        def operation():
            dataset = generate_poe_dataset(
                robot,
                samples,
                seed,
                progress_callback=lambda progress, _current, _total: self._post_async_event(
                    "progress", progress
                ),
            )
            return save_dataset_mat(path, dataset)

        self._run_async(
            "Generando dataset POE...",
            operation,
            lambda saved_path: self._dataset_generated(saved_path, samples, seed),
        )

    def train_model(self) -> None:
        if self._busy:
            return
        selected = self.training_dataset_var.get()
        dataset = next((item for item in self.datasets if item["filename"] == selected), None)
        if dataset is None:
            messagebox.showerror("Entrenamiento", "Seleccione un dataset válido", parent=self)
            return
        try:
            epochs = int(self.epochs_var.get())
            batch_size = int(self.batch_var.get())
            learning_rate = float(self.learning_rate_var.get())
            if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Entrenamiento", "La configuración de entrenamiento no es válida", parent=self
            )
            return

        def operation():
            from controller.controller_ia import train_model

            return train_model(
                dataset["path"],
                epochs=epochs,
                batch_size=batch_size,
                lr=learning_rate,
                log_callback=lambda message: self._post_async_event("log", message),
            )

        self.tabs.select(self.log_tab)
        self._run_async(
            "Entrenando modelo IA...",
            operation,
            lambda model_path: self._training_finished(model_path),
        )

    def evaluate_model(self) -> None:
        if self._busy:
            return
        try:
            target = np.array([float(variable.get()) for variable in self.target_vars])
        except ValueError:
            messagebox.showerror(
                "Evaluación", "La posición objetivo debe ser numérica", parent=self
            )
            return
        robot = self.robot
        model_id = self._model_id(robot)
        use_refinement = self.refinement_var.get()

        def operation():
            from core.toolbox.IA.src.predictor import create_predictor

            key = (model_id, use_refinement)
            predictor = self.predictors.get(key)
            if predictor is None:
                predictor = create_predictor(
                    model_id,
                    lambda q: fk_poe(robot, q)[:3, 3],
                    use_refinement=use_refinement,
                )
                self.predictors[key] = predictor
            return predictor.predict(target, return_metrics=True)

        self._run_async(
            "Evaluando modelo IA...",
            operation,
            self._show_prediction,
        )

    def _run_async(self, status: str, operation, callback) -> None:
        self._busy = True
        self.generate_button.configure(state="disabled")
        self.train_button.configure(state="disabled")
        self.evaluate_button.configure(state="disabled")
        self.app_state.set_busy(status)
        started = time.perf_counter()
        events = Queue()
        self._async_events = events

        def worker() -> None:
            try:
                result = operation()
                events.put(("result", result))
            except Exception as exc:
                events.put(("error", exc))

        Thread(target=worker, daemon=True).start()
        self.after(25, self._poll_async, events, callback, started)

    def _post_async_event(self, kind: str, payload) -> None:
        if self._async_events is not None:
            self._async_events.put((kind, payload))

    def _poll_async(self, events: Queue, callback, started: float) -> None:
        finished = False
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == "progress":
                    self.app_state.progress.set(float(payload))
                elif kind == "log":
                    self._log(str(payload))
                elif kind == "result":
                    self._finish_async(callback, payload, started)
                    finished = True
                    break
                else:
                    self._fail_async(payload)
                    finished = True
                    break
        except Empty:
            pass
        if not finished:
            self.after(25, self._poll_async, events, callback, started)

    def _finish_async(self, callback, result, started: float) -> None:
        self._busy = False
        self._async_events = None
        self.generate_button.configure(state="normal")
        self.train_button.configure(state="normal")
        self.evaluate_button.configure(state="normal")
        callback(result)
        self.app_state.set_ready("Operación IA completada", time.perf_counter() - started)

    def _fail_async(self, error: Exception) -> None:
        self._busy = False
        self._async_events = None
        self.generate_button.configure(state="normal")
        self.train_button.configure(state="normal")
        self.evaluate_button.configure(state="normal")
        self.app_state.set_error(str(error))
        self._log(f"ERROR: {error}")
        messagebox.showerror("Flujo de IA", str(error), parent=self)

    def _dataset_generated(self, path: Path, samples: int, seed: int) -> None:
        self._log(f"Dataset guardado: {path} · muestras={samples} · semilla={seed}")
        self.refresh()
        self.tabs.select(self.dataset_tab)

    def _training_finished(self, model_path: str) -> None:
        self._log(f"Entrenamiento completado. Modelo: {model_path}")
        self.refresh()

    def _show_prediction(self, result: dict) -> None:
        q = np.asarray(result["q_predicted"])
        lines = [
            "Predicción IK",
            "",
            "q = [" + ", ".join(f"{value:.8f}" for value in q) + "]",
            f"Error inicial: {result['error_initial_mm']:.6e} mm",
            f"Error final: {result['error_final_mm']:.6e} mm",
            f"Tiempo MDN: {result['time_mdn_ms']:.3f} ms",
            f"Tiempo refinamiento: {result['time_refine_ms']:.3f} ms",
            f"Tiempo total: {result['time_total_ms']:.3f} ms",
            f"Refinamiento: {'sí' if result['refinement_used'] else 'no'}",
            f"Estado: {'válido' if result['success'] else 'no convergente'}",
        ]
        self._set_evaluation("\n".join(lines))

    def _set_evaluation(self, value: str) -> None:
        self.evaluation_text.configure(state="normal")
        self.evaluation_text.delete("1.0", tk.END)
        self.evaluation_text.insert("1.0", value)
        self.evaluation_text.configure(state="disabled")

    def _log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)

    @staticmethod
    def _model_id(robot: RobotSpec) -> str:
        return "UR5" if robot.id == "UR" else robot.id


__all__ = ["IAWorkspace"]
