"""
ScrewsTab - Interfaz completa para Teoría de Tornillos
Permite configurar robots manualmente o cargar configuraciones predeterminadas.
Calcula FK e IK usando los módulos refactorizados (Fases 1-6).

Author: Hernan Trullo
Date: November 2025
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import numpy as np
from gui.components.baseTab import BaseTab
from controller.controller_screws import Controller_twist


class ScrewsTab(BaseTab):
    """Pestaña para el método de Screws Theory con configuración completa"""
    
    def __init__(self, parent, root):
        self.selected_robot = tk.StringVar(value="PUMA")
        
        # Configuración del robot actual
        self.dof = tk.IntVar(value=6)
        self.joint_types = []  # Lista de StringVar para tipo de articulación (R/P)
        self.points = []  # Lista de Entry widgets para puntos (px, py, pz)
        self.axes = []  # Lista de Entry widgets para ejes (wx, wy, wz)
        self.hst0_entries = []  # Matriz 4x4 de Entry widgets
        self.joint_values = []  # Lista de Entry widgets para valores articulares
        
        super().__init__(parent, root, "screws")
    
    def create_buttons(self):
        """Crea los botones y controles de la interfaz con Notebook de tabs"""
        
        # ============================================================
        # Notebook con pestañas para diferentes configuraciones
        # ============================================================
        self.config_notebook = ttk.Notebook(self.frame_buttons)
        self.config_notebook.grid(row=0, column=0, sticky="nsew", pady=5, padx=5)
        
        # ============================================================
        # TAB 1: Robots Predeterminados
        # ============================================================
        tab_preset = ttk.Frame(self.config_notebook)
        self.config_notebook.add(tab_preset, text="Robots Predeterminados")
        
        # Selector de robot
        ttk.Label(tab_preset, text="Seleccionar Robot:").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        robot_combo = ttk.Combobox(
            tab_preset,
            textvariable=self.selected_robot,
            values=Controller_twist.get_available_robots(),
            state="readonly",
            width=20
        )
        robot_combo.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        robot_combo.bind("<<ComboboxSelected>>", self.on_robot_changed)
        
        # Selector de DOF
        ttk.Label(tab_preset, text="DOF:").grid(row=1, column=0, padx=5, pady=5, sticky="w")
        dof_spinbox = ttk.Spinbox(
            tab_preset,
            from_=2,
            to=8,
            textvariable=self.dof,
            width=10,
            command=self.on_dof_changed
        )
        dof_spinbox.grid(row=1, column=1, padx=5, pady=5, sticky="w")
        
        # Botones para robots predeterminados
        ttk.Button(
            tab_preset,
            text="📥 Cargar Configuración",
            command=self.load_default_config
        ).grid(row=2, column=0, columnspan=2, padx=5, pady=10, sticky="ew")
        
        ttk.Button(
            tab_preset,
            text="🔄 Regenerar Campos",
            command=self.regenerate_fields
        ).grid(row=3, column=0, columnspan=2, padx=5, pady=5, sticky="ew")
        
        # ============================================================
        # TAB 2: Configuración Personalizada (Articulaciones)
        # ============================================================
        self.tab_joints = ttk.Frame(self.config_notebook)
        self.config_notebook.add(self.tab_joints, text="Articulaciones")
        
        # ============================================================
        # TAB 3: Geometría (Puntos y Ejes)
        # ============================================================
        self.tab_geometry = ttk.Frame(self.config_notebook)
        self.config_notebook.add(self.tab_geometry, text="Geometría (p, w)")
        
        # ============================================================
        # TAB 4: Hst0
        # ============================================================
        self.tab_hst0 = ttk.Frame(self.config_notebook)
        self.config_notebook.add(self.tab_hst0, text="Hst0 (Home)")
        
        # Configurar peso de las columnas y filas
        self.frame_buttons.columnconfigure(0, weight=1)
        self.frame_buttons.rowconfigure(0, weight=1)
        
        # Generar campos iniciales
        self.regenerate_fields()
    
    def on_robot_changed(self, event=None):
        """Callback cuando se cambia el robot seleccionado"""
        robot_name = self.selected_robot.get()
        
        # Mapeo de DOF por robot
        robot_dofs = {
            'PUMA': 6,
            'UR': 6,
            'SCARA': 4,
            'ENDO': 5,
            'R700': 5
        }
        
        if robot_name in robot_dofs:
            self.dof.set(robot_dofs[robot_name])
            self.regenerate_fields()
    
    def on_dof_changed(self):
        """Callback cuando se cambia el número de DOF"""
        self.regenerate_fields()
    
    def regenerate_fields(self):
        """Regenera todos los campos de entrada según el DOF actual"""
        n = self.dof.get()
        
        # Limpiar frames
        for widget in self.tab_joints.winfo_children():
            widget.destroy()
        for widget in self.tab_geometry.winfo_children():
            widget.destroy()
        for widget in self.tab_hst0.winfo_children():
            widget.destroy()
        
        # ============================================================
        # TAB 1: Articulaciones y valores (con botones a la derecha)
        # ============================================================
        # Frame izquierdo para la tabla de articulaciones
        frame_joints_left = ttk.Frame(self.tab_joints)
        frame_joints_left.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        
        canvas_joints = tk.Canvas(frame_joints_left)
        scrollbar_joints = ttk.Scrollbar(frame_joints_left, orient="vertical", command=canvas_joints.yview)
        scrollable_joints = ttk.Frame(canvas_joints)
        
        scrollable_joints.bind(
            "<Configure>",
            lambda e: canvas_joints.configure(scrollregion=canvas_joints.bbox("all"))
        )
        
        canvas_joints.create_window((0, 0), window=scrollable_joints, anchor="nw")
        canvas_joints.configure(yscrollcommand=scrollbar_joints.set)
        
        canvas_joints.pack(side="left", fill="both", expand=True)
        scrollbar_joints.pack(side="right", fill="y")
        
        # Frame derecho para los botones de cálculo
        frame_calc_buttons = ttk.LabelFrame(self.tab_joints, text="Cálculos", padding=10)
        frame_calc_buttons.pack(side="right", fill="y", padx=5, pady=5)
        
        ttk.Button(
            frame_calc_buttons,
            text="🧮 Calcular FK",
            command=self.calculate_fk,
            width=15
        ).pack(pady=5, fill="x")
        
        ttk.Button(
            frame_calc_buttons,
            text="🎯 Calcular IK",
            command=self.calculate_ik,
            width=15
        ).pack(pady=5, fill="x")
        
        ttk.Separator(frame_calc_buttons, orient="horizontal").pack(pady=10, fill="x")
        
        ttk.Button(
            frame_calc_buttons,
            text="🗑️ Limpiar Log",
            command=self.clear_log,
            width=15
        ).pack(pady=5, fill="x")
        
        # Headers
        ttk.Label(scrollable_joints, text="Joint", font=("Arial", 9, "bold")).grid(row=0, column=0, padx=5, pady=5)
        ttk.Label(scrollable_joints, text="Tipo", font=("Arial", 9, "bold")).grid(row=0, column=1, padx=5, pady=5)
        ttk.Label(scrollable_joints, text="Valor (rad o m)", font=("Arial", 9, "bold")).grid(row=0, column=2, padx=5, pady=5)
        
        self.joint_types = []
        self.joint_values = []
        
        for i in range(n):
            ttk.Label(scrollable_joints, text=f"q{i+1}").grid(row=i+1, column=0, padx=5, pady=2)
            
            # Tipo de articulación
            jtype = tk.StringVar(value="R")
            self.joint_types.append(jtype)
            type_combo = ttk.Combobox(scrollable_joints, textvariable=jtype, values=["R", "P"], width=5, state="readonly")
            type_combo.grid(row=i+1, column=1, padx=5, pady=2)
            
            # Valor articular
            val_entry = ttk.Entry(scrollable_joints, width=15)
            val_entry.insert(0, "0.0")
            val_entry.grid(row=i+1, column=2, padx=5, pady=2)
            self.joint_values.append(val_entry)
        
        # ============================================================
        # TAB 2: Puntos y Ejes
        # ============================================================
        canvas_geom = tk.Canvas(self.tab_geometry)
        scrollbar_geom = ttk.Scrollbar(self.tab_geometry, orient="vertical", command=canvas_geom.yview)
        scrollable_geom = ttk.Frame(canvas_geom)
        
        scrollable_geom.bind(
            "<Configure>",
            lambda e: canvas_geom.configure(scrollregion=canvas_geom.bbox("all"))
        )
        
        canvas_geom.create_window((0, 0), window=scrollable_geom, anchor="nw")
        canvas_geom.configure(yscrollcommand=scrollbar_geom.set)
        
        canvas_geom.pack(side="left", fill="both", expand=True)
        scrollbar_geom.pack(side="right", fill="y")
        
        # Headers
        ttk.Label(scrollable_geom, text="Joint", font=("Arial", 9, "bold")).grid(row=0, column=0, padx=5, pady=5)
        ttk.Label(scrollable_geom, text="Punto p (x, y, z)", font=("Arial", 9, "bold")).grid(row=0, column=1, columnspan=3, padx=5, pady=5)
        ttk.Label(scrollable_geom, text="Eje w (x, y, z)", font=("Arial", 9, "bold")).grid(row=0, column=4, columnspan=3, padx=5, pady=5)
        
        self.points = []
        self.axes = []
        
        for i in range(n):
            ttk.Label(scrollable_geom, text=f"q{i+1}").grid(row=i+1, column=0, padx=5, pady=2)
            
            # Punto (px, py, pz)
            point_entries = []
            for j in range(3):
                entry = ttk.Entry(scrollable_geom, width=10)
                entry.insert(0, "0.0")
                entry.grid(row=i+1, column=1+j, padx=2, pady=2)
                point_entries.append(entry)
            self.points.append(point_entries)
            
            # Eje (wx, wy, wz)
            axis_entries = []
            for j in range(3):
                entry = ttk.Entry(scrollable_geom, width=10)
                entry.insert(0, "1.0" if j == 2 else "0.0")  # Default: eje Z
                entry.grid(row=i+1, column=4+j, padx=2, pady=2)
                axis_entries.append(entry)
            self.axes.append(axis_entries)
        
        # ============================================================
        # TAB 3: Hst0 (matriz 4x4)
        # ============================================================
        canvas_hst0 = tk.Canvas(self.tab_hst0)
        scrollbar_hst0 = ttk.Scrollbar(self.tab_hst0, orient="vertical", command=canvas_hst0.yview)
        scrollable_hst0 = ttk.Frame(canvas_hst0)
        
        scrollable_hst0.bind(
            "<Configure>",
            lambda e: canvas_hst0.configure(scrollregion=canvas_hst0.bbox("all"))
        )
        
        canvas_hst0.create_window((0, 0), window=scrollable_hst0, anchor="nw")
        canvas_hst0.configure(yscrollcommand=scrollbar_hst0.set)
        
        canvas_hst0.pack(side="left", fill="both", expand=True)
        scrollbar_hst0.pack(side="right", fill="y")
        
        ttk.Label(scrollable_hst0, text="Hst0 - Matriz de transformación home (4x4):", 
                  font=("Arial", 10, "bold")).grid(row=0, column=0, columnspan=4, padx=5, pady=10)
        
        self.hst0_entries = []
        identity = np.eye(4)
        
        for i in range(4):
            row_entries = []
            for j in range(4):
                entry = ttk.Entry(scrollable_hst0, width=12)
                entry.insert(0, f"{identity[i, j]:.4f}")
                entry.grid(row=i+1, column=j, padx=3, pady=3)
                row_entries.append(entry)
            self.hst0_entries.append(row_entries)
        
        # No llamar log_message aquí porque el widget aún no existe
        # self.log_message(f"✓ Campos regenerados para {n} DOF")
    
    def load_default_config(self):
        """Carga la configuración predeterminada del robot seleccionado"""
        robot_name = self.selected_robot.get()
        
        try:
            from core.toolbox.ScrewsTheory.scr.robot_configs import get_robot_config
            
            config = get_robot_config(robot_name)
            n = config.n_joints
            
            # Actualizar DOF si es necesario
            if self.dof.get() != n:
                self.dof.set(n)
                self.regenerate_fields()
            
            # Cargar tipos de articulación
            for i, jtype in enumerate(config.joint_types):
                if i < len(self.joint_types):
                    self.joint_types[i].set(jtype)
            
            # Cargar puntos
            for i in range(n):
                point = config.points[:, i]
                for j in range(3):
                    self.points[i][j].delete(0, tk.END)
                    self.points[i][j].insert(0, f"{point[j]:.6f}")
            
            # Cargar ejes
            for i in range(n):
                axis = config.axes[:, i]
                for j in range(3):
                    self.axes[i][j].delete(0, tk.END)
                    self.axes[i][j].insert(0, f"{axis[j]:.6f}")
            
            # Cargar Hst0
            for i in range(4):
                for j in range(4):
                    self.hst0_entries[i][j].delete(0, tk.END)
                    self.hst0_entries[i][j].insert(0, f"{config.hst0[i, j]:.6f}")
            
            # Establecer valores articulares a 0
            for entry in self.joint_values:
                entry.delete(0, tk.END)
                entry.insert(0, "0.0")
            
            self.log_message(f"✓ Configuración predeterminada de {robot_name} cargada")
            self.log_message(f"  DOF: {n}, Twist: {config.twist.shape}")
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar configuración:\n{str(e)}")
            self.log_message(f"✗ Error cargando config: {str(e)}")
    
    def get_current_config(self):
        """Extrae la configuración actual de los campos de entrada"""
        try:
            n = self.dof.get()
            
            # Puntos (3, n)
            points = np.zeros((3, n))
            for i in range(n):
                for j in range(3):
                    points[j, i] = float(self.points[i][j].get())
            
            # Ejes (3, n)
            axes = np.zeros((3, n))
            for i in range(n):
                for j in range(3):
                    axes[j, i] = float(self.axes[i][j].get())
            
            # Normalizar ejes
            for i in range(n):
                norm = np.linalg.norm(axes[:, i])
                if norm > 1e-6:
                    axes[:, i] /= norm
            
            # Hst0 (4, 4)
            hst0 = np.zeros((4, 4))
            for i in range(4):
                for j in range(4):
                    hst0[i, j] = float(self.hst0_entries[i][j].get())
            
            # Tipos de articulación
            joint_types = [jtype.get() for jtype in self.joint_types]
            
            # Valores articulares
            joint_vals = np.array([float(entry.get()) for entry in self.joint_values])
            
            # Calcular Twist usando joint2twist
            from core.toolbox.ScrewsTheory.scr.screws_utils import joint2twist
            
            twist = np.zeros((6, n))
            for i in range(n):
                # Convertir tipo de articulación: R -> rot, P -> tra
                jtype_for_twist = 'rot' if joint_types[i] == 'R' else 'tra'
                tw = joint2twist(axes[:, i], points[:, i], jtype_for_twist)
                twist[:, i] = tw.flatten()  # joint2twist retorna (6,1), necesitamos (6,)
            
            return {
                'points': points,
                'axes': axes,
                'hst0': hst0,
                'joint_types': joint_types,
                'joint_values': joint_vals,
                'twist': twist,
                'n_joints': n
            }
            
        except ValueError as e:
            messagebox.showerror("Error", f"Valores inválidos en los campos:\n{str(e)}")
            return None
        except Exception as e:
            messagebox.showerror("Error", f"Error extrayendo configuración:\n{str(e)}")
            return None
    
    def calculate_fk(self):
        """Calcula cinemática directa con la configuración actual y muestra en ventana emergente"""
        config = self.get_current_config()
        if config is None:
            return
        
        try:
            from core.toolbox.ScrewsTheory.scr.screws_utils import forward_kinematics_poe
            
            # Construir TwMag correctamente: cada COLUMNA es [twist(6x1); theta]
            joint_values_row = config['joint_values'].reshape(1, -1)  # (1, n)
            TwMag = np.vstack([config['twist'], joint_values_row])  # (7, n)
            
            H_result = forward_kinematics_poe(TwMag) @ config['hst0']
            
            # Extraer posición y orientación
            position = H_result[:3, 3]
            rotation = H_result[:3, :3]
            
            # Crear ventana emergente para resultados
            dialog = tk.Toplevel(self)
            dialog.title(f"Forward Kinematics - {self.selected_robot.get()}")
            dialog.transient(self)
            dialog.grab_set()
            
            # Obtener alto de pantalla y establecer máximo
            screen_height = dialog.winfo_screenheight()
            max_height = int(screen_height * 0.8)  # 80% del alto de pantalla
            dialog.geometry(f"700x{min(600, max_height)}")
            
            # Header
            header_frame = ttk.Frame(dialog)
            header_frame.pack(fill="x", padx=10, pady=10)
            
            ttk.Label(
                header_frame,
                text=f"🤖 Robot: {self.selected_robot.get()}",
                font=("Arial", 12, "bold")
            ).pack(anchor="w")
            
            ttk.Label(
                header_frame,
                text=f"DOF: {config['n_joints']}",
                font=("Arial", 10)
            ).pack(anchor="w")
            
            # Valores de entrada
            input_frame = ttk.LabelFrame(dialog, text="Valores Articulares", padding=10)
            input_frame.pack(fill="x", padx=10, pady=5)
            
            input_text = tk.Text(input_frame, height=6, width=80, font=("Courier", 9))
            input_text.pack(fill="both", expand=True)
            
            for i, (val, jtype) in enumerate(zip(config['joint_values'], config['joint_types'])):
                unit = "rad" if jtype == "R" else "m"
                deg_str = f" ({np.rad2deg(val):>7.3f}°)" if jtype == "R" else ""
                input_text.insert(tk.END, f"  q{i+1} = {val:>10.6f} {unit}{deg_str}\n")
            input_text.config(state="disabled")
            
            # Resultados
            result_frame = ttk.LabelFrame(dialog, text="Resultado - Pose del TCP", padding=10)
            result_frame.pack(fill="both", expand=True, padx=10, pady=5)
            
            result_text = tk.Text(result_frame, height=15, width=80, font=("Courier", 9), wrap="none")
            scrollbar_y = ttk.Scrollbar(result_frame, orient="vertical", command=result_text.yview)
            scrollbar_x = ttk.Scrollbar(result_frame, orient="horizontal", command=result_text.xview)
            result_text.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)
            
            result_text.grid(row=0, column=0, sticky="nsew")
            scrollbar_y.grid(row=0, column=1, sticky="ns")
            scrollbar_x.grid(row=1, column=0, sticky="ew")
            
            result_frame.grid_rowconfigure(0, weight=1)
            result_frame.grid_columnconfigure(0, weight=1)
            
            # Construir mensaje de resultado
            message = "═" * 60 + "\n"
            message += "MATRIZ HOMOGÉNEA H (4x4)\n"
            message += "═" * 60 + "\n"
            for i in range(4):
                message += "  "
                for j in range(4):
                    message += f"{H_result[i, j]:>10.6f}  "
                message += "\n"
            
            message += "\n" + "─" * 60 + "\n"
            message += "POSICIÓN del TCP (m)\n"
            message += "─" * 60 + "\n"
            message += f"  X = {position[0]:>10.6f} m\n"
            message += f"  Y = {position[1]:>10.6f} m\n"
            message += f"  Z = {position[2]:>10.6f} m\n"
            
            message += "\n" + "─" * 60 + "\n"
            message += "ORIENTACIÓN - Matriz de Rotación (3x3)\n"
            message += "─" * 60 + "\n"
            for i in range(3):
                message += "  "
                for j in range(3):
                    message += f"{rotation[i, j]:>10.6f}  "
                message += "\n"
            
            result_text.insert(tk.END, message)
            result_text.config(state="disabled")
            
            # Botones
            button_frame = ttk.Frame(dialog)
            button_frame.pack(fill="x", padx=10, pady=10)
            
            ttk.Button(
                button_frame,
                text="Copiar Resultados",
                command=lambda: self.copy_to_clipboard(message)
            ).pack(side="left", padx=5)
            
            ttk.Button(
                button_frame,
                text="Cerrar",
                command=dialog.destroy
            ).pack(side="right", padx=5)
            
            self.log_message(f"✓ FK calculada correctamente - Pos: [{position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f}]")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en FK:\n{str(e)}")
            self.log_message(f"✗ Error en FK: {str(e)}\n")
    
    def copy_to_clipboard(self, text):
        """Copia texto al portapapeles"""
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        messagebox.showinfo("Copiado", "Resultados copiados al portapapeles")
    
    def calculate_ik(self):
        """Calcula cinemática inversa con la configuración actual y muestra en ventana emergente"""
        config = self.get_current_config()
        if config is None:
            return
        
        try:
            from core.toolbox.ScrewsTheory.scr.screws_utils import forward_kinematics_poe
            from core.toolbox.ScrewsTheory.scr.ik_solvers import solve_ik, filter_valid_solutions
            
            robot_name = self.selected_robot.get()
            
            # Calcular pose objetivo con FK
            joint_values_row = config['joint_values'].reshape(1, -1)  # (1, n)
            TwMag = np.vstack([config['twist'], joint_values_row])  # (7, n)
            H_target = forward_kinematics_poe(TwMag) @ config['hst0']
            
            # Calcular IK
            solutions = solve_ik(robot_name, H_target)
            
            # Filtrar soluciones válidas
            valid_sols, errors = filter_valid_solutions(
                solutions, H_target, robot_name, max_error=1e-3
            )
            
            # Crear ventana emergente para resultados
            dialog = tk.Toplevel(self)
            dialog.title(f"Inverse Kinematics - {robot_name}")
            dialog.transient(self)
            dialog.grab_set()
            
            # Obtener alto de pantalla y establecer máximo
            screen_height = dialog.winfo_screenheight()
            max_height = int(screen_height * 0.85)  # 85% del alto de pantalla
            dialog.geometry(f"800x{min(700, max_height)}")
            
            # Header
            header_frame = ttk.Frame(dialog)
            header_frame.pack(fill="x", padx=10, pady=10)
            
            ttk.Label(
                header_frame,
                text=f"🤖 Robot: {robot_name}",
                font=("Arial", 12, "bold")
            ).pack(anchor="w")
            
            ttk.Label(
                header_frame,
                text=f"Soluciones encontradas: {len(valid_sols)} válidas de {len(solutions)} candidatas",
                font=("Arial", 10)
            ).pack(anchor="w")
            
            # Pose objetivo
            pose_frame = ttk.LabelFrame(dialog, text="Pose Objetivo (desde FK)", padding=10)
            pose_frame.pack(fill="x", padx=10, pady=5)
            
            pose_info_frame = ttk.Frame(pose_frame)
            pose_info_frame.pack(fill="x")
            
            ttk.Label(
                pose_info_frame,
                text=f"Posición: X={H_target[0,3]:.6f}, Y={H_target[1,3]:.6f}, Z={H_target[2,3]:.6f}",
                font=("Courier", 9)
            ).pack(anchor="w")
            
            # Resultados con scrollbar
            result_frame = ttk.LabelFrame(dialog, text="Soluciones IK", padding=10)
            result_frame.pack(fill="both", expand=True, padx=10, pady=5)
            
            result_text = tk.Text(result_frame, height=20, width=90, font=("Courier", 9), wrap="none")
            scrollbar_y = ttk.Scrollbar(result_frame, orient="vertical", command=result_text.yview)
            scrollbar_x = ttk.Scrollbar(result_frame, orient="horizontal", command=result_text.xview)
            result_text.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)
            
            result_text.grid(row=0, column=0, sticky="nsew")
            scrollbar_y.grid(row=0, column=1, sticky="ns")
            scrollbar_x.grid(row=1, column=0, sticky="ew")
            
            result_frame.grid_rowconfigure(0, weight=1)
            result_frame.grid_columnconfigure(0, weight=1)
            
            # Construir mensaje de resultado
            message = ""
            
            if len(valid_sols) > 0:
                for idx, (sol, err) in enumerate(zip(valid_sols, errors), 1):
                    message += "═" * 70 + "\n"
                    message += f"SOLUCIÓN #{idx}  (error = {err*1000:.6f} mm)\n"
                    message += "═" * 70 + "\n"
                    
                    for i, (val, jtype) in enumerate(zip(sol, config['joint_types'])):
                        if jtype == "R":
                            message += f"  q{i+1} = {val:>10.6f} rad    ({np.rad2deg(val):>9.3f}°)\n"
                        else:
                            message += f"  q{i+1} = {val:>10.6f} m\n"
                    message += "\n"
            else:
                message += "⚠️  NO SE ENCONTRARON SOLUCIONES VÁLIDAS\n\n"
                message += "Posibles causas:\n"
                message += "  • La pose objetivo está fuera del espacio de trabajo\n"
                message += "  • Error de posición > 1 mm en todas las soluciones\n"
                message += "  • Configuración singular del robot\n"
            
            result_text.insert(tk.END, message)
            result_text.config(state="disabled")
            
            # Frame inferior con información adicional
            info_frame = ttk.Frame(dialog)
            info_frame.pack(fill="x", padx=10, pady=5)
            
            ttk.Label(
                info_frame,
                text=f"💡 Múltiples soluciones son normales debido a redundancia de codo/muñeca",
                font=("Arial", 9, "italic")
            ).pack(anchor="w")
            
            # Botones
            button_frame = ttk.Frame(dialog)
            button_frame.pack(fill="x", padx=10, pady=10)
            
            if len(valid_sols) > 0:
                ttk.Button(
                    button_frame,
                    text="Copiar Todas las Soluciones",
                    command=lambda: self.copy_to_clipboard(message)
                ).pack(side="left", padx=5)
                
                ttk.Button(
                    button_frame,
                    text="Copiar Mejor Solución",
                    command=lambda: self.copy_to_clipboard(self._format_solution(valid_sols[0], config['joint_types'], errors[0]))
                ).pack(side="left", padx=5)
            
            ttk.Button(
                button_frame,
                text="Cerrar",
                command=dialog.destroy
            ).pack(side="right", padx=5)
            
            self.log_message(f"✓ IK calculada: {len(valid_sols)} soluciones válidas de {len(solutions)} candidatas")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en IK:\n{str(e)}")
            self.log_message(f"✗ Error en IK: {str(e)}\n")
            import traceback
            self.log_message(traceback.format_exc())
    
    def _format_solution(self, sol, joint_types, error):
        """Formatea una solución IK para copiar"""
        message = f"Solución IK (error = {error*1000:.6f} mm)\n"
        message += "─" * 50 + "\n"
        for i, (val, jtype) in enumerate(zip(sol, joint_types)):
            if jtype == "R":
                message += f"q{i+1} = {val:>10.6f} rad    ({np.rad2deg(val):>9.3f}°)\n"
            else:
                message += f"q{i+1} = {val:>10.6f} m\n"
        return message

