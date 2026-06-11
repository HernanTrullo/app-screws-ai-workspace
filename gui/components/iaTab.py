import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from threading import Thread
import time
import numpy as np
import scipy.io as sio
from gui.components.baseTab import BaseTab
from gui.components.messageBox import CopyableMessageBox
from gui.components.datasetDialog import ask_dataset_name, DatasetProgressDialog
from gui.components.validationHelp import ValidationHelpFrame
from controller.controller_screws import Controller_twist
from controller.controller_ia import train_model, get_available_datasets
# Cambio a DH estándar en lugar de Screws
from controller.controller_dataset_dh import (
    generate_dataset_dh_standard as generate_dataset,
    save_dataset,
    generate_recommended_filename,
    detect_symbolic_variables
)
from gui.components.symbolicRangesDialog import ask_symbolic_ranges
from lang import spanish

# Importar sistema de predictores pre-entrenados
from core.toolbox.IA.src.predictor import create_predictor
from controller.controller_ia_models import ModelRegistry


class IATab(BaseTab):
    """Pestaña para el método de Inteligencia Artificial"""
    
    def __init__(self, parent, root):
        super().__init__(parent, root, "ia")
        self.is_training = False
        self.current_predictor = None
        self.current_robot_name = None
        self.model_registry = ModelRegistry()
    
    def create_buttons(self):
        """Crea el sistema de pestañas para organizar las funcionalidades"""
        # Crear notebook (sistema de pestañas) usando grid para compatibilidad con BaseTab
        self.notebook = ttk.Notebook(self.frame_buttons)
        self.notebook.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        
        # Configurar frame_buttons para expandir el notebook
        self.frame_buttons.grid_rowconfigure(0, weight=1)
        self.frame_buttons.grid_columnconfigure(0, weight=1)
        
        # Crear las pestañas
        self.create_fk_tab()
        self.create_pretrained_tab()
        self.create_training_tab()
        self.create_utils_tab()
    
    def create_robot_config_buttons(self):
        """
        Sobrescribe el método de BaseTab para integrar los botones dentro de las pestañas.
        Los botones de cargar/guardar robot ahora están en la pestaña de Utilidades.
        """
        # No hacer nada aquí, los botones están integrados en las pestañas
        pass
    
    def create_fk_tab(self):
        """Pestaña de Cinemática Directa"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📐 Cinemática Directa")
        
        # Frame con scroll
        canvas = tk.Canvas(tab)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Contenido
        ttk.Label(
            scrollable_frame,
            text="Cinemática Directa (FK)",
            font=("Arial", 11, "bold")
        ).pack(pady=10, padx=10)
        
        ttk.Label(
            scrollable_frame,
            text="Calcule la posición cartesiana\na partir de ángulos articulares",
            justify="center"
        ).pack(pady=5, padx=10)
        
        ttk.Button(
            scrollable_frame,
            text="Calcular FK-DH",
            command=self.calculate_fk_dh
        ).pack(pady=10, padx=20, fill="x")
        
        ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15, padx=10)
        
        ttk.Button(
            scrollable_frame,
            text="❓ Ayuda sobre Parámetros DH",
            command=self.show_validation_help
        ).pack(pady=5, padx=20, fill="x")
    
    def create_pretrained_tab(self):
        """Pestaña de Modelos Pre-entrenados"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🤖 Modelos Pre-entrenados")
        
        # Frame con scroll
        canvas = tk.Canvas(tab)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Contenido
        ttk.Label(
            scrollable_frame,
            text="Modelos Pre-entrenados",
            font=("Arial", 11, "bold")
        ).pack(pady=10, padx=10)
        
        ttk.Label(
            scrollable_frame,
            text="Use modelos de IA ya entrenados\npara calcular IK de forma rápida",
            justify="center"
        ).pack(pady=5, padx=10)
        
        # Frame de información del modelo
        info_frame = ttk.LabelFrame(scrollable_frame, text="Modelo Cargado", padding=10)
        info_frame.pack(pady=15, padx=20, fill="x")
        
        self.pretrained_label = ttk.Label(
            info_frame,
            text="Ningún modelo cargado",
            foreground="gray",
            font=("Arial", 9)
        )
        self.pretrained_label.pack()
        
        # Botón de carga
        self.btn_load_pretrained = ttk.Button(
            scrollable_frame,
            text="📂 Cargar Modelo Pre-entrenado",
            command=self.load_pretrained_model
        )
        self.btn_load_pretrained.pack(pady=10, padx=20, fill="x")
        
        # Frame de opciones
        options_frame = ttk.LabelFrame(scrollable_frame, text="Opciones", padding=10)
        options_frame.pack(pady=10, padx=20, fill="x")
        
        self.use_refinement_var = tk.BooleanVar(value=True)
        self.refinement_check = ttk.Checkbutton(
            options_frame,
            text="✓ Usar refinamiento (recomendado)",
            variable=self.use_refinement_var,
            state="disabled"
        )
        self.refinement_check.pack(anchor="w")
        
        ttk.Label(
            options_frame,
            text="El refinamiento mejora la precisión\nde ~10mm a <0.001mm (~200ms extra)",
            font=("Arial", 8),
            foreground="gray"
        ).pack(anchor="w", padx=20, pady=5)
        
        # Botón de predicción
        self.btn_predict_pretrained = ttk.Button(
            scrollable_frame,
            text="🎯 Predecir Cinemática Inversa",
            command=self.predict_with_pretrained,
            state="disabled"
        )
        self.btn_predict_pretrained.pack(pady=15, padx=20, fill="x")
        
        # Información adicional
        ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15, padx=10)
        
        info_text = ttk.Label(
            scrollable_frame,
            text="Modelos disponibles:\n• R700 (5 DOF)\n• PUMA (3 DOF)\n• ENDO (5 DOF)\n• UR5 (6 DOF - parcial)",
            justify="left",
            font=("Arial", 8),
            foreground="gray"
        )
        info_text.pack(pady=10, padx=20)
    
    def create_training_tab(self):
        """Pestaña de Entrenamiento Personalizado"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🎓 Entrenamiento")
        
        # Frame con scroll
        canvas = tk.Canvas(tab)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Contenido
        ttk.Label(
            scrollable_frame,
            text="Entrenamiento Personalizado",
            font=("Arial", 11, "bold")
        ).pack(pady=10, padx=10)
        
        ttk.Label(
            scrollable_frame,
            text="Entrene su propio modelo de IA\ncon configuración personalizada",
            justify="center"
        ).pack(pady=5, padx=10)
        
        # Paso 1: Generar Dataset
        step1_frame = ttk.LabelFrame(scrollable_frame, text="Paso 1: Generar Dataset", padding=15)
        step1_frame.pack(pady=15, padx=20, fill="x")
        
        ttk.Label(
            step1_frame,
            text="Genere datos de entrenamiento\na partir de los parámetros DH",
            font=("Arial", 9)
        ).pack(pady=5)
        
        self.btn_generate_dataset = ttk.Button(
            step1_frame,
            text="🗂 Generar Dataset",
            command=self.generate_dataset_dialog
        )
        self.btn_generate_dataset.pack(pady=10, fill="x")
        
        # Paso 2: Entrenar Modelo
        step2_frame = ttk.LabelFrame(scrollable_frame, text="Paso 2: Entrenar Modelo", padding=15)
        step2_frame.pack(pady=15, padx=20, fill="x")
        
        ttk.Label(
            step2_frame,
            text="Entrene un modelo MDN\ncon el dataset generado",
            font=("Arial", 9)
        ).pack(pady=5)
        
        self.btn_train = ttk.Button(
            step2_frame,
            text="🎓 Entrenar Modelo IA",
            command=self.train_model_ia
        )
        self.btn_train.pack(pady=10, fill="x")
        
        # Paso 3: Predecir
        step3_frame = ttk.LabelFrame(scrollable_frame, text="Paso 3: Usar Modelo", padding=15)
        step3_frame.pack(pady=15, padx=20, fill="x")
        
        ttk.Label(
            step3_frame,
            text="Pruebe el modelo entrenado\npara calcular cinemática inversa",
            font=("Arial", 9)
        ).pack(pady=5)
        
        ttk.Button(
            step3_frame,
            text="🤖 Calcular IK con Modelo Propio",
            command=self.predict_ik_ia
        ).pack(pady=10, fill="x")
        
        # Información adicional
        ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15, padx=10)
        
        info_frame = ttk.Frame(scrollable_frame)
        info_frame.pack(pady=10, padx=20, fill="x")
        
        ttk.Label(
            info_frame,
            text="💡 Recomendaciones:",
            font=("Arial", 9, "bold")
        ).pack(anchor="w")
        
        ttk.Label(
            info_frame,
            text="• Dataset: 100k-500k muestras\n• Épocas: 50-200\n• Batch size: 256-512",
            justify="left",
            font=("Arial", 8),
            foreground="gray"
        ).pack(anchor="w", padx=20, pady=5)
    
    def create_utils_tab(self):
        """Pestaña de Utilidades"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🔧 Utilidades")
        
        # Frame con scroll
        canvas = tk.Canvas(tab)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Contenido
        ttk.Label(
            scrollable_frame,
            text="Utilidades",
            font=("Arial", 11, "bold")
        ).pack(pady=10, padx=10)
        
        # Configuraciones de robots
        config_frame = ttk.LabelFrame(scrollable_frame, text="Configuración de Robots", padding=15)
        config_frame.pack(pady=15, padx=20, fill="x")
        
        ttk.Label(
            config_frame,
            text="Guarde y cargue configuraciones\nde parámetros DH de robots",
            font=("Arial", 9)
        ).pack(pady=5)
        
        ttk.Button(
            config_frame,
            text="📂 Cargar Robot",
            command=self.load_robot_config
        ).pack(pady=5, fill="x")
        
        ttk.Button(
            config_frame,
            text="💾 Guardar Robot",
            command=self.save_robot_config
        ).pack(pady=5, fill="x")
        
        # Limpiar resultados
        util_frame = ttk.LabelFrame(scrollable_frame, text="Gestión de Resultados", padding=15)
        util_frame.pack(pady=15, padx=20, fill="x")
        
        ttk.Label(
            util_frame,
            text="Limpie el área de resultados\npara una mejor visualización",
            font=("Arial", 9)
        ).pack(pady=5)
        
        ttk.Button(
            util_frame,
            text="🗑 Limpiar Resultados",
            command=self.clear_log
        ).pack(pady=10, fill="x")
        
        # Información del sistema
        info_frame = ttk.LabelFrame(scrollable_frame, text="Información del Sistema", padding=15)
        info_frame.pack(pady=15, padx=20, fill="x")
        
        ttk.Button(
            info_frame,
            text="📊 Ver Modelos Disponibles",
            command=self.show_available_models
        ).pack(pady=5, fill="x")
        
        ttk.Button(
            info_frame,
            text="📁 Ver Datasets Generados",
            command=self.show_available_datasets
        ).pack(pady=5, fill="x")
        
        # Acerca de
        ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15, padx=10)
        
        about_frame = ttk.Frame(scrollable_frame)
        about_frame.pack(pady=10, padx=20, fill="x")
        
        ttk.Label(
            about_frame,
            text="Sistema de Cinemática con IA",
            font=("Arial", 9, "bold")
        ).pack()
        
        ttk.Label(
            about_frame,
            text="Modelos MDN con refinamiento\nPrecisión: <0.001mm",
            font=("Arial", 8),
            foreground="gray",
            justify="center"
        ).pack(pady=5)
    
    def show_available_models(self):
        """Muestra información de modelos disponibles"""
        try:
            models = self.model_registry.get_models_info()
            
            info_text = "MODELOS PRE-ENTRENADOS DISPONIBLES\n"
            info_text += "=" * 50 + "\n\n"
            
            for model in models:
                status = "✓ LISTO" if model['files_valid'] else "✗ FALTA ARCHIVO"
                info_text += f"{status} {model['name']}\n"
                info_text += f"  Descripción: {model['description']}\n"
                info_text += f"  Entrada: {model.get('input_dim', 'N/A')} dim | "
                info_text += f"Salida: {model.get('output_dim', 'N/A')} articulaciones\n"
                info_text += f"  Mixturas: {model.get('num_mixtures', 'N/A')} | "
                info_text += f"Hidden: {model.get('hidden_dim', 'N/A')}\n\n"
            
            CopyableMessageBox(self, info_text, size="600x400", title="Modelos Disponibles")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al obtener modelos:\n{str(e)}")
    
    def show_available_datasets(self):
        """Muestra información de datasets generados"""
        try:
            datasets = get_available_datasets()
            
            if not datasets:
                messagebox.showinfo(
                    "Datasets",
                    "No hay datasets generados.\n\n"
                    "Use la pestaña 'Entrenamiento' para generar uno."
                )
                return
            
            info_text = "DATASETS GENERADOS\n"
            info_text += "=" * 50 + "\n\n"
            
            for ds in datasets:
                size_mb = ds['size'] / (1024 * 1024)
                info_text += f"📁 {ds['filename']}\n"
                info_text += f"  Tamaño: {size_mb:.2f} MB\n"
                info_text += f"  Ruta: {ds['path']}\n\n"
            
            CopyableMessageBox(self, info_text, size="600x400", title="Datasets Disponibles")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al obtener datasets:\n{str(e)}")
    
    def calculate_fk_dh(self):
        """Calcula FK usando parámetros DH"""
        params = self.get_parameters_dict()
        if params is None:
            messagebox.showerror(spanish.nombre_app, spanish.error_empty_values)
            return
        
        try:
            self.log_message("Calculando FK-DH...")
            message = Controller_twist.fk_model_dh(params)
            CopyableMessageBox(self, message, size="600x300")
            self.log_message("✓ FK-DH calculada correctamente")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.log_message(f"✗ Error en FK-DH: {str(e)}")
    
    def load_pretrained_model(self):
        """Carga un modelo pre-entrenado del registro"""
        try:
            # Obtener modelos disponibles
            available_models = self.model_registry.get_models_info()
            
            if not available_models:
                messagebox.showwarning(
                    "Sin Modelos",
                    "No hay modelos pre-entrenados disponibles.\n\n"
                    "Los modelos pre-entrenados están en:\n"
                    "data/entrenamientos/"
                )
                return
            
            # Crear diálogo de selección
            dialog = tk.Toplevel(self)
            dialog.title("Cargar Modelo Pre-entrenado")
            dialog.geometry("650x500")
            dialog.transient(self)
            dialog.grab_set()
            
            ttk.Label(
                dialog, 
                text="Seleccione un robot pre-entrenado:",
                font=("Arial", 11, "bold")
            ).pack(pady=10)
            
            # Frame con lista de modelos
            list_frame = ttk.Frame(dialog)
            list_frame.pack(fill="both", expand=True, padx=20, pady=10)
            
            scrollbar = ttk.Scrollbar(list_frame)
            scrollbar.pack(side="right", fill="y")
            
            listbox = tk.Listbox(
                list_frame, 
                yscrollcommand=scrollbar.set, 
                font=("Arial", 10),
                height=8
            )
            listbox.pack(side="left", fill="both", expand=True)
            scrollbar.config(command=listbox.yview)
            
            # Agregar modelos a la lista
            model_names = []
            for model_info in available_models:
                model_names.append(model_info['name'])
                status = "[OK]" if model_info['files_valid'] else "[FALTA ARCHIVO]"
                listbox.insert("end", f"{status} {model_info['name']} - {model_info['description']}")
            
            if model_names:
                listbox.selection_set(0)
            
            # Frame de información
            info_frame = ttk.LabelFrame(dialog, text="Información del Modelo", padding=15)
            info_frame.pack(fill="both", padx=20, pady=10)
            
            info_label = ttk.Label(info_frame, text="", justify="left", font=("Courier", 9))
            info_label.pack()
            
            def on_select(event):
                selection = listbox.curselection()
                if selection:
                    model_name = model_names[selection[0]]
                    try:
                        config = self.model_registry.get_model_config(model_name)
                        validation = self.model_registry.validate_model_files(model_name)
                        
                        arch = config['architecture']
                        info_text = (
                            f"Robot: {config['name']}\n"
                            f"Descripción: {config['description']}\n\n"
                            f"Arquitectura:\n"
                            f"  • Entrada: {arch['input_dim']} dim\n"
                            f"  • Salida: {arch['output_dim']} articulaciones\n"
                            f"  • Mixturas: {arch['num_mixtures']}\n"
                            f"  • Hidden: {arch['hidden_dim']}\n"
                            f"  • Activación: {arch['activation']}\n\n"
                            f"Refinamiento:\n"
                            f"  • Método: {config['refinement']['method']}\n"
                            f"  • Tolerancia: {config['refinement']['tolerance']}\n"
                            f"  • Max iter: {config['refinement']['max_iterations']}\n\n"
                            f"Estado: {'Listo' if validation['valid'] else 'Archivos faltantes'}"
                        )
                        info_label.config(text=info_text)
                    except Exception as e:
                        info_label.config(text=f"Error al leer configuración:\n{str(e)}")
            
            listbox.bind('<<ListboxSelect>>', on_select)
            if model_names:
                on_select(None)
            
            # Botones
            button_frame = ttk.Frame(dialog)
            button_frame.pack(pady=15)
            
            def on_load():
                selection = listbox.curselection()
                if not selection:
                    messagebox.showwarning("Selección", "Por favor seleccione un modelo.")
                    return
                
                model_name = model_names[selection[0]]
                dialog.destroy()
                
                # Cargar modelo
                self.load_model_async(model_name)
            
            ttk.Button(
                button_frame, 
                text="Cargar Modelo", 
                command=on_load,
                width=20
            ).pack(side="left", padx=5)
            
            ttk.Button(
                button_frame, 
                text="Cancelar", 
                command=dialog.destroy,
                width=20
            ).pack(side="left", padx=5)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al listar modelos:\n{str(e)}")
            self.log_message(f"✗ Error al listar modelos: {str(e)}")
    
    def load_model_async(self, robot_name):
        """Carga un modelo de forma asíncrona"""
        self.log_message("=" * 60)
        self.log_message(f"Cargando modelo pre-entrenado: {robot_name}")
        self.log_message("=" * 60)
        
        self.btn_load_pretrained.config(state="disabled")
        self.pretrained_label.config(text="Cargando modelo...", foreground="blue")
        
        def load_task():
            try:
                # Obtener función MGD correspondiente
                mgd_function = self._get_mgd_function(robot_name)
                
                if mgd_function is None:
                    raise ValueError(f"No se encontró función MGD para {robot_name}")
                
                # Crear predictor con refinamiento según checkbox
                use_refinement = self.use_refinement_var.get()
                
                self.log_message(f"Creando predictor (refinamiento: {use_refinement})...")
                predictor = create_predictor(robot_name, mgd_function, use_refinement)
                
                # Obtener info
                info = predictor.get_info()
                
                # Guardar en instancia
                self.current_predictor = predictor
                self.current_robot_name = robot_name
                
                # Actualizar UI
                self.pretrained_label.config(
                    text=f"✓ {robot_name} ({info['input_dim']}→{info['output_dim']}, "
                         f"{info['num_mixtures']} mix)",
                    foreground="green"
                )
                
                self.btn_predict_pretrained.config(state="normal")
                self.refinement_check.config(state="normal")
                
                self.log_message(f"✓ Modelo cargado exitosamente!")
                self.log_message(f"  • Dimensión entrada: {info['input_dim']}")
                self.log_message(f"  • Articulaciones: {info['output_dim']}")
                self.log_message(f"  • Mixturas: {info['num_mixtures']}")
                self.log_message(f"  • Hidden dim: {info['hidden_dim']}")
                self.log_message(f"  • Refinamiento: {use_refinement}")
                self.log_message("=" * 60)
                
            except Exception as e:
                self.log_message(f"✗ Error al cargar modelo: {str(e)}")
                self.pretrained_label.config(text="Error al cargar", foreground="red")
                messagebox.showerror("Error", f"No se pudo cargar el modelo:\n\n{str(e)}")
            
            finally:
                self.btn_load_pretrained.config(state="normal")
        
        Thread(target=load_task, daemon=True).start()
    
    def _get_mgd_function(self, robot_name):
        """Obtiene la función MGD correspondiente al robot"""
        mgd_map = {
            'R700': self._import_mgd_r700,
            'UR5': self._import_mgd_ur5,
            'PUMA': self._import_mgd_puma,
            'ENDO': self._import_mgd_endo
        }
        
        import_func = mgd_map.get(robot_name)
        if import_func:
            return import_func()
        return None
    
    def _import_mgd_r700(self):
        """Importa MGD de R700"""
        try:
            from data.entrenamientos.R700.mgd_r700 import MGD_R700
            return MGD_R700
        except ImportError as e:
            self.log_message(f"✗ Error al importar MGD_R700: {e}")
            return None
    
    def _import_mgd_ur5(self):
        """Importa MGD de UR5 (versión 4 DOF)"""
        try:
            from data.entrenamientos.UR5.mgd_ur5 import MGD_UR5_4DOF
            return MGD_UR5_4DOF
        except ImportError as e:
            self.log_message(f"✗ Error al importar MGD_UR5: {e}")
            return None
    
    def _import_mgd_puma(self):
        """Importa MGD de PUMA"""
        try:
            from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
            return MGD_PUMA
        except ImportError as e:
            self.log_message(f"✗ Error al importar MGD_PUMA: {e}")
            return None
    
    def _import_mgd_endo(self):
        """Importa MGD de ENDO (versión completa)"""
        try:
            from data.entrenamientos.ENDO.mgd_endo import MGD_ENDO_full
            return MGD_ENDO_full
        except ImportError as e:
            self.log_message(f"✗ Error al importar MGD_ENDO: {e}")
            return None
    
    def predict_with_pretrained(self):
        """Predice cinemática inversa con modelo pre-entrenado cargado"""
        if self.current_predictor is None:
            messagebox.showwarning(
                "Sin Modelo",
                "Primero debe cargar un modelo pre-entrenado.\n\n"
                "Use el botón 'Cargar Modelo Pre-entrenado'."
            )
            return
        
        # Crear diálogo para ingresar pose
        dialog = tk.Toplevel(self)
        dialog.title(f"Predicción IK - {self.current_robot_name}")
        dialog.geometry("500x400")
        dialog.transient(self)
        dialog.grab_set()
        
        ttk.Label(
            dialog,
            text=f"Robot: {self.current_robot_name}",
            font=("Arial", 11, "bold")
        ).pack(pady=10)
        
        info = self.current_predictor.get_info()
        ttk.Label(
            dialog,
            text=f"Ingrese pose cartesiana ({info['input_dim']} dimensiones)",
            font=("Arial", 10)
        ).pack(pady=5)
        
        # Frame para entradas
        entries_frame = ttk.Frame(dialog)
        entries_frame.pack(pady=20)
        
        labels = ['X (m)', 'Y (m)', 'Z (m)', 'Rx (rad)', 'Ry (rad)', 'Rz (rad)']
        entries = []
        
        for i in range(info['input_dim']):
            ttk.Label(entries_frame, text=labels[i], width=10).grid(row=i, column=0, padx=5, pady=5, sticky="e")
            entry = ttk.Entry(entries_frame, width=20)
            entry.grid(row=i, column=1, padx=5, pady=5)
            entry.insert(0, "0.0")
            entries.append(entry)
        
        # Checkbox de métricas
        show_metrics_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            dialog,
            text="Mostrar métricas detalladas",
            variable=show_metrics_var
        ).pack(pady=10)
        
        # Frame de resultados
        result_frame = ttk.LabelFrame(dialog, text="Resultado", padding=10)
        result_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        result_text = tk.Text(result_frame, height=8, width=50, font=("Courier", 9))
        result_text.pack(fill="both", expand=True)
        
        def on_predict():
            try:
                # Leer valores
                pose = []
                for entry in entries:
                    try:
                        value = float(entry.get())
                        pose.append(value)
                    except ValueError:
                        messagebox.showerror("Error", "Todos los valores deben ser numéricos")
                        return
                
                pose = np.array(pose)
                
                # Predecir
                result_text.delete(1.0, tk.END)
                result_text.insert(tk.END, "Prediciendo...\n")
                dialog.update()
                
                show_metrics = show_metrics_var.get()
                result = self.current_predictor.predict(pose, return_metrics=show_metrics)
                
                if show_metrics:
                    q_pred = result['q_predicted']
                    output = f"Articulaciones predichas:\n"
                    for i, q in enumerate(q_pred):
                        output += f"  q{i+1} = {q:>10.6f}\n"
                    output += f"\nMétricas:\n"
                    output += f"  Error inicial: {result['error_initial_mm']:.4f} mm\n"
                    
                    # Formato inteligente para errores muy pequeños
                    error_mm = result['error_final_mm']
                    if error_mm < 1e-6:  # < 1 nm
                        error_nm = error_mm * 1e6  # Convertir a nanómetros
                        output += f"  Error final:   {error_mm:.6f} mm ({error_nm:.3f} nm)\n"
                    else:
                        output += f"  Error final:   {error_mm:.6f} mm\n"
                    
                    output += f"  Tiempo MDN:    {result['time_mdn_ms']:.2f} ms\n"
                    if result.get('time_refinement_ms'):
                        output += f"  Tiempo refine: {result['time_refinement_ms']:.2f} ms\n"
                    output += f"  Tiempo total:  {result['time_total_ms']:.2f} ms\n"
                    output += f"  Éxito:         {result['success']}\n"
                else:
                    q_pred = result
                    output = f"Articulaciones predichas:\n"
                    for i, q in enumerate(q_pred):
                        output += f"  q{i+1} = {q:>10.6f}\n"
                
                result_text.delete(1.0, tk.END)
                result_text.insert(tk.END, output)
                
                # Log
                self.log_message("=" * 60)
                self.log_message(f"Predicción IK - {self.current_robot_name}")
                self.log_message(f"Pose: {pose}")
                self.log_message(output)
                self.log_message("=" * 60)
                
            except Exception as e:
                result_text.delete(1.0, tk.END)
                result_text.insert(tk.END, f"Error: {str(e)}")
                self.log_message(f"✗ Error en predicción: {str(e)}")
        
        # Botones
        button_frame = ttk.Frame(dialog)
        button_frame.pack(pady=10)
        
        ttk.Button(button_frame, text="Predecir", command=on_predict, width=15).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Cerrar", command=dialog.destroy, width=15).pack(side="left", padx=5)
    
    def train_model_ia(self):
        """Entrena el modelo de IA"""
        if self.is_training:
            messagebox.showwarning("Entrenamiento", "Ya hay un entrenamiento en proceso")
            return
        
        # Obtener datasets disponibles
        datasets = get_available_datasets()
        
        if not datasets:
            messagebox.showerror(
                "Sin Datasets",
                "No hay datasets disponibles.\n\n"
                "Por favor, genere un dataset primero usando el botón '🗂 Generar Dataset'."
            )
            return
        
        # Crear diálogo para seleccionar dataset
        dialog = tk.Toplevel(self)
        dialog.title("Seleccionar Dataset para Entrenamiento")
        dialog.geometry("600x450")
        dialog.transient(self)
        dialog.grab_set()
        
        ttk.Label(dialog, text="Seleccione un dataset:", 
                 font=("Arial", 10, "bold")).pack(pady=10)
        
        # Listbox con datasets
        frame_list = ttk.Frame(dialog)
        frame_list.pack(fill="both", expand=True, padx=20, pady=10)
        
        scrollbar = ttk.Scrollbar(frame_list)
        scrollbar.pack(side="right", fill="y")
        
        listbox = tk.Listbox(frame_list, yscrollcommand=scrollbar.set, font=("Arial", 9))
        listbox.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=listbox.yview)
        
        # Agregar datasets a la lista
        for ds in datasets:
            size_mb = ds['size'] / (1024 * 1024)
            listbox.insert("end", f"{ds['filename']} ({size_mb:.2f} MB)")
        
        # Seleccionar el primero por defecto
        if datasets:
            listbox.selection_set(0)
        
        # Frame de información del dataset
        info_frame = ttk.LabelFrame(dialog, text="Información del Dataset", padding=10)
        info_frame.pack(fill="x", padx=20, pady=10)
        
        info_label = ttk.Label(info_frame, text="", justify="left")
        info_label.pack()
        
        def on_select(event):
            selection = listbox.curselection()
            if selection:
                ds = datasets[selection[0]]
                # Leer info del dataset
                try:
                    data = sio.loadmat(ds['path'])
                    n_samples = data['x'].shape[0]
                    n_joints = data['y'].shape[1]
                    method = data.get('method', [b'Unknown'])[0]
                    if isinstance(method, bytes):
                        method = method.decode('utf-8')
                    elif isinstance(method, np.ndarray):
                        method = str(method[0]) if len(method) > 0 else 'Unknown'
                    
                    info_text = (
                        f"Archivo: {ds['filename']}\n"
                        f"Muestras: {n_samples:,}\n"
                        f"Articulaciones: {n_joints}\n"
                        f"Método: {method}\n"
                        f"Tamaño: {ds['size'] / (1024 * 1024):.2f} MB"
                    )
                    info_label.config(text=info_text)
                except Exception as e:
                    info_label.config(text=f"Error al leer dataset: {str(e)}")
        
        listbox.bind('<<ListboxSelect>>', on_select)
        # Trigger inicial
        if datasets:
            on_select(None)
        
        # Frame para configuración de entrenamiento
        config_frame = ttk.LabelFrame(dialog, text="Configuración de Entrenamiento", padding=10)
        config_frame.pack(fill="x", padx=20, pady=10)
        
        ttk.Label(config_frame, text="Épocas:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        epochs_var = tk.StringVar(value="100")
        ttk.Entry(config_frame, textvariable=epochs_var, width=15).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(config_frame, text="Batch Size:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        batch_var = tk.StringVar(value="256")
        ttk.Entry(config_frame, textvariable=batch_var, width=15).grid(row=1, column=1, padx=5, pady=5)
        
        ttk.Label(config_frame, text="Learning Rate:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        lr_var = tk.StringVar(value="0.001")
        ttk.Entry(config_frame, textvariable=lr_var, width=15).grid(row=2, column=1, padx=5, pady=5)
        
        # Botones
        button_frame = ttk.Frame(dialog)
        button_frame.pack(pady=10)
        
        def on_train():
            selection = listbox.curselection()
            if not selection:
                messagebox.showwarning("Selección", "Por favor seleccione un dataset.")
                return
            
            try:
                epochs = int(epochs_var.get())
                batch_size = int(batch_var.get())
                lr = float(lr_var.get())
                
                if epochs < 1 or epochs > 10000:
                    messagebox.showerror("Error", "Las épocas deben estar entre 1 y 10000")
                    return
                if batch_size < 1 or batch_size > 10000:
                    messagebox.showerror("Error", "El batch size debe estar entre 1 y 10000")
                    return
                if lr <= 0 or lr > 1:
                    messagebox.showerror("Error", "El learning rate debe estar entre 0 y 1")
                    return
                
            except ValueError:
                messagebox.showerror("Error", "Por favor ingrese valores numéricos válidos")
                return
            
            ds = datasets[selection[0]]
            dialog.destroy()
            
            # Iniciar entrenamiento
            self.start_training(ds['path'], epochs, batch_size, lr)
        
        ttk.Button(button_frame, text="Iniciar Entrenamiento", command=on_train).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Cancelar", command=dialog.destroy).pack(side="left", padx=5)
    
    def start_training(self, dataset_path, epochs, batch_size, lr):
        """Inicia el proceso de entrenamiento"""
        self.clear_log()
        self.log_message("=" * 60)
        self.log_message("ENTRENAMIENTO DE MODELO DE CINEMÁTICA INVERSA")
        self.log_message("=" * 60)
        
        self.is_training = True
        self.btn_train.config(state="disabled")
        self.btn_generate_dataset.config(state="disabled")
        
        def log_to_interface(message):
            """Callback para mostrar mensajes en la interfaz"""
            self.log_message(message)
        
        def run_training():
            try:
                model_path = train_model(
                    dataset_path=dataset_path,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    log_callback=log_to_interface
                )
                
                messagebox.showinfo(
                    "Entrenamiento Completado", 
                    f"Modelo entrenado exitosamente!\n\n"
                    f"Modelo guardado: {model_path}\n"
                    f"Épocas completadas: {epochs}\n\n"
                    f"Ahora puede usar '🤖 Calcular IK-IA' para predecir configuraciones articulares."
                )
                
            except Exception as e:
                self.log_message("")
                self.log_message("=" * 60)
                self.log_message(f"✗ ERROR durante el entrenamiento:")
                self.log_message(str(e))
                self.log_message("=" * 60)
                messagebox.showerror("Error", f"Error durante el entrenamiento:\n\n{str(e)}")
            
            finally:
                self.is_training = False
                self.btn_train.config(state="normal")
                self.btn_generate_dataset.config(state="normal")
        
        Thread(target=run_training, daemon=True).start()
    
    def predict_ik_ia(self):
        """Predice IK usando el modelo IA entrenado"""
        params = self.get_parameters_dict()
        if params is None:
            messagebox.showerror(spanish.nombre_app, spanish.error_empty_values)
            return
        
        self.log_message("Calculando IK con IA...")
        # TODO: Implementar predicción con modelo cargado
        messagebox.showinfo("IA", "Función de predicción pendiente de implementación")
        self.log_message("⚠ IK-IA: Pendiente de implementación")
    
    def show_validation_help(self):
        """Muestra ventana de ayuda sobre validación de parámetros"""
        help_window = tk.Toplevel(self)
        help_window.title("Ayuda: Validación de Parámetros DH")
        help_window.geometry("550x450")
        help_window.resizable(False, False)
        
        # Centrar ventana
        help_window.transient(self)
        help_window.grab_set()
        
        # Agregar frame de ayuda
        help_frame = ValidationHelpFrame(help_window)
        help_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Botón cerrar
        ttk.Button(
            help_window, 
            text="Cerrar", 
            command=help_window.destroy
        ).pack(pady=10)
        
        # Posicionar en el centro de la ventana padre
        help_window.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() // 2) - (help_window.winfo_width() // 2)
        y = self.winfo_rooty() + (self.winfo_height() // 2) - (help_window.winfo_height() // 2)
        help_window.geometry(f"+{x}+{y}")
    
    def generate_dataset_dialog(self):
        """Muestra diálogo para configurar y generar dataset"""
        params = self.get_parameters_dict()
        if params is None:
            messagebox.showerror(spanish.nombre_app, spanish.error_empty_values)
            return
        
        # Validar restricción theta-r
        validation_errors = self.check_for_symbolic_values(params)
        if validation_errors:
            messagebox.showerror(
                "Restricción theta-r",
                "⚠️ ERROR: Restricción theta-r no cumplida\n\n" +
                "\n\n".join(validation_errors) +
                "\n\n💡 Haga clic en '❓ Ayuda sobre Valores' para más información."
            )
            self.log_message("✗ Error: Restricción theta-r no cumplida")
            return
        
        # Detectar variables simbólicas
        symbolic_vars = detect_symbolic_variables(params)
        
        # Si hay variables simbólicas, solicitar rangos al usuario
        custom_ranges = None
        if symbolic_vars:
            self.log_message(f"Se detectaron {len(symbolic_vars)} variable(s) simbólica(s)")
            custom_ranges = ask_symbolic_ranges(self, symbolic_vars)
            
            if custom_ranges is None:
                # Usuario canceló
                self.log_message("✗ Generación de dataset cancelada por el usuario")
                return
            
            # Verificar que se obtuvieron valores para todas las variables
            if not custom_ranges or len(custom_ranges) != len(symbolic_vars):
                messagebox.showerror(
                    "Error",
                    "No se configuraron correctamente los valores para todas las variables simbólicas.\n"
                    "Por favor intente nuevamente."
                )
                self.log_message("✗ Error: No se configuraron todos los valores de variables simbólicas")
                return
            
            self.log_message("✓ Valores de variables simbólicas configurados")
            for var_name, range_or_value in custom_ranges.items():
                joint_idx, param_type = symbolic_vars[var_name]
                
                if isinstance(range_or_value, tuple):
                    # Es un rango (theta/r)
                    min_val, max_val = range_or_value
                    if param_type == 'theta':
                        # Convertir de radianes a grados para mostrar
                        self.log_message(
                            f"  • {var_name} (Articulación {joint_idx+1}, {param_type}): "
                            f"{np.rad2deg(min_val):.1f}° a {np.rad2deg(max_val):.1f}°"
                        )
                    else:
                        self.log_message(
                            f"  • {var_name} (Articulación {joint_idx+1}, {param_type}): "
                            f"{min_val:.3f} m a {max_val:.3f} m"
                        )
                else:
                    # Es un valor único (D)
                    self.log_message(
                        f"  • {var_name} (Articulación {joint_idx+1}, {param_type}): "
                        f"{range_or_value:.3f} m (valor fijo)"
                    )
        
        # Solicitar número de muestras
        num_samples = simpledialog.askinteger(
            "Generar Dataset",
            "¿Cuántas muestras desea generar?\n\n"
            "Recomendado:\n"
            "• 10,000 - 50,000 para pruebas rápidas\n"
            "• 100,000 - 500,000 para entrenamiento básico\n"
            "• 1,000,000+ para mejor precisión\n",
            initialvalue=100000,
            minvalue=1000,
            maxvalue=10000000,
            parent=self
        )
        
        if num_samples is None:
            return
        
        # Generar nombre recomendado
        recommended_name = generate_recommended_filename(params)
        
        # Solicitar nombre del archivo
        dataset_name = ask_dataset_name(self, recommended_name, num_samples)
        
        if dataset_name is None:
            return
        
        # Iniciar generación en hilo separado
        self.start_dataset_generation(params, num_samples, dataset_name, custom_ranges)
    
    def check_for_symbolic_values(self, params_dict):
        """
        Verifica la restricción theta-r: si theta es simbólico, r debe ser numérico y viceversa.
        Retorna lista de errores encontrados.
        """
        import re
        symbolic_pattern = re.compile(r"^(th|D|r|R)\d+$")
        errors = []
        
        # Extraer parámetros por articulación
        num_joints = len(params_dict.get('sigma', {}))
        
        for i in range(num_joints):
            theta_val = str(params_dict.get('theta', {}).get(i, '')).strip()
            r_val = str(params_dict.get('r', {}).get(i, '')).strip()
            
            # Verificar si son simbólicos
            theta_is_symbolic = bool(symbolic_pattern.match(theta_val))
            r_is_symbolic = bool(symbolic_pattern.match(r_val))
            
            # Ambos no pueden ser simbólicos
            if theta_is_symbolic and r_is_symbolic:
                errors.append(
                    f"Articulación {i+1}: theta={theta_val} y r={r_val} son ambos simbólicos.\n"
                    f"  → Si theta es simbólico, r debe ser numérico (0, 90, -90).\n"
                    f"  → Si r es simbólico, theta debe ser numérico (0, 90, -90)."
                )
        
        return errors
    
    def start_dataset_generation(self, params, num_samples, filename, custom_ranges=None):
        """Inicia la generación del dataset"""
        # Deshabilitar botones durante la generación
        self.btn_generate_dataset.config(state="disabled")
        self.btn_train.config(state="disabled")
        
        # Crear diálogo de progreso
        progress_dialog = DatasetProgressDialog(self, num_samples)
        
        start_time = time.time()
        
        def progress_callback(progress, current, total):
            """Callback para actualizar progreso"""
            elapsed = time.time() - start_time
            progress_dialog.update_progress(progress, current, total, elapsed)
            
            # Verificar si se canceló
            if progress_dialog.cancelled:
                raise InterruptedError("Generación cancelada por el usuario")
        
        def generate():
            """Función que se ejecuta en thread separado"""
            try:
                self.log_message("=" * 60)
                self.log_message(f"Iniciando generación de dataset: {filename}")
                self.log_message(f"Muestras a generar: {num_samples:,}")
                self.log_message("=" * 60)
                
                # Generar dataset con rangos personalizados si existen
                X, Y = generate_dataset(params, num_samples, progress_callback, custom_ranges)
                
                if progress_dialog.cancelled:
                    self.log_message("✗ Generación cancelada por el usuario")
                    progress_dialog.destroy()
                    return
                
                self.log_message(f"✓ Datos generados: X{X.shape}, Y{Y.shape}")
                
                # Guardar dataset
                self.log_message("Guardando dataset...")
                project_path, docs_path = save_dataset(X, Y, filename)
                
                elapsed = time.time() - start_time
                
                self.log_message("=" * 60)
                self.log_message("✓ Dataset generado y guardado exitosamente!")
                self.log_message(f"• Tiempo total: {elapsed:.2f} segundos ({elapsed/60:.2f} minutos)")
                self.log_message(f"• Muestras generadas: {num_samples:,}")
                self.log_message(f"• Ubicación proyecto: {project_path}")
                self.log_message(f"• Ubicación documentos: {docs_path}")
                self.log_message("=" * 60)
                
                progress_dialog.finish(success=True)
                
                # Mostrar mensaje de éxito
                messagebox.showinfo(
                    "Dataset Generado",
                    f"Dataset generado exitosamente!\n\n"
                    f"Archivo: {filename}\n"
                    f"Muestras: {num_samples:,}\n"
                    f"Tiempo: {elapsed/60:.2f} minutos\n\n"
                    f"Guardado en:\n"
                    f"• Proyecto\n"
                    f"• Documentos"
                )
                
                # Cerrar diálogo después de 3 segundos
                self.after(3000, progress_dialog.destroy)
                
            except InterruptedError as e:
                self.log_message(f"✗ {str(e)}")
                progress_dialog.finish(success=False, message="Cancelado por el usuario")
                self.after(2000, progress_dialog.destroy)
                
            except Exception as e:
                self.log_message("=" * 60)
                self.log_message(f"✗ Error durante la generación: {str(e)}")
                self.log_message("=" * 60)
                progress_dialog.finish(success=False, message=str(e))
                messagebox.showerror("Error", f"Error al generar dataset:\n{str(e)}")
                
            finally:
                # Rehabilitar botones
                self.btn_generate_dataset.config(state="normal")
                self.btn_train.config(state="normal")
        
        # Iniciar thread
        Thread(target=generate, daemon=True).start()
