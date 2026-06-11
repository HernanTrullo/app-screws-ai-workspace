import tkinter as tk
from tkinter import ttk, messagebox
from gui.components.inputGeometricParameters import DHParameterFrame
from gui.components.listGeometricParameters import ListGometricParameters, ModelGeometricParameters as Model
from lang import spanish


class BaseTab(ttk.Frame):
    """Clase base para todas las pestañas de métodos de cinemática"""
    
    def __init__(self, parent, root, tab_name):
        super().__init__(parent)
        self.root = root
        self.tab_name = tab_name
        self.text_var_cant_articulations = tk.StringVar(value="3")
        self.input_parameter_array = []
        
        self.create_layout()
        
    def create_layout(self):
        """Crea el layout base de la pestaña"""
        # Frame superior con inputs y botones
        frame_top = ttk.Frame(self)
        frame_top.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=10, pady=10)
        
        # Frame inputs (izquierda)
        self.frame_inputs = ttk.Frame(frame_top)
        self.frame_inputs.grid(row=0, column=0, sticky="nw", padx=(0, 10))
        
        # Frame botones (derecha)
        self.frame_buttons = ttk.Frame(frame_top)
        self.frame_buttons.grid(row=0, column=1, sticky="ne")
        
        # Configuración de inputs DH
        self.setup_dh_inputs()
        
        # Crear botones específicos (implementado por subclases)
        self.create_buttons()
        
        # Botones de carga/guardado de robots (comunes a todas las pestañas)
        # Se agregan al final para no interferir con botones específicos
        self.create_robot_config_buttons()
        
        # Frame para mostrar resultados (log)
        frame_results = ttk.Frame(self)
        frame_results.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=10, pady=10)
        
        ttk.Label(frame_results, text="Resultados:", style="Small.TLabel").pack(anchor="w")
        self.text_results = tk.Text(frame_results, height=15, wrap="word")
        self.text_results.pack(fill="both", expand=True)
        
        # Scrollbar para resultados
        scrollbar = ttk.Scrollbar(self.text_results, command=self.text_results.yview)
        scrollbar.pack(side="right", fill="y")
        self.text_results.config(yscrollcommand=scrollbar.set)
        
        # Configurar grid weights
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        
        frame_top.columnconfigure(0, weight=1)
        frame_top.columnconfigure(1, weight=0)
    
    def create_robot_config_buttons(self):
        """Crea botones para cargar/guardar configuraciones de robots"""
        # Encontrar el último row usado en frame_buttons
        last_row = 0
        for child in self.frame_buttons.winfo_children():
            grid_info = child.grid_info()
            if grid_info and 'row' in grid_info:
                last_row = max(last_row, int(grid_info['row']))
        
        # Agregar separador antes de los botones de configuración
        next_row = last_row + 1
        ttk.Separator(self.frame_buttons, orient='horizontal').grid(
            row=next_row, column=0, sticky="ew", pady=10, padx=5)
        
        # Agregar label y botones
        ttk.Label(self.frame_buttons, text="Configuraciones de Robots:", 
                 style="Small.TLabel").grid(row=next_row+1, column=0, sticky="w", pady=(5, 5), padx=5)
        
        ttk.Button(self.frame_buttons, text="📂 Cargar Robot", 
                  command=self.load_robot_config).grid(row=next_row+2, column=0, sticky="ew", pady=2, padx=5)
        
        ttk.Button(self.frame_buttons, text="💾 Guardar Robot", 
                  command=self.save_robot_config).grid(row=next_row+3, column=0, sticky="ew", pady=2, padx=5)
    
    def setup_dh_inputs(self):
        """Configura los inputs de parámetros DH"""
        options = ["3", "4", "5", "6"]
        
        ttk.Label(self.frame_inputs, text=spanish.lb_numero_articulaciones, 
                 style="Small.TLabel").grid(row=0, column=0, sticky="w")
        
        combo = ttk.Combobox(self.frame_inputs, values=options, state="readonly", 
                           width=20, textvariable=self.text_var_cant_articulations)
        combo.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        combo.bind("<<ComboboxSelected>>", self.on_articulations_changed)
        
        # Contenedor para los parámetros DH
        self.params_frame = ttk.Frame(self.frame_inputs)
        self.params_frame.grid(row=2, column=0, sticky="nsew")
        
        # Agregar los primeros 3 campos
        self.add_first_dh_parameters()
    
    def on_articulations_changed(self, event=None):
        """Actualiza los campos DH según el número de articulaciones seleccionado"""
        selection = int(self.text_var_cant_articulations.get())
        self.clear_dh_parameters()
        self.add_first_dh_parameters()
        
        if selection > 3:
            for i in range(4, selection + 1):
                input_dh_parameter = DHParameterFrame(self.params_frame, 2, i - 3, i)
                self.input_parameter_array.append(input_dh_parameter)
    
    def add_first_dh_parameters(self):
        """Agrega los primeros 3 campos de parámetros DH"""
        lb_parameters = ttk.Label(self.params_frame, text=spanish.lb_parametros, 
                                 style="Small.TLabel")
        lb_parameters.grid(row=0, column=1, columnspan=3, pady=(0, 10))
        
        for i in range(1, 4):
            input_dh_parameter = DHParameterFrame(self.params_frame, 1, i, i)
            self.input_parameter_array.append(input_dh_parameter)
    
    def clear_dh_parameters(self):
        """Limpia todos los campos de parámetros DH"""
        for widget in self.params_frame.winfo_children():
            widget.destroy()
        self.input_parameter_array.clear()
    
    def validate_parameters(self):
        """Valida los parámetros DH ingresados"""
        # Verificar que haya parámetros para validar
        if not self.input_parameter_array:
            messagebox.showerror(
                spanish.nombre_app, 
                "No hay parámetros DH configurados.\n\n"
                "Por favor, configure primero el número de articulaciones."
            )
            return False
        
        # Validar cada parámetro
        has_error = False
        symbolic_values = []
        
        for geometric_parameter in self.input_parameter_array:
            if geometric_parameter.is_values_empty():
                has_error = True
                break
            
            # Recolectar valores simbólicos si existen
            symbolic = geometric_parameter.get_symbolic_values()
            if symbolic:
                symbolic_values.extend(symbolic)
        
        # Si hay errores, no continuar
        if has_error:
            return False
        
        count = len(self.input_parameter_array)
        self.log_message(f"✓ Parámetros validados correctamente ({count} articulaciones)")
        
        # Verificar si todos son numéricos para dataset
        all_numeric = len(symbolic_values) == 0
        if all_numeric:
            self.log_message("✓ Todos los valores son numéricos - Listo para cálculos")
        else:
            self.log_message(f"ℹ Información: {len(symbolic_values)} valores simbólicos detectados: {', '.join(symbolic_values)}")
        
        return True
    
    def log_message(self, message):
        """Escribe mensajes en el área de resultados"""
        self.text_results.insert("end", message + "\n")
        self.text_results.see("end")
    
    def load_robot_config(self):
        """Carga una configuración de robot desde un archivo JSON"""
        from controller.controller_robot_config import get_available_robots, load_robot_config, convert_parameters_to_gui_format
        
        # Obtener robots disponibles
        robots = get_available_robots()
        
        if not robots:
            messagebox.showinfo("Sin Robots", "No hay configuraciones de robots disponibles.")
            return
        
        # Crear ventana de selección
        dialog = tk.Toplevel(self)
        dialog.title("Cargar Configuración de Robot")
        dialog.geometry("500x400")
        dialog.transient(self)
        dialog.grab_set()
        
        ttk.Label(dialog, text="Seleccione un robot:", 
                 font=("Arial", 10, "bold")).pack(pady=10)
        
        # Listbox con robots
        frame_list = ttk.Frame(dialog)
        frame_list.pack(fill="both", expand=True, padx=20, pady=10)
        
        scrollbar = ttk.Scrollbar(frame_list)
        scrollbar.pack(side="right", fill="y")
        
        listbox = tk.Listbox(frame_list, yscrollcommand=scrollbar.set, font=("Arial", 10))
        listbox.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=listbox.yview)
        
        # Agregar robots a la lista
        for robot in robots:
            listbox.insert("end", f"{robot['name']} ({robot['type']}) - {robot['dof']} DOF")
        
        # Frame de descripción
        desc_frame = ttk.LabelFrame(dialog, text="Descripción", padding=10)
        desc_frame.pack(fill="x", padx=20, pady=10)
        
        desc_label = ttk.Label(desc_frame, text="", wraplength=450, justify="left")
        desc_label.pack()
        
        def on_select(event):
            selection = listbox.curselection()
            if selection:
                robot = robots[selection[0]]
                desc_label.config(text=robot.get('description', ''))
        
        listbox.bind('<<ListboxSelect>>', on_select)
        
        # Botones
        button_frame = ttk.Frame(dialog)
        button_frame.pack(pady=10)
        
        def on_load():
            selection = listbox.curselection()
            if not selection:
                messagebox.showwarning("Selección", "Por favor seleccione un robot.")
                return
            
            robot = robots[selection[0]]
            config = load_robot_config(robot['file'])
            
            if config:
                # Convertir parámetros al formato GUI
                params = convert_parameters_to_gui_format(config)
                if params:
                    self.load_parameters_to_gui(params, config['name'])
                    dialog.destroy()
                else:
                    messagebox.showerror("Error", "No se pudieron cargar los parámetros.")
        
        ttk.Button(button_frame, text="Cargar", command=on_load).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Cancelar", command=dialog.destroy).pack(side="left", padx=5)
    
    def load_parameters_to_gui(self, params, robot_name):
        """Carga parámetros en la GUI"""
        n_joints = len(params.get('sigma', {}))
        
        # Establecer número de articulaciones
        self.text_var_cant_articulations.set(str(n_joints))
        self.on_articulations_changed()
        
        # Cargar valores en los campos
        for i, param_frame in enumerate(self.input_parameter_array):
            if i < n_joints:
                param_frame.text_var_gama.set(str(params['sigma'][i]))
                param_frame.text_var_alpha.set(str(params['alpha'][i]))
                param_frame.text_var_d.set(str(params['d'][i]))
                param_frame.text_var_theta.set(str(params['theta'][i]))
                param_frame.text_var_r.set(str(params['r'][i]))
        
        self.log_message(f"✓ Configuración cargada: {robot_name}")
        messagebox.showinfo("Éxito", f"Configuración '{robot_name}' cargada exitosamente.")
    
    def save_robot_config(self):
        """Guarda la configuración actual como un robot"""
        from controller.controller_robot_config import convert_gui_to_robot_config, save_robot_config, add_robot_to_index
        from tkinter import simpledialog
        
        # Obtener parámetros actuales
        params = self.get_parameters_dict()
        if not params or len(params.get('sigma', {})) == 0:
            messagebox.showwarning("Sin Parámetros", 
                                 "No hay parámetros configurados para guardar.")
            return
        
        # Solicitar nombre
        name = simpledialog.askstring("Nombre del Robot", 
                                     "Ingrese un nombre para este robot:")
        if not name:
            return
        
        # Solicitar descripción
        description = simpledialog.askstring("Descripción", 
                                            "Ingrese una descripción (opcional):",
                                            initialvalue="")
        
        # Convertir a formato de configuración
        config = convert_gui_to_robot_config(params, name, description or "")
        
        # Generar nombre de archivo
        filename = name.lower().replace(" ", "_").replace("-", "_")
        
        # Guardar configuración
        saved_path = save_robot_config(config, filename)
        
        if saved_path:
            # Agregar al índice
            robot_info = {
                "name": name,
                "type": config['type'],
                "dof": config['dof'],
                "description": description or ""
            }
            add_robot_to_index(filename, robot_info)
            
            self.log_message(f"✓ Configuración guardada: {filename}.json")
            messagebox.showinfo("Éxito", 
                              f"Configuración guardada como '{filename}.json'")
        else:
            messagebox.showerror("Error", "No se pudo guardar la configuración.")

    
    def clear_log(self):
        """Limpia el área de resultados"""
        self.text_results.delete("1.0", "end")
    
    def get_parameters_dict(self):
        """Retorna los parámetros como diccionario desde los campos de entrada"""
        if not self.input_parameter_array:
            return None
        
        # Construir diccionario directamente desde los campos de entrada
        # IMPORTANTE: Usar 'sigma' que es el estándar DH
        params = {
            'sigma': {},
            'alpha': {},
            'd': {},
            'theta': {},
            'r': {}
        }
        
        for i, param_frame in enumerate(self.input_parameter_array):
            params['sigma'][i] = param_frame.text_var_gama.get()
            params['alpha'][i] = param_frame.text_var_alpha.get()
            params['d'][i] = param_frame.text_var_d.get()
            params['theta'][i] = param_frame.text_var_theta.get()
            params['r'][i] = param_frame.text_var_r.get()
        
        return params
    
    def create_buttons(self):
        """Método abstracto para crear botones específicos de cada pestaña"""
        raise NotImplementedError("Las subclases deben implementar create_buttons()")
