"""
Diálogo para solicitar rangos de variables simbólicas en parámetros DH.
Permite al usuario definir valores min/max para variables theta, D, r, R.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np


class SymbolicRangesDialog(tk.Toplevel):
    """Diálogo para configurar rangos de variables simbólicas"""
    
    def __init__(self, parent, symbolic_vars):
        """
        Parameters:
            parent: Ventana padre
            symbolic_vars: dict con {var_name: (joint_index, param_type)}
        """
        super().__init__(parent)
        self.title("Configurar Valores de Variables Simbólicas")
        self.geometry("700x600")
        self.resizable(True, True)
        self.minsize(650, 500)
        
        # Centrar ventana
        self.transient(parent)
        self.grab_set()
        
        # Manejar cierre de ventana con X
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        
        self.symbolic_vars = symbolic_vars
        self.ranges = {}  # Resultado: {var_name: (min, max)} para rangos o {var_name: value} para valores únicos
        self.cancelled = False
        
        self.entries_min = {}  # Para variables con rango (theta, r)
        self.entries_max = {}  # Para variables con rango (theta, r)
        self.entries_value = {}  # Para variables con valor único (D)
        
        self.create_widgets()
        
        # Posicionar en el centro de la ventana padre
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() // 2) - (self.winfo_width() // 2)
        y = parent.winfo_y() + (parent.winfo_height() // 2) - (self.winfo_height() // 2)
        self.geometry(f"+{x}+{y}")
    
    def create_widgets(self):
        """Crea los widgets del diálogo"""
        main_frame = ttk.Frame(self, padding=20)
        main_frame.pack(fill="both", expand=True)
        
        # Título
        title_label = ttk.Label(
            main_frame,
            text="⚙️ Configuración de Variables Simbólicas",
            font=("Arial", 13, "bold")
        )
        title_label.pack(pady=(0, 10))
        
        # Instrucciones
        instructions = (
            "Se han detectado variables simbólicas en los parámetros DH.\n"
            "Variables D requieren un valor único.\n"
            "Variables theta/r requieren un rango (min/max):"
        )
        ttk.Label(main_frame, text=instructions, justify="center").pack(pady=(0, 15))
        
        # Frame con scroll para las variables
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.pack(fill="both", expand=True, pady=10)
        
        # Ajustar altura del canvas según número de variables
        max_height = min(300, 80 * len(self.symbolic_vars) + 50)
        canvas = tk.Canvas(canvas_frame, height=max_height)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Crear campos para cada variable
        row = 0
        for var_name, (joint_idx, param_type) in sorted(self.symbolic_vars.items()):
            # Frame para cada variable
            var_frame = ttk.LabelFrame(scrollable_frame, text=f"Variable: {var_name}", padding=10)
            var_frame.grid(row=row, column=0, sticky="ew", padx=10, pady=5)
            
            # Información de la variable
            info_text = f"Articulación {joint_idx + 1} - Parámetro: {param_type}"
            ttk.Label(var_frame, text=info_text, font=("Arial", 9, "italic")).grid(
                row=0, column=0, columnspan=4, sticky="w", pady=(0, 8)
            )
            
            # Verificar si es variable D (requiere valor único) o theta/r (requiere rango)
            if param_type == 'd':
                # Variable D: solicitar valor único
                default_val, unit = self.get_default_value(param_type)
                
                ttk.Label(var_frame, text="Valor:").grid(row=1, column=0, sticky="e", padx=5)
                entry_value = ttk.Entry(var_frame, width=12)
                entry_value.grid(row=1, column=1, padx=5)
                entry_value.insert(0, str(default_val))
                self.entries_value[var_name] = entry_value
                
                ttk.Label(var_frame, text=unit).grid(row=1, column=2, sticky="w", padx=2)
                
                # Sugerencia
                suggestion = "Parámetro geométrico fijo del robot (valor único)"
                ttk.Label(
                    var_frame,
                    text=f"💡 {suggestion}",
                    font=("Arial", 8),
                    foreground="blue"
                ).grid(row=2, column=0, columnspan=4, sticky="w", pady=(5, 0))
            else:
                # Variables theta/r: solicitar rango
                min_sug, max_sug, unit = self.get_default_range(param_type)
                
                # Campo Min
                ttk.Label(var_frame, text="Mínimo:").grid(row=1, column=0, sticky="e", padx=5)
                entry_min = ttk.Entry(var_frame, width=12)
                entry_min.grid(row=1, column=1, padx=5)
                entry_min.insert(0, str(min_sug))
                self.entries_min[var_name] = entry_min
                
                ttk.Label(var_frame, text=unit).grid(row=1, column=2, sticky="w", padx=2)
                
                # Campo Max
                ttk.Label(var_frame, text="Máximo:").grid(row=2, column=0, sticky="e", padx=5)
                entry_max = ttk.Entry(var_frame, width=12)
                entry_max.grid(row=2, column=1, padx=5)
                entry_max.insert(0, str(max_sug))
                self.entries_max[var_name] = entry_max
                
                ttk.Label(var_frame, text=unit).grid(row=2, column=2, sticky="w", padx=2)
                
                # Sugerencia de rango
                suggestion = self.get_range_suggestion(param_type)
                ttk.Label(
                    var_frame,
                    text=f"💡 {suggestion}",
                    font=("Arial", 8),
                    foreground="blue"
                ).grid(row=3, column=0, columnspan=4, sticky="w", pady=(5, 0))
            
            row += 1
        
        scrollable_frame.columnconfigure(0, weight=1)
        
        # Separador visual antes de botones
        ttk.Separator(main_frame, orient="horizontal").pack(fill="x", pady=15)
        
        # Botones directamente después del canvas
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(pady=15, padx=20, fill="x")
        
        # Centrar botones
        button_container = ttk.Frame(button_frame)
        button_container.pack(expand=True)
        
        ttk.Button(
            button_container,
            text="✓ Aceptar",
            command=self.accept,
            width=15
        ).pack(side="left", padx=10)
        
        ttk.Button(
            button_container,
            text="✗ Cancelar",
            command=self.cancel,
            width=15
        ).pack(side="left", padx=10)
    
    def get_default_value(self, param_type):
        """
        Obtiene el valor por defecto para parámetros de valor único.
        
        Returns:
            tuple: (default_value, unit_string)
        """
        if param_type == 'd':
            return 0.2, "metros"
        else:
            return 0.2, "metros"
    
    def get_default_range(self, param_type):
        """
        Obtiene el rango por defecto según el tipo de parámetro.
        
        Returns:
            tuple: (min_value, max_value, unit_string)
        """
        if param_type == 'theta':
            return -180, 180, "grados"
        elif param_type == 'r':
            return 0.0, 0.5, "metros"
        else:
            return 0.0, 1.0, "metros"
    
    def get_range_suggestion(self, param_type):
        """Obtiene una sugerencia de rango según el tipo de parámetro"""
        if param_type == 'theta':
            return "Ángulo de rotación (típico: -180° a 180°)"
        elif param_type == 'd':
            return "Desplazamiento a lo largo de X (típico: 0 a 0.5 m)"
        elif param_type == 'r':
            return "Desplazamiento a lo largo de Z (típico: 0 a 0.5 m)"
        else:
            return "Desplazamiento lineal (típico: 0 a 1.0 m)"
    
    def accept(self):
        """Valida y acepta los rangos/valores ingresados"""
        try:
            # Validar todos los campos
            for var_name, (_, param_type) in self.symbolic_vars.items():
                
                if param_type == 'd':
                    # Variable D: validar valor único
                    val_str = self.entries_value[var_name].get().strip()
                    
                    if not val_str:
                        messagebox.showerror(
                            "Error",
                            f"Por favor complete el valor para la variable '{var_name}'"
                        )
                        return
                    
                    try:
                        value = float(val_str)
                    except ValueError:
                        messagebox.showerror(
                            "Error",
                            f"Valor inválido para '{var_name}'. Ingrese un número válido."
                        )
                        return
                    
                    # Validar valor razonable
                    if value < 0:
                        messagebox.showerror(
                            "Error",
                            f"El valor para '{var_name}' debe ser mayor o igual a 0."
                        )
                        return
                    
                    if value > 10.0:
                        result = messagebox.askyesno(
                            "Confirmar",
                            f"El valor para '{var_name}' es {value} metros.\n"
                            f"¿Está seguro de este valor?\n\n"
                            f"(Robots típicos usan valores de 0 a 2 metros)"
                        )
                        if not result:
                            return
                    
                    # Guardar como valor único (no como rango)
                    self.ranges[var_name] = value
                    
                else:
                    # Variables theta/r: validar rango
                    min_str = self.entries_min[var_name].get().strip()
                    max_str = self.entries_max[var_name].get().strip()
                    
                    if not min_str or not max_str:
                        messagebox.showerror(
                            "Error",
                            f"Por favor complete los campos para la variable '{var_name}'"
                        )
                        return
                    
                    try:
                        min_val = float(min_str)
                        max_val = float(max_str)
                    except ValueError:
                        messagebox.showerror(
                            "Error",
                            f"Valores inválidos para '{var_name}'. Ingrese números válidos."
                        )
                        return
                    
                    if min_val >= max_val:
                        messagebox.showerror(
                            "Error",
                            f"Para '{var_name}': el valor mínimo debe ser menor que el máximo."
                        )
                        return
                    
                    # Si es theta, convertir de grados a radianes
                    if param_type == 'theta':
                        min_val = np.deg2rad(min_val)
                        max_val = np.deg2rad(max_val)
                    
                    # Validar rangos razonables
                    if param_type == 'theta':
                        if min_val < -2*np.pi or max_val > 2*np.pi:
                            messagebox.showwarning(
                                "Advertencia",
                                f"El rango para '{var_name}' es muy amplio.\n"
                                f"Rango típico: -180° a 180° (-π a π radianes)"
                            )
                    elif param_type == 'r':
                        if max_val > 10.0:
                            result = messagebox.askyesno(
                                "Confirmar",
                                f"El rango máximo para '{var_name}' es {max_val} metros.\n"
                                f"¿Está seguro de este valor?\n\n"
                                f"(Robots típicos usan rangos de 0 a 2 metros)"
                            )
                            if not result:
                                return
                    
                    self.ranges[var_name] = (min_val, max_val)
            
            # Todo validado correctamente
            self.destroy()
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al validar rangos:\n{str(e)}")
    
    def cancel(self):
        """Cancela el diálogo"""
        self.cancelled = True
        self.ranges = {}
        self.destroy()


def ask_symbolic_ranges(parent, symbolic_vars):
    """
    Muestra un diálogo para solicitar rangos de variables simbólicas.
    
    Parameters:
        parent: Ventana padre
        symbolic_vars: dict con {var_name: (joint_index, param_type)}
    
    Returns:
        dict: {var_name: (min, max)} o None si se cancela
    """
    if not symbolic_vars:
        return {}
    
    dialog = SymbolicRangesDialog(parent, symbolic_vars)
    parent.wait_window(dialog)
    
    if dialog.cancelled:
        return None
    
    return dialog.ranges
