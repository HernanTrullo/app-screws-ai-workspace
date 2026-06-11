from tkinter import *
from tkinter import ttk
from tkinter import messagebox
import pandas as pd
from lang import spanish as es
import re

class DHParameterFrame(ttk.Frame):
    def __init__(self, parent, row=0, column=0, number_parameter=0):
        super().__init__(parent)
        self.parent = parent
        self.grid(row=row, column=column, padx=5, pady=5, sticky="w")
        self.validate_command = self.parent.register(self.validate_input)
        self.add_parameter_set(number_parameter)
        self.list_input_parameter = []
    
    def validate_input(self, new_value):
        return new_value.isdigit() or new_value == ""
    
    def add_parameter_set(self, number_parameter):
        
        values_gama = [0, 1]
        values_alpha = [-90, 0, 90]
        values_D = [0, "D1", "D2", "D3", "D4", "D5", "D6"]  # 0 o simbólico
        values_theta = [0, 90, -90, "th1", "th2", "th3", "th4", "th5", "th6"]  # Numérico o simbólico
        values_r = [0, "r1", "r2", "r3", "r4", "r5", "r6"]  # 0 o simbólico
        ancho_lb = 5
        
        self.text_var_gama = StringVar()
        self.text_var_alpha = StringVar()
        self.text_var_d = StringVar()
        self.text_var_theta = StringVar()
        self.text_var_r = StringVar()
        
        ttk.Label(self, text="Sigma", width=ancho_lb, anchor="e", style="InputSmall.TLabel").grid(row=0, column=0)
        ttk.Label(self, text="Alpha", width=ancho_lb, anchor="e", style="InputSmall.TLabel").grid(row=1, column=0)
        ttk.Label(self, text="d", width=ancho_lb, anchor="e", style="InputSmall.TLabel").grid(row=2, column=0)
        ttk.Label(self, text="Theta", width=ancho_lb, anchor="e", style="InputSmall.TLabel").grid(row=3, column=0)
        ttk.Label(self, text="r", width=ancho_lb, anchor="e", style="InputSmall.TLabel").grid(row=4, column=0)
        
        self.combobox_gama = ttk.Combobox(self, textvariable=self.text_var_gama, values=values_gama, width=10, style="Valid.TCombobox")
        self.combobox_alpha = ttk.Combobox(self, textvariable=self.text_var_alpha, values=values_alpha, width=10, style="Valid.TCombobox")
        self.combobox_d = ttk.Combobox(self, textvariable=self.text_var_d, values=values_D, width=10, style="Valid.TCombobox")
        self.combobox_theta = ttk.Combobox(self, textvariable=self.text_var_theta, values=values_theta, width=10, style="Valid.TCombobox")
        self.combobox_r = ttk.Combobox(self, textvariable=self.text_var_r, values=values_r, width=10, style="Valid.TCombobox")


        self.combobox_gama.grid(row=0, column=1, sticky="nsw", padx=5)
        self.combobox_alpha.grid(row=1, column=1, sticky="nsw", padx=5)
        self.combobox_d.grid(row=2, column=1, sticky="nsw", padx=5)
        self.combobox_theta.grid(row=3, column=1, sticky="nsw", padx=5)
        self.combobox_r.grid(row=4, column=1, sticky="nsw", padx=5)
        
        # Lista para validar
        self.inputs = [
            self.combobox_gama,
            self.combobox_alpha,
            self.combobox_d,
            self.combobox_theta,
            self.combobox_r
        ]
        
        # Agregar validación en tiempo real
        for combobox in self.inputs:
            combobox.bind("<FocusOut>", lambda e, cb=combobox: self.validate_single_combobox(cb))
            combobox.bind("<KeyRelease>", lambda e, cb=combobox: self.validate_single_combobox(cb))
        
        # Validación cruzada theta-r
        self.combobox_theta.bind("<FocusOut>", lambda e: self.validate_theta_r_constraint())
        self.combobox_r.bind("<FocusOut>", lambda e: self.validate_theta_r_constraint())
        
    
    def validate_single_combobox(self, combobox):
        """Valida que el valor sea numérico o simbólico válido"""
        val = combobox.get().strip()

        if val == "":
            combobox.configure(style="Invalid.TCombobox")
            return False

        # Intentar como número
        try:
            float(val)
            combobox.configure(style="Valid.TCombobox")
            return True
        except ValueError:
            # Verificar si es simbólico válido
            if re.match(r"^(th|D|r|R)\d+$", val):
                combobox.configure(style="Valid.TCombobox")
                return True
            else:
                combobox.configure(style="Invalid.TCombobox")
                return False
                
    def is_values_empty(self):
        """Valida todos los campos y retorna True si hay errores"""
        has_error = False
        error_messages = []
        
        field_names = ["Sigma (σ)", "Alpha (α )", "d", "Theta (θ)", "r"]
        
        for idx, combobox in enumerate(self.inputs):
            val = combobox.get().strip()

            if val == "":
                has_error = True
                error_messages.append(f"{field_names[idx]}: Campo vacío")
                combobox.configure(style="Invalid.TCombobox")
            else:
                # Validar que sea número o simbólico válido
                try:
                    float(val)
                    combobox.configure(style="Valid.TCombobox")
                except ValueError:
                    if re.match(r"^(th|D|r|R)\d+$", val):
                        combobox.configure(style="Valid.TCombobox")
                    else:
                        has_error = True
                        error_messages.append(f"{field_names[idx]}: '{val}' no es válido")
                        combobox.configure(style="Invalid.TCombobox")
        
        # Si hay errores, mostrar mensaje
        if has_error and error_messages:
            messagebox.showerror(
                "Validación de Parámetros DH",
                "Errores encontrados:\n" + "\n".join(f"• {msg}" for msg in error_messages)
            )
        
        return has_error
    
    def get_symbolic_values(self):
        """Retorna una lista de valores simbólicos detectados (para diagnóstico)"""
        symbolic = []
        for combobox in self.inputs:
            val = combobox.get().strip()
            if val and re.match(r"^(th|D|r|R)\d+$", val):
                symbolic.append(val)
        return symbolic
    
    def validate_theta_r_constraint(self):
        """Valida que si theta es simbólico, r debe ser numérico y viceversa"""
        theta_val = self.combobox_theta.get().strip()
        r_val = self.combobox_r.get().strip()
        
        if not theta_val or not r_val:
            return True  # No validar si están vacíos
        
        theta_is_symbolic = bool(re.match(r"^(th|R)\d+$", theta_val))
        r_is_symbolic = bool(re.match(r"^(r|R)\d+$", r_val))
        
        # Ambos no pueden ser simbólicos
        if theta_is_symbolic and r_is_symbolic:
            self.combobox_theta.configure(style="Invalid.TCombobox")
            self.combobox_r.configure(style="Invalid.TCombobox")
            messagebox.showwarning(
                "Restricción theta-r",
                "⚠️ RESTRICCIÓN: Si Theta es simbólico, r debe ser numérico (0, 90, -90).\n"
                "Si r es simbólico, Theta debe ser numérico (0, 90, -90).\n\n"
                "No pueden ser ambos simbólicos simultáneamente."
            )
            return False
        else:
            # Si la restricción se cumple, marcar como válidos
            if theta_val:
                self.validate_single_combobox(self.combobox_theta)
            if r_val:
                self.validate_single_combobox(self.combobox_r)
            return True

        