import tkinter as tk
from tkinter import ttk, messagebox
from gui.components.baseTab import BaseTab
from gui.components.messageBox import CopyableMessageBox
from controller.controller_screws import Controller_twist
from controller.controller_tradicional import calculate_ik_tradicional
from lang import spanish


class TraditionalTab(BaseTab):
    """Pestaña para el método Tradicional"""
    
    def __init__(self, parent, root):
        super().__init__(parent, root, "traditional")
    
    def create_buttons(self):
        """Crea los botones específicos para el método tradicional"""
        ttk.Button(
            self.frame_buttons, 
            text="Calcular FK-DH", 
            command=self.calculate_fk_dh
        ).grid(row=0, column=0, sticky="ew", pady=5, padx=5)
        
        ttk.Button(
            self.frame_buttons, 
            text="Calcular IK-Tradicional", 
            command=self.calculate_ik_traditional
        ).grid(row=1, column=0, sticky="ew", pady=5, padx=5)
        
        ttk.Button(
            self.frame_buttons, 
            text="Limpiar Resultados", 
            command=self.clear_log
        ).grid(row=2, column=0, sticky="ew", pady=5, padx=5)
    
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
    
    def calculate_ik_traditional(self):
        """Calcula IK usando método tradicional y muestra soluciones agrupadas"""
        params = self.get_parameters_dict()
        if params is None:
            messagebox.showerror(spanish.nombre_app, spanish.error_empty_values)
            return

        self.log_message("=" * 50)
        self.log_message("Calculando IK con método tradicional...")
        self.log_message("=" * 50)

        try:
            soluciones = calculate_ik_tradicional(params)
            # Agrupar y mostrar en formato t1 = expr, t2 = expr...
            if soluciones and isinstance(soluciones, list):
                vars_dict = {}
                for sol in soluciones:
                    var = str(sol.lhs)
                    if var not in vars_dict:
                        vars_dict[var] = []
                    vars_dict[var].append(sol.rhs)
                result_lines = []
                for var in sorted(vars_dict.keys()):
                    for expr in vars_dict[var]:
                        result_lines.append(f"{var} = {expr}")
                result_text = "\n".join(result_lines)
                CopyableMessageBox(self, result_text, size="600x300")
                self.log_message(result_text)
            else:
                self.log_message(str(soluciones))
            self.log_message("=" * 50)
            self.log_message("✓ Cálculo completado")
            self.log_message("=" * 50)
        except Exception as e:
            self.log_message(f"✗ Error: {str(e)}")
            self.log_message("=" * 50)
            messagebox.showerror("Error", str(e))
