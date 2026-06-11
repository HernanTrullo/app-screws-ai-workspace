import tkinter as tk
from tkinter import ttk


class InfoTooltip:
    """Tooltip informativo que aparece al pasar el mouse"""
    
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip = None
        
        self.widget.bind("<Enter>", self.show_tooltip)
        self.widget.bind("<Leave>", self.hide_tooltip)
    
    def show_tooltip(self, event=None):
        """Muestra el tooltip"""
        x, y, _, _ = self.widget.bbox("insert")
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 25
        
        self.tooltip = tk.Toplevel(self.widget)
        self.tooltip.wm_overrideredirect(True)
        self.tooltip.wm_geometry(f"+{x}+{y}")
        
        label = ttk.Label(
            self.tooltip, 
            text=self.text, 
            justify="left",
            background="#ffffe0",
            relief="solid",
            borderwidth=1,
            padding=5
        )
        label.pack()
    
    def hide_tooltip(self, event=None):
        """Oculta el tooltip"""
        if self.tooltip:
            self.tooltip.destroy()
            self.tooltip = None


class ValidationHelpFrame(ttk.LabelFrame):
    """Frame con información de ayuda sobre validación de parámetros"""
    
    def __init__(self, parent):
        super().__init__(parent, text="ℹ️ Ayuda: Valores de Parámetros DH", padding=10)
        self.create_content()
    
    def create_content(self):
        """Crea el contenido de la ayuda"""
        help_text = (
            "⚠️ REGLAS PARA PARÁMETROS DH:\n\n"
            
            "✅ Sigma (σ): 0 (rotacional) o 1 (prismática)\n"
            "✅ Alpha (α): 0, 90, -90 (grados)\n\n"
            
            "✅ d: 0 o simbólico (D1, D2, D3...)\n"
            "   Ejemplo: D1, D2 (para juntas prismáticas)\n\n"
            
            "✅ Theta (θ): 0, 90, -90 o simbólico (th1, th2...)\n"
            "✅ r: 0 o simbólico (r1, r2, r3...)\n\n"
            
            "⚠️ RESTRICCIÓN IMPORTANTE:\n"
            "   SI Theta es simbólico → r debe ser 0 o numérico\n"
            "   SI r es simbólico → Theta debe ser 0, 90 o -90\n"
            "   ❌ NO pueden ser ambos simbólicos\n\n"
            
            "📊 Para generar datasets:\n"
            "   Los valores simbólicos (th1, D2, r3) serán las\n"
            "   variables que variarán dentro de un rango específico.\n"
            "   Use valores en milímetros para mayor precisión (0.001m)."
        )
        
        text_widget = tk.Text(
            self,
            height=18,
            width=55,
            wrap="word",
            relief="flat",
            background="#f0f0f0",
            font=("Courier", 9)
        )
        text_widget.insert("1.0", help_text)
        text_widget.config(state="disabled")
        text_widget.pack(fill="both", expand=True)
