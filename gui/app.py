import tkinter as tk
from tkinter import ttk, messagebox
from gui.components.screwsTab import ScrewsTab
from gui.components.iaTab import IATab
from gui.components.traditionalTab import TraditionalTab
from gui.utl.style import StyleAPP
from lang import spanish


class App(ttk.Frame):
    """Aplicación principal con pestañas para diferentes métodos de cinemática"""
    
    def __init__(self, root):
        super().__init__(root)
        self.root = root
        self.style = StyleAPP(root=root)
        self.root.title("Software Teoría de Tornillos - IA")
        self.root.state("zoomed")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        self.lb_title_var = tk.StringVar(value=spanish.title)
        self.create_widget()
        self.pack(expand=True, fill="both", padx=20, pady=20)
    
    def create_widget(self):
        """Crea la estructura principal de la aplicación"""
        # Título principal
        self.title = ttk.Label(self, textvariable=self.lb_title_var, anchor="center")
        self.title.grid(row=0, column=0, sticky="nsew", pady=10)
        
        # Crear el Notebook (pestañas)
        self.notebook = ttk.Notebook(self)
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        
        # Crear las tres pestañas usando las clases componentes
        self.tab_screws = ScrewsTab(self.notebook, self.root)
        self.notebook.add(self.tab_screws, text="  Teoría de Tornillos")
        
        self.tab_ia = IATab(self.notebook, self.root)
        self.notebook.add(self.tab_ia, text="  Aprendizaje Estadístico  ")
        
        self.tab_traditional = TraditionalTab(self.notebook, self.root)
        self.notebook.add(self.tab_traditional, text="  Método Tradicional  ")
        
        # Configurar grid weights
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
    
    def on_close(self):
        """Maneja el cierre de la aplicación"""
        if messagebox.askokcancel("Salir", "¿Estás seguro de que quieres salir?"):
            self.root.destroy()

