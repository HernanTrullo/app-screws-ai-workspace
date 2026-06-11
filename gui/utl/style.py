from tkinter import ttk
from tkinter import *
from tkinter.ttk import *

class StyleAPP:
    def __init__(self, root) -> None:
        
        primary_color = "#cdb48e"
        secundary_color = "#0056c3"
        background_color = "#e8dcca"
        background_color_tlabel = "#c7b394"
        
        self.style = ttk.Style(root)
        self.style.theme_use("default")
        self.style.configure('TButton', width=20,borderwidth=1, background=primary_color, font=("Helvetica", 16))
        self.style.map('TButton',
                background=[('pressed', secundary_color),
                            ('active',  primary_color)]
        )
        
        self.style.configure("TFrame", background=background_color)
        self.style.configure("TLabel", background=background_color_tlabel, font=("Helvetica", 18))
        self.style.configure("Small.TLabel", background=background_color, font=("Helvetica", 14))
        self.style.configure("Input.TLabel", background=background_color_tlabel, font=("Helvetica", 15))
        self.style.configure("InputSmall.TLabel", 
                             background=background_color_tlabel, 
                             font=("Helvetica", 13),
                             relief="solid")
        
        # Estilo normal
        self.style.configure("Valid.TCombobox", fieldbackground="white")

        # Estilo inválido
        self.style.configure("Invalid.TCombobox", fieldbackground="tomato")  # rojo suave