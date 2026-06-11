import tkinter as tk
from tkinter import ttk

class CopyableMessageBox:
    def __init__(self, master, message, title="Screws-IA", size="400x200"):
        self.top = tk.Toplevel(master)
        self.top.title(title)
        self.top.geometry(size)
        self.top.resizable(False, False)
        self.top.grab_set()  # hace la ventana modal

        # Etiqueta de instrucción
        ttk.Label(self.top, text="Forward Kinematics").pack(pady=10)

        # Cuadro de texto con el mensaje (modo solo lectura)
        self.text = tk.Text(self.top, height=6, wrap="word")
        self.text.insert("1.0", message)
        self.text.configure(state="disabled")
        self.text.pack(padx=10, pady=5, fill="both", expand=True)

        # Botón para copiar al portapapeles
        ttk.Button(self.top, text="Copiar", command=lambda: self.copiar_al_portapapeles(message)).pack(pady=5)

        # Botón para cerrar
        ttk.Button(self.top, text="Cerrar", command=self.top.destroy).pack(pady=5)

    def copiar_al_portapapeles(self, mensaje):
        self.top.clipboard_clear()
        self.top.clipboard_append(mensaje)
        self.top.update()  # Actualiza el portapapeles
