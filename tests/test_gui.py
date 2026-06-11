# Pruebas para la interfaz gráfica
import tkinter as tk
from tkinter import ttk

def on_double_click(event):
    # Obtener el elemento seleccionado
    item = tree.selection()[0]
    column = tree.identify_column(event.x)  # Identifica la columna clickeada
    column_index = int(column.replace("#", "")) - 1  # Índice de columna (0-based)
    
    # Obtener el valor actual de la celda
    x, y, width, height = tree.bbox(item, column)
    entry.place(x=x, y=y, width=width, height=height)
    entry.focus()
    entry.delete(0, tk.END)
    entry.insert(0, tree.item(item)['values'][column_index])
    
    # Guardar el índice de la columna y el item para actualizar después
    entry.column_index = column_index
    entry.item = item

def on_entry_confirm(event):
    # Obtener el nuevo valor
    new_value = entry.get()
    values = list(tree.item(entry.item)['values'])
    values[entry.column_index] = new_value
    tree.item(entry.item, values=values)
    entry.place_forget()

root = tk.Tk()
root.title("Treeview Editable")

# Crear Treeview
tree = ttk.Treeview(root, columns=("A", "B", "C"), show='headings')
tree.heading("A", text="Nombre")
tree.heading("B", text="Edad")
tree.heading("C", text="Ciudad")

tree.insert("", "end", values=("Ana", 25, "Bogotá"))
tree.insert("", "end", values=("Luis", 30, "Medellín"))
tree.insert("", "end", values=("Carlos", 28, "Cali"))

tree.pack(expand=True, fill="both")

# Crear entrada oculta para la edición
entry = ttk.Entry(root)
entry.bind("<Return>", on_entry_confirm)
entry.bind("<FocusOut>", lambda event: entry.place_forget())  # Ocultar entrada si pierde el foco

# Vincular doble clic
tree.bind("<Double-1>", on_double_click)

root.mainloop()