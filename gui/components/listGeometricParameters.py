from tkinter import *
from tkinter import ttk
from tkinter import messagebox
import pandas as pd
from lang import spanish as es
from gui.utl.exepcions import NumberValuesDiferentNumberListDf
    
    
class ModelGeometricParameters():
    gama = "gama"
    alpha="alpha"
    d = "d" 
    tetha= "theta" 
    r = "r"

class ListGometricParameters(ttk.Treeview):
    def __init__(self, root, win, col, width=70):
        self.df = pd.DataFrame()
        self.list_columns = col
        for column in col:
            self.df[column] = None
        
        super().__init__(root, columns=list(self.df.columns), show="headings")
        self.win = win
        # Configuración de los nombres de las columnas
        i = 0
        for column in self.df.columns:
            self.heading(column, text=column)
            self.column(column)
        
        self.grid(row=0, column=0, sticky="nsew")
        
        self.scrollbar = ttk.Scrollbar(root, orient="vertical", command=self.yview)
        self.scrollbar.grid(row=0, column=1, sticky="ns", padx=5, pady=15)
        self.configure(yscrollcommand=self.scrollbar.set)
        
        self.entry = ttk.Entry(self)
        self.bind("<BackSpace>", self.delete_geometric_parameter)
        self.entry.bind("<Return>", self.on_entry_confirm)
        self.entry.bind("<FocusOut>", lambda event: self.entry.place_forget())  # Ocultar entrada si pierde el foco
        self.bind("<Double-1>", self.on_double_click)
    
    def delete_geometric_parameter(self, event): 
        print("parametro eliminado")
        selected_item = self.selection()
        if selected_item:
            res = messagebox.askokcancel(es.nombre_app, es.dialogo_pregunta_ask_ok_cancel)
            if res:
                for s_item in selected_item:
                    self.df.drop(self.index(s_item),inplace=True)  
                
                self.df.reset_index(drop=True, inplace=True)
        self.update_list_geometric_parameter()    
    
        
    def update_list_geometric_parameter(self):
        # Borrar todos
        for item in self.get_children():
            self.delete(item)
            
        # Insertar datos en la tabla
        for i,row in self.df.iterrows():
            self.insert('', 'end', values= list(row)) 
            
    
    def clear_list_geometric_parameter(self):
        # Borrar todos
        for item in self.get_children():
            self.delete(item)
            
        self.df = self.df.drop(self.df.index)
        
    def return_list_geometric_parameter_df(self):
        return self.df
    
    def add_geometric_parameter(self, values):
        if (len(values) != len(self.list_columns)):
            raise NumberValuesDiferentNumberListDf()
        
        values = {
            ModelGeometricParameters.gama: [values[0]],
            ModelGeometricParameters.alpha: [values[1]],
            ModelGeometricParameters.d: [values[2]],
            ModelGeometricParameters.tetha: [values[3]],
            ModelGeometricParameters.r: [values[4]]
        }
        
        new_data_file = pd.DataFrame(values)
        self.df = pd.concat([self.df, new_data_file], ignore_index=True)
        self.update_list_geometric_parameter()
    
    
    def on_double_click(self, event):
        # Obtener el elemento seleccionado
        item = self.selection()[0]
        column = self.identify_column(event.x)  # Identifica la columna clickeada
        column_index = int(column.replace("#", "")) - 1  # Índice de columna (0-based)
        
        # Obtener el valor actual de la celda
        x, y, width, height = self.bbox(item, column)
        self.entry.place(x=x, y=y, width=width, height=height)
        self.entry.focus()
        self.entry.delete(0, END)
        self.entry.insert(0, self.item(item)['values'][column_index])
        
        # Guardar el índice de la columna y el item para actualizar después
        self.entry.column_index = column_index
        self.entry.item = item

    def on_entry_confirm(self, event):
        # Obtener el nuevo valor
        new_value = self.entry.get()

        # Actualizar el DataFrame asociado al Treeview
        values = list(self.item(self.entry.item)['values'])
        values[self.entry.column_index] = new_value

        # Obtener el índice del DataFrame correspondiente al ítem del Treeview
        item_index = self.index(self.entry.item)  # Índice del Treeview

        # Actualizar el DataFrame
        column_name = self['columns'][self.entry.column_index]  # Obtener el nombre de la columna
        self.df.at[item_index, column_name] = new_value

        # Actualizar el Treeview
        self.update_list_geometric_parameter()

        # Ocultar el campo de entrada
        self.entry.place_forget()
        
    def is_empty(self):
        if not self.get_children():
            return True
        return False
        
        