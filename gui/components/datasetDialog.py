import tkinter as tk
from tkinter import ttk, messagebox, simpledialog


class DatasetNameDialog(simpledialog.Dialog):
    """Diálogo personalizado para solicitar el nombre del dataset"""
    
    def __init__(self, parent, title, recommended_name, num_samples):
        self.recommended_name = recommended_name
        self.num_samples = num_samples
        self.result_name = None
        super().__init__(parent, title)
    
    def body(self, master):
        """Crea el cuerpo del diálogo"""
        # Título
        ttk.Label(master, text="Configuración del Dataset", 
                 font=("Arial", 12, "bold")).grid(row=0, column=0, columnspan=2, pady=10)
        
        # Información
        info_frame = ttk.LabelFrame(master, text="Información", padding=10)
        info_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=10)
        
        ttk.Label(info_frame, text=f"Número de muestras: {self.num_samples:,}").pack(anchor="w")
        ttk.Label(info_frame, text=f"Tamaño estimado: ~{self.estimate_size()} MB").pack(anchor="w")
        
        # Separador
        ttk.Separator(master, orient="horizontal").grid(row=2, column=0, columnspan=2, 
                                                        sticky="ew", padx=10, pady=10)
        
        # Nombre del archivo
        ttk.Label(master, text="Nombre del archivo:").grid(row=3, column=0, sticky="w", padx=10)
        
        self.name_entry = ttk.Entry(master, width=40)
        self.name_entry.grid(row=3, column=1, padx=10, pady=5, sticky="ew")
        self.name_entry.insert(0, self.recommended_name)
        self.name_entry.select_range(0, tk.END)
        
        # Botón para usar nombre recomendado
        ttk.Button(master, text="↻ Usar recomendado", 
                  command=self.use_recommended).grid(row=4, column=1, sticky="e", padx=10)
        
        # Nota
        note_text = "El archivo se guardará en:\n" \
                   "• Proyecto: data/data_articular_cartesiano/\n" \
                   "• Documentos: ~/Documents/ScrewsTheory_IA_Datasets/"
        
        note_frame = ttk.LabelFrame(master, text="Ubicaciones", padding=10)
        note_frame.grid(row=5, column=0, columnspan=2, sticky="ew", padx=10, pady=10)
        
        ttk.Label(note_frame, text=note_text, justify="left").pack(anchor="w")
        
        master.columnconfigure(1, weight=1)
        
        return self.name_entry  # Foco inicial
    
    def use_recommended(self):
        """Restaura el nombre recomendado"""
        self.name_entry.delete(0, tk.END)
        self.name_entry.insert(0, self.recommended_name)
        self.name_entry.select_range(0, tk.END)
        self.name_entry.focus()
    
    def estimate_size(self):
        """Estima el tamaño del archivo en MB"""
        # X: num_samples × 6 × 4 bytes (float32)
        # Y: num_samples × n_joints × 4 bytes
        # Asumiendo 6 articulaciones promedio
        size_bytes = self.num_samples * (6 + 6) * 4
        size_mb = size_bytes / (1024 * 1024)
        return f"{size_mb:.2f}"
    
    def validate(self):
        """Valida el nombre ingresado"""
        name = self.name_entry.get().strip()
        
        if not name:
            messagebox.showerror("Error", "Debe ingresar un nombre para el dataset")
            return False
        
        # Validar caracteres permitidos
        invalid_chars = ['/', '\\', ':', '*', '?', '"', '<', '>', '|']
        if any(char in name for char in invalid_chars):
            messagebox.showerror("Error", 
                               f"El nombre contiene caracteres no permitidos: {', '.join(invalid_chars)}")
            return False
        
        self.result_name = name
        return True
    
    def apply(self):
        """Se ejecuta cuando se acepta el diálogo"""
        pass  # El resultado ya se guardó en validate()


class DatasetProgressDialog(tk.Toplevel):
    """Diálogo de progreso para generación de dataset"""
    
    def __init__(self, parent, num_samples):
        super().__init__(parent)
        self.title("Generando Dataset")
        self.geometry("500x250")
        self.resizable(False, False)
        
        # Centrar ventana
        self.transient(parent)
        self.grab_set()
        
        self.num_samples = num_samples
        self.cancelled = False
        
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
        ttk.Label(main_frame, text="Generando Dataset de Entrenamiento", 
                 font=("Arial", 12, "bold")).pack(pady=(0, 20))
        
        # Información
        info_frame = ttk.Frame(main_frame)
        info_frame.pack(fill="x", pady=10)
        
        self.info_label = ttk.Label(info_frame, 
                                    text=f"Calculando cinemática directa...\n0 de {self.num_samples:,} muestras")
        self.info_label.pack()
        
        # Barra de progreso
        self.progress_bar = ttk.Progressbar(main_frame, length=400, mode='determinate')
        self.progress_bar.pack(pady=10)
        
        # Porcentaje
        self.percent_label = ttk.Label(main_frame, text="0%", font=("Arial", 10))
        self.percent_label.pack(pady=5)
        
        # Tiempo estimado
        self.time_label = ttk.Label(main_frame, text="Tiempo estimado: Calculando...")
        self.time_label.pack(pady=5)
        
        # Botón cancelar
        self.cancel_btn = ttk.Button(main_frame, text="Cancelar", command=self.cancel)
        self.cancel_btn.pack(pady=10)
    
    def update_progress(self, progress, current, total, elapsed_time=None):
        """Actualiza el progreso"""
        self.progress_bar['value'] = progress
        self.percent_label.config(text=f"{progress:.1f}%")
        self.info_label.config(text=f"Procesando muestra {current:,} de {total:,}")
        
        # Calcular tiempo estimado
        if elapsed_time and current > 0:
            time_per_sample = elapsed_time / current
            remaining_samples = total - current
            estimated_remaining = time_per_sample * remaining_samples
            
            if estimated_remaining < 60:
                time_str = f"Tiempo estimado restante: {estimated_remaining:.0f} segundos"
            else:
                time_str = f"Tiempo estimado restante: {estimated_remaining/60:.1f} minutos"
            
            self.time_label.config(text=time_str)
        
        self.update()
    
    def cancel(self):
        """Cancela la operación"""
        if messagebox.askyesno("Cancelar", "¿Está seguro de cancelar la generación del dataset?"):
            self.cancelled = True
            self.cancel_btn.config(state="disabled", text="Cancelando...")
    
    def finish(self, success=True, message=""):
        """Finaliza el diálogo"""
        if success:
            self.info_label.config(text="✓ Dataset generado exitosamente!")
            self.progress_bar['value'] = 100
            self.percent_label.config(text="100%")
            self.cancel_btn.config(text="Cerrar", command=self.destroy)
        else:
            self.info_label.config(text=f"✗ Error: {message}")
            self.cancel_btn.config(text="Cerrar", command=self.destroy)


def ask_dataset_name(parent, recommended_name, num_samples):
    """
    Muestra un diálogo para solicitar el nombre del dataset.
    
    Parameters:
        parent: Ventana padre
        recommended_name: Nombre recomendado
        num_samples: Número de muestras
    
    Returns:
        str: Nombre ingresado por el usuario o None si cancela
    """
    dialog = DatasetNameDialog(parent, "Guardar Dataset", recommended_name, num_samples)
    return dialog.result_name
