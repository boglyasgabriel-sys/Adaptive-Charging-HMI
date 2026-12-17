import tkinter as tk
from tkinter import ttk
import scheduling_projet_3A as sp3a
from scheduling_projet_3A import Vehicule

#ajouter une liste de véhicule , une méthode qui permet l'affichage du planning, une initialisation du planning, et un suivit et recalcul du planning, puis de faire qu'il s'active à chaque fin de charge





class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Exemple Tkinter")
        self.geometry("380x220")


        main_frame = ttk.Frame(self, padding=15)
        main_frame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(main_frame, width=250, height=100, bg="ivory")
        self.canvas.pack(side="top", padx=5, pady=5)
        
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=(0, 10))

        self.label = ttk.Label(main_frame, text="Compteur : 0", font=("Segoe UI", 12))
        self.label.pack(pady=(0, 10))
        
        ttk.Button(btn_frame, text ="spider", cursor="spider").pack(side="left", padx=5)
        ttk.Button(btn_frame, text ="shuttle", cursor="shuttle").pack(side="left", padx=5)
        ttk.Button(btn_frame, text ="pirate", cursor="pirate").pack(side="left", padx=5)

if __name__ == "__main__":
    app = App()
    app.mainloop()