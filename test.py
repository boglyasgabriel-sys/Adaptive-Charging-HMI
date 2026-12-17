import tkinter as tk
from tkinter import RAISED, ttk
import scheduling_projet_3A as sp3a


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Exemple Tkinter")
        self.geometry("380x220")

        self.compteur = 0

        main_frame = ttk.Frame(self, padding=15)
        main_frame.pack(fill="both", expand=True)

        self.label = ttk.Label(main_frame, text="Compteur : 0", font=("Segoe UI", 12))
        self.label.pack(pady=(0, 10))

        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=(0, 10))

        ttk.Button(btn_frame, text="Incrémenter", command=self.incrementer).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Réinitialiser", command=self.reinitialiser).pack(side="left", padx=5)
        ttk.Button(btn_frame, text ="spider", cursor="spider").pack(side="left", padx=5)
        ttk.Button(btn_frame, text ="shuttle", cursor="shuttle").pack(side="left", padx=5)

        self.log = tk.Text(main_frame, height=6, state="disabled")
        self.log.pack(fill="both", expand=True)

    def incrementer(self):
        self.compteur += 1
        self.label.config(text=f"Compteur : {self.compteur}")
        self.ajouter_log(f"Nouvelle valeur : {self.compteur}")

    def reinitialiser(self):
        self.compteur = 0
        self.label.config(text="Compteur : 0")
        self.ajouter_log("Compteur remis à zéro.")

    def ajouter_log(self, message: str):
        self.log.config(state="normal")
        self.log.insert("end", message + "\n")
        self.log.see("end")
        self.log.config(state="disabled")


if __name__ == "__main__":
    app = App()
    app.mainloop()