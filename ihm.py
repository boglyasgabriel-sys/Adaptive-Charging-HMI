import time
import math
import colorsys
import warnings
from collections import namedtuple
import tkinter as tk
from tkinter import ttk

import numpy as np

# Le code de scheduling n'est PAS modifié : on l'importe et on l'utilise tel quel
# (computePlan, decodSequences, init, Vehicule).
import scheduling_projet_3A as sched
from scheduling_projet_3A import Vehicule

#______________________________________________________________________________________________
#
# IHM de simulation interactive pour la planification adaptative de recharge (Tkinter)
#
#   - tout le temps "simulation" est en HEURES ;
#   - le plan renvoyé par computePlan est exprimé en temps RELATIF (Stc = durées des slots,
#     Svh = véhicule de chaque slot, -1 = attente) : on ne code que la durée des slots ;
#   - à chaque évènement (nouveau véhicule, départ anticipé) on décale tous les temps de façon
#     à ce que "maintenant" devienne 0, et on relance computePlan avec comme conditions initiales
#     l'état courant (SoC actuels, véhicules présents, bornes occupées pré-affectées) ;
#   - la variable t_offset garde en mémoire l'heure ABSOLUE qui correspond au 0 du plan courant,
#     et t_init le 0 initial de la simulation : temps absolu = t_offset + temps relatif.
#______________________________________________________________________________________________

EPS = 1e-9
SOC_FULL = 1.0 - 1e-6       # seuil au-delà duquel un véhicule est considéré comme plein
MAX_TRIES = 12              # nombre maximum d'appels de computePlan pour obtenir un plan valide
TICK_MS = 30                # période de rafraîchissement de l'IHM (ms)
BASE_RATE = 0.5             # vitesse "x1" : heures simulées par seconde réelle
SPEEDS = [1, 2, 5, 10, 20, 50]

# un slot de charge en temps absolu : borne, véhicule (indice global), début, fin
Slot = namedtuple("Slot", "st vh t0 t1")


# véhicule de la simulation : même structure de données que Vehicule (temps ABSOLUS), plus l'état courant
class VehiculeSim(Vehicule):
    def __init__(self, vh_id, Ta, Td, Tfc, SoCi):
        super().__init__(Ta, Td, Tfc, SoCi, -1)
        self.id = vh_id
        self.soc = SoCi     # SoC courant (mis à jour au fil du temps simulé)


#______________________________________________________________________________________________
#
# Moteur de simulation (sans aucune dépendance à Tkinter)
#______________________________________________________________________________________________

class SimCore:
    def __init__(self, vehicules, Nst, optWeights):
        self.Nst = Nst
        self.optWeights = optWeights
        self.t_init = 0.0       # le 0 initial de la simulation (ne change jamais)
        self.t_offset = 0.0     # heure absolue correspondant au 0 du plan courant
        self.t = 0.0            # heure courante (absolue)
        self.fleet = [VehiculeSim(i, v.Ta, v.Td, v.Tfc, v.SoCi) for i, v in enumerate(vehicules)]
        self.history = []       # slots déjà exécutés (plans précédents), temps absolus
        self.plan = []          # slots du plan courant, temps absolus
        self.n_replans = 0

    # ---------- état ----------

    def occupants(self):
        """Dictionnaire {borne: véhicule} des véhicules en train de charger à l'heure courante."""
        occ = {}
        for s in self.plan:
            if s.t0 - EPS <= self.t < s.t1 - EPS:
                occ[s.st] = s.vh
        return occ

    def present(self):
        """Véhicules présents sur le site à l'heure courante."""
        return [v for v in self.fleet if v.Ta <= self.t + EPS and v.Td > self.t + EPS]

    def status(self, v, occ):
        if v.Td <= self.t + EPS:
            return "parti"
        if v.Ta > self.t + EPS:
            return "arrive à %.1f h" % v.Ta
        for s, vid in occ.items():
            if vid == v.id:
                return "en charge (st%d)" % s
        if v.soc >= SOC_FULL:
            return "plein"
        return "en attente"

    def t_end(self):
        return max(v.Td for v in self.fleet)

    def x_max(self):
        xm = self.t_end()
        for s in self.plan:
            xm = max(xm, s.t1)
        return max(math.ceil(xm), 1)

    def next_slot_end(self):
        """Prochain slot de charge qui se termine strictement après l'heure courante."""
        best = None
        for s in self.plan:
            if s.t1 > self.t + EPS and (best is None or s.t1 < best.t1):
                best = s
        return best

    # ---------- avancement du temps ----------

    def progress_to(self, t_new):
        """Fait avancer le temps simulé jusqu'à t_new et met à jour les SoC selon le plan courant."""
        t_prev = self.t
        for s in self.plan:
            v = self.fleet[s.vh]
            ov = min(s.t1, t_new, v.Td) - max(s.t0, t_prev)
            if ov > 0:
                v.soc = min(1.0, v.soc + ov / v.Tfc)
        self.t = t_new

    # ---------- évènements ----------

    def depart(self, vh_id):
        """Le véhicule part maintenant (avant l'heure prévue)."""
        v = self.fleet[vh_id]
        v.Td = min(v.Td, self.t)

    def add_vehicle(self, Tfc, SoCi, Tr):
        """Un nouveau véhicule arrive maintenant, pour une durée de stationnement Tr."""
        v = VehiculeSim(len(self.fleet), self.t, self.t + Tr, Tfc, SoCi)
        self.fleet.append(v)
        return v

    # ---------- replanification ----------

    def _commit_history(self, t):
        """Mémorise la partie déjà exécutée du plan courant."""
        for s in self.plan:
            if s.t0 < t - EPS:
                self.history.append(Slot(s.st, s.vh, s.t0, min(s.t1, t)))
        self.plan = []

    def replan(self):
        """Relance l'algorithme de planification à partir de l'état courant.
        Tous les temps sont décalés de façon que l'instant présent devienne 0."""
        t = self.t
        occupant = self.occupants()          # bornes occupées : elles restent affectées
        self._commit_history(t)
        self.t_offset = t                    # mémoire du 0 du plan courant (temps absolu)

        # véhicules à planifier : présents ou à venir, pas encore partis, pas encore pleins
        pre_ids = set(occupant.values())
        cands = [v for v in self.fleet if v.Td > t + 1e-6 and v.soc < SOC_FULL]
        # les véhicules pré-affectés sont placés en tête (ils ont Ta = 0 et une borne imposée)
        cands.sort(key=lambda v: (v.id not in pre_ids, v.Ta))

        self.n_replans += 1
        if not cands:
            return {"n": 0, "pre": 0}

        ids = [v.id for v in cands]
        pre = {}
        for i, v in enumerate(cands):
            for s, vid in occupant.items():
                if vid == v.id:
                    pre[i] = s

        def make_problem():
            # décalage des temps : Ta et Td relatifs à l'instant présent (0 = maintenant)
            # computePlan modifie les objets passés : on en fabrique des neufs à chaque appel
            return [Vehicule(max(0.0, v.Ta - t), v.Td - t, v.Tfc, v.soc, pre.get(i, -1))
                    for i, v in enumerate(cands)]

        Stc, Svh, tries = self._solve(make_problem, pre)

        # conversion séquences (durées) -> slots en temps absolu
        slots = []
        for st in range(self.Nst):
            cum = 0.0
            for d, vh in zip(Stc[st], Svh[st]):
                d = float(d)
                # on cumule les durées telles quelles (comme decodSequences) ; un slot de durée
                # négative ou nulle (véhicule jamais servi avant son départ) n'est pas un vrai slot
                if vh >= 0 and d > EPS:
                    slots.append(Slot(st, ids[int(vh)], t + cum, t + cum + d))
                cum += d
        self.plan = slots
        return {"n": len(cands), "pre": len(pre), "tries": tries}

    @staticmethod
    def _is_valid(pv, Svh, pre, Nst):
        """Plan exploitable en simulation : véhicules déjà branchés en tête de leur borne avec une charge
        non nulle, et aucune durée de charge négative (véhicule jamais servi avant son départ)."""
        seqs = [[int(v) for v in Svh[s] if v >= 0] for s in range(Nst)]
        if any(seqs[s][:1] != [p] or pv[p].Tce <= EPS for p, s in pre.items()):
            return False
        return not any(v.Tce < -EPS for v in pv)

    def _solve(self, make_problem, pre):
        """Appel de computePlan (inchangé).

        L'algorithme statique ne garantit pas deux choses dont la simulation a besoin :
          1. un véhicule déjà branché sur une borne doit y rester, en tête de séquence (la phase de
             permutations aléatoires peut insérer un autre véhicule devant lui) ;
          2. un véhicule qui ne peut pas être servi avant son départ obtient une durée de charge négative
             dans decodSequences, ce qui fait reculer le temps cumulé de la borne (chevauchements).
        computePlan étant aléatoire, on le relance (quelques essais) jusqu'à obtenir un plan valide.
        En dernier recours, on corrige les séquences du dernier essai (mêmes véhicules, mêmes ratios de
        charge) puis on les redécode avec la fonction decodSequences d'origine."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tries in range(1, MAX_TRIES + 1):
                pv = make_problem()
                out = sched.computePlan(pv, self.Nst, self.optWeights)
                Stc, Svh = out[0], out[1]
                if self._is_valid(pv, Svh, pre, self.Nst):
                    return Stc, Svh, tries
            # --- réparation du dernier essai ---
            for _ in range(len(pv) + 2):
                seqs = [[int(v) for v in Svh[s] if v >= 0] for s in range(self.Nst)]
                # ratio de charge par défaut : moyenne des ratios des véhicules effectivement chargés
                rts = [pv[v].Tce / pv[v].Tcc for q in seqs for v in q if pv[v].Tce > EPS and pv[v].Tcc > 0]
                rT_def = min(float(np.mean(rts)), 1.0) if rts else 1.0
                dirty = False
                for p, s in pre.items():                     # 1) pré-affectés en tête de leur borne
                    if seqs[s][:1] != [p]:
                        for q in seqs:
                            if p in q:
                                q.remove(p)
                        seqs[s].insert(0, p)
                        dirty = True
                for q in seqs:                               # 2) suppression des durées négatives
                    for v in list(q):
                        if pv[v].Tce < -EPS and v not in pre:
                            q.remove(v)
                            dirty = True
                if not dirty:
                    break
                SeqOpt = []
                for s in range(self.Nst):
                    if seqs[s]:
                        rT = []
                        for v in seqs[s]:
                            if pv[v].Tcc <= 0:
                                rT.append(0.0)
                            elif pv[v].Tce <= EPS and v in pre:
                                rT.append(rT_def)
                            else:
                                rT.append(min(max(pv[v].Tce / pv[v].Tcc, 0.0), 1.0))
                        SeqOpt.append(np.array([seqs[s], rT], dtype=float))
                    else:
                        SeqOpt.append(np.empty(0))
                # decodSequences remet à jour pv (Tsc, Tce, st, SoCf) et renvoie les séquences
                Stc, Svh = sched.decodSequences(pv, self.optWeights, SeqOpt, True)
        return Stc, Svh, MAX_TRIES


#______________________________________________________________________________________________
#
# Fenêtre d'évènement : faire partir un véhicule présent / ajouter un nouveau véhicule
#______________________________________________________________________________________________

class EventDialog(tk.Toplevel):
    def __init__(self, app, title, slot_end):
        super().__init__(app.root)
        self.app = app
        self.core = app.core
        self.changed = False
        self.resume = False
        self.title("Évènement")
        self.transient(app.root)
        self.resizable(False, False)
        pad = {"padx": 8, "pady": 4}

        ttk.Label(self, text=title, font=("TkDefaultFont", 10, "bold")).pack(anchor="w", **pad)

        # --- départ d'un véhicule ---
        lf1 = ttk.LabelFrame(self, text="Faire partir un véhicule présent")
        lf1.pack(fill="x", **pad)
        cols = ("veh", "st", "soc", "td")
        self.tree = ttk.Treeview(lf1, columns=cols, show="headings", height=7, selectmode="browse")
        for c, txt, w in (("veh", "Véhicule", 80), ("st", "Borne", 140), ("soc", "SoC", 70), ("td", "Départ prévu (h)", 130)):
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="x", padx=6, pady=4)
        ttk.Button(lf1, text="Faire partir le véhicule sélectionné", command=self.do_depart).pack(anchor="e", padx=6, pady=4)

        # --- nouveau véhicule ---
        P = app.params
        rng = np.random.default_rng()
        self.var_tfc = tk.StringVar(value="%.1f" % (P["Tc_min"] + (P["Tc_max"] - P["Tc_min"]) * rng.random()))
        self.var_soc = tk.StringVar(value="%d" % round(100 * (P["SoCi_min"] + (P["SoCi_max"] - P["SoCi_min"]) * rng.random())))
        self.var_tr = tk.StringVar(value="%.1f" % (P["Tr_min"] + (P["Tr_max"] - P["Tr_min"]) * rng.random()))
        lf2 = ttk.LabelFrame(self, text="Ajouter un nouveau véhicule (arrive maintenant)")
        lf2.pack(fill="x", **pad)
        for i, (txt, var) in enumerate((("Temps de pleine charge (h)", self.var_tfc),
                                        ("SoC initial (%)", self.var_soc),
                                        ("Durée de stationnement (h)", self.var_tr))):
            ttk.Label(lf2, text=txt).grid(row=i, column=0, sticky="w", padx=6, pady=2)
            ttk.Entry(lf2, textvariable=var, width=8, justify="right").grid(row=i, column=1, padx=6, pady=2)
        self.lbl_err = ttk.Label(lf2, text="", foreground="#b00020")
        self.lbl_err.grid(row=3, column=0, sticky="w", padx=6)
        ttk.Button(lf2, text="Ajouter le véhicule", command=self.do_add).grid(row=3, column=1, sticky="e", padx=6, pady=4)

        # --- fermeture ---
        fr = ttk.Frame(self)
        fr.pack(fill="x", **pad)
        if slot_end:
            ttk.Button(fr, text="Continuer ▶", command=lambda: self.close(True)).pack(side="right", padx=4)
            ttk.Button(fr, text="Rester en pause ⏸", command=lambda: self.close(False)).pack(side="right", padx=4)
            self.protocol("WM_DELETE_WINDOW", lambda: self.close(False))
            self.bind("<Return>", lambda e: self.close(True))
        else:
            ttk.Button(fr, text="Fermer", command=lambda: self.close(False)).pack(side="right", padx=4)
            self.protocol("WM_DELETE_WINDOW", lambda: self.close(False))
            self.bind("<Return>", lambda e: self.close(False))
        self.bind("<Escape>", lambda e: self.close(False))

        self.refresh()
        self.update_idletasks()
        self.geometry("+%d+%d" % (app.root.winfo_rootx() + 80, app.root.winfo_rooty() + 80))
        self.wait_visibility()
        self.grab_set()

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        occ = self.core.occupants()
        st_of = {vid: s for s, vid in occ.items()}
        for v in self.core.present():
            borne = ("st%d (en charge)" % st_of[v.id]) if v.id in st_of else ("plein" if v.soc >= SOC_FULL else "en attente")
            self.tree.insert("", "end", iid=str(v.id),
                             values=("vh%d" % v.id, borne, "%d %%" % round(100 * v.soc), "%.2f" % v.Td))

    def do_depart(self):
        sel = self.tree.selection()
        if not sel:
            return
        vid = int(sel[0])
        self.core.depart(vid)
        self.app.log("t = %.2f h : vh%d part plus tôt que prévu" % (self.core.t, vid))
        self.changed = True
        self.refresh()

    def do_add(self):
        try:
            tfc = float(self.var_tfc.get().replace(",", "."))
            soc = float(self.var_soc.get().replace(",", ".")) / 100.0
            tr = float(self.var_tr.get().replace(",", "."))
            if tfc <= 0 or tr <= 0 or not (0.0 <= soc < 1.0):
                raise ValueError
        except ValueError:
            self.lbl_err.config(text="Valeurs invalides")
            return
        self.lbl_err.config(text="")
        v = self.core.add_vehicle(tfc, soc, tr)
        self.app.log("t = %.2f h : arrivée de vh%d (Tfc = %.1f h, SoC = %d %%, départ à %.2f h)"
                     % (self.core.t, v.id, tfc, round(100 * soc), v.Td))
        self.changed = True
        self.refresh()

    def close(self, resume):
        self.resume = resume
        self.grab_release()
        self.destroy()


#______________________________________________________________________________________________
#
# Application Tkinter
#______________________________________________________________________________________________

class App:
    def __init__(self, paramsInit, optWeights):
        self.params = paramsInit
        self.optWeights = optWeights
        self.running = False
        self.modal = False
        self.speed_idx = 0
        self.last = time.perf_counter()
        self.last_table = 0.0
        self.finished = False

        self.root = tk.Tk()
        self.root.title("Smart charging - simulation de planification adaptative")
        self.root.geometry("1250x780")
        self.root.minsize(900, 600)
        self._build_ui()
        self.new_scenario()
        self.root.after(TICK_MS, self.tick)

    # ---------- construction de l'interface ----------

    def _build_ui(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)
        self.btn_play = ttk.Button(top, text="▶ Lecture", width=12, command=self.toggle_run)
        self.btn_play.pack(side="left", padx=2)
        self.btn_slow = ttk.Button(top, text="⏪ Ralentir", command=lambda: self.change_speed(-1))
        self.btn_slow.pack(side="left", padx=2)
        self.btn_fast = ttk.Button(top, text="⏩ Accélérer", command=lambda: self.change_speed(+1))
        self.btn_fast.pack(side="left", padx=2)
        self.lbl_speed = ttk.Label(top, text="", width=10)
        self.lbl_speed.pack(side="left", padx=6)
        self.btn_event = ttk.Button(top, text="Évènement (départ / arrivée)…", command=self.manual_event)
        self.btn_event.pack(side="left", padx=14)
        self.var_popup = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Fenêtre d'évènement à chaque fin de slot", variable=self.var_popup).pack(side="left", padx=6)
        ttk.Button(top, text="Nouveau scénario", command=self.new_scenario).pack(side="right", padx=2)

        self.canvas = tk.Canvas(self.root, bg="#fafafa", highlightthickness=1, highlightbackground="#c0c0c0", height=330)
        self.canvas.pack(fill="both", expand=True, padx=8)

        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", padx=8, pady=6)
        cols = ("veh", "ta", "td", "soc", "etat")
        self.tree = ttk.Treeview(bottom, columns=cols, show="headings", height=9)
        for c, txt, w in (("veh", "Véhicule", 80), ("ta", "Arrivée (h)", 90), ("td", "Départ (h)", 90),
                          ("soc", "SoC", 70), ("etat", "État", 150)):
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(side="left", fill="y")
        logfr = ttk.Frame(bottom)
        logfr.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.txt_log = tk.Text(logfr, height=9, state="disabled", wrap="word", font=("TkFixedFont", 9))
        sb = ttk.Scrollbar(logfr, command=self.txt_log.yview)
        self.txt_log.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt_log.pack(side="left", fill="both", expand=True)

        self.root.bind("<space>", lambda e: self.toggle_run())

    # ---------- scénario ----------

    def new_scenario(self):
        vehicules, Nst = sched.init(self.params)     # initialisation aléatoire (code d'origine)
        self.core = SimCore(vehicules, Nst, self.optWeights)
        self.running = False
        self.finished = False
        self.tree.delete(*self.tree.get_children())
        self.txt_log.config(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.config(state="disabled")
        self.replan("plan initial")
        self.update_buttons()
        self.refresh_table(force=True)

    def log(self, msg):
        self.txt_log.config(state="normal")
        self.txt_log.insert("end", msg + "\n")
        self.txt_log.see("end")
        self.txt_log.config(state="disabled")

    def replan(self, reason):
        t0 = time.perf_counter()
        info = self.core.replan()
        self.log("t = %.2f h : replanification (%s) - %d véhicules planifiés, %d bornes conservées [%.2f s, %d essai(s)]"
                 % (self.core.t, reason, info["n"], info["pre"], time.perf_counter() - t0, info.get("tries", 0)))

    # ---------- commandes ----------

    def toggle_run(self):
        if self.modal:
            return
        if self.running:
            self.running = False
        else:
            if self.core.t >= self.core.t_end() - EPS:
                return
            self.running = True
            self.last = time.perf_counter()
        self.update_buttons()

    def change_speed(self, d):
        self.speed_idx = min(max(self.speed_idx + d, 0), len(SPEEDS) - 1)
        self.update_buttons()

    def update_buttons(self):
        self.btn_play.config(text="⏸ Pause" if self.running else "▶ Lecture")
        self.lbl_speed.config(text="Vitesse ×%d" % SPEEDS[self.speed_idx])
        self.btn_event.config(state="disabled" if self.running else "normal")
        self.btn_slow.config(state="normal" if self.speed_idx > 0 else "disabled")
        self.btn_fast.config(state="normal" if self.speed_idx < len(SPEEDS) - 1 else "disabled")

    def manual_event(self):
        """Évènement pendant la pause : départ d'un véhicule ou arrivée d'un nouveau."""
        if self.running or self.modal:
            return
        self.modal = True
        dlg = EventDialog(self, "Évènement à t = %.2f h (pause)" % self.core.t, slot_end=False)
        self.root.wait_window(dlg)
        self.modal = False
        if dlg.changed:
            self.replan("évènement")
            self.finished = False
        self.last = time.perf_counter()
        self.refresh_table(force=True)

    def on_slot_end(self, slot):
        """Fin d'un slot : on se met en pause et on propose un évènement."""
        self.running = False
        self.update_buttons()
        self.redraw()
        self.refresh_table(force=True)
        self.root.update_idletasks()
        self.modal = True
        dlg = EventDialog(self, "Fin de slot : vh%d sur st%d, t = %.2f h" % (slot.vh, slot.st, self.core.t), slot_end=True)
        self.root.wait_window(dlg)
        self.modal = False
        if dlg.changed:
            self.replan("évènement")
        self.running = dlg.resume
        self.last = time.perf_counter()
        self.update_buttons()
        self.refresh_table(force=True)

    # ---------- boucle temporelle ----------

    def tick(self):
        self.root.after(TICK_MS, self.tick)
        now = time.perf_counter()
        dt_real = min(now - self.last, 0.1)
        self.last = now
        if self.running and not self.modal:
            self.advance(dt_real * BASE_RATE * SPEEDS[self.speed_idx])
        self.redraw()
        self.refresh_table()

    def advance(self, dt_sim):
        core = self.core
        t_target = core.t + dt_sim
        ev_slot = core.next_slot_end() if self.var_popup.get() else None
        t_end = core.t_end()
        kind = None
        if ev_slot is not None and ev_slot.t1 <= t_target and ev_slot.t1 <= t_end:
            t_target, kind = ev_slot.t1, "slot"
        if t_end <= t_target and (kind is None or t_end < t_target):
            t_target, kind = t_end, "end"
        core.progress_to(t_target)
        if kind == "slot":
            self.on_slot_end(ev_slot)
        elif kind == "end":
            self.running = False
            self.finished = True
            self.log("t = %.2f h : fin de la simulation" % core.t)
            self.update_buttons()

    # ---------- affichage ----------

    @staticmethod
    def vh_color(i, pale=False):
        h = (i * 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.55, 0.92)
        if pale:
            r, g, b = [c + (1 - c) * 0.65 for c in (r, g, b)]
        return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))

    def redraw(self):
        c = self.canvas
        W, H = c.winfo_width(), c.winfo_height()
        if W < 120 or H < 80:
            return
        c.delete("all")
        core = self.core
        Nst = core.Nst
        ml, mr, mt, mb = 60, 20, 42, 36
        xm = core.x_max()
        pw = W - ml - mr
        rh = (H - mt - mb) / Nst

        def X(t):
            return ml + pw * t / xm

        c.create_text(ml, 12, text="Schedule by station", anchor="w", font=("TkDefaultFont", 11, "bold"))
        for s in range(Nst):
            y0 = mt + s * rh
            c.create_rectangle(ml, y0, W - mr, y0 + rh, fill="#eef1f5" if s % 2 == 0 else "#ffffff", outline="#d0d0d0")
            c.create_text(ml - 8, y0 + rh / 2, text="st%d" % s, anchor="e", font=("TkDefaultFont", 10))
        step = 1 if xm <= 24 else (2 if xm <= 48 else 5)
        k = 0
        while k <= xm:
            x = X(k)
            c.create_line(x, mt, x, H - mb, fill="#dcdcdc")
            c.create_text(x, H - mb + 12, text=str(k), fill="#555555")
            k += step
        c.create_text(ml + pw / 2, H - 9, text="time (h)", fill="#555555")

        # slots exécutés (historique) et slots du plan courant
        tcur = core.t
        pad = 5
        for sl in core.history + core.plan:
            y0 = mt + sl.st * rh + pad
            y1 = mt + (sl.st + 1) * rh - pad
            col, colp = self.vh_color(sl.vh), self.vh_color(sl.vh, pale=True)
            if sl.t1 <= tcur:
                c.create_rectangle(X(sl.t0), y0, X(sl.t1), y1, fill=col, outline="#555555")
            elif sl.t0 >= tcur:
                c.create_rectangle(X(sl.t0), y0, X(sl.t1), y1, fill=colp, outline="#888888", dash=(3, 2))
            else:
                c.create_rectangle(X(sl.t0), y0, X(tcur), y1, fill=col, outline="#555555")
                c.create_rectangle(X(tcur), y0, X(sl.t1), y1, fill=colp, outline="#888888", dash=(3, 2))
            if X(sl.t1) - X(sl.t0) > 26:
                c.create_text((X(sl.t0) + X(sl.t1)) / 2, (y0 + y1) / 2, text="vh%d" % sl.vh, fill="#333333")

        # barre de temps
        x = X(tcur)
        c.create_line(x, mt - 10, x, H - mb, fill="#d32f2f", width=2)
        c.create_rectangle(x - 36, mt - 28, x + 36, mt - 11, fill="#d32f2f", outline="")
        c.create_text(x, mt - 19.5, text="t = %.2f h" % tcur, fill="white", font=("TkDefaultFont", 9, "bold"))

        h = int(tcur)
        m = int(round((tcur - h) * 60))
        if m == 60:
            h, m = h + 1, 0
        etat = "terminé" if self.finished else ("lecture" if self.running else "pause")
        c.create_text(W - mr, 12, anchor="e", font=("TkDefaultFont", 10),
                      text="t = %.2f h  (%02d h %02d min)  -  %s" % (tcur, h, m, etat))

    def refresh_table(self, force=False):
        now = time.perf_counter()
        if not force and now - self.last_table < 0.25:
            return
        self.last_table = now
        core = self.core
        occ = core.occupants()
        for v in core.fleet:
            vals = ("vh%d" % v.id, "%.2f" % v.Ta, "%.2f" % v.Td, "%d %%" % round(100 * v.soc), core.status(v, occ))
            iid = str(v.id)
            if self.tree.exists(iid):
                self.tree.item(iid, values=vals)
            else:
                self.tree.insert("", "end", iid=iid, values=vals)

    def run(self):
        self.root.mainloop()


#______________________________________________________________________________________________
#
# main : définition des paramètres et lancement de l'IHM
#______________________________________________________________________________________________

def main():

    # poids du critère d'optimisation (inchangés)
    optWeights = {
        "Tmax": 1e-12,
        "Cm": 1.0,
        "Cs": 1.0,
        }

    # paramètres pour l'initialisation aléatoire (inchangés)
    paramsInit = {
        "Nvh": 16,
        "Nst": 4,
        "Ta_max": 12.0,
        "Tr_min": 6.0,
        "Tr_max": 8.0,
        "Tc_min": 5.0,
        "Tc_max": 7.0,
        "SoCi_min": 0.1,
        "SoCi_max": 0.5,
        "doInitSt": False,
        }

    app = App(paramsInit, optWeights)
    app.run()

if __name__ == "__main__":
    main()






































