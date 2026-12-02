import tkinter as tk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import os
import json
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from scipy import stats
from scipy.stats import multivariate_normal
from scipy.cluster.vq import kmeans2
from tkinter import messagebox, font, scrolledtext, filedialog, OptionMenu, ttk
from PIL import Image, ImageTk
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from itertools import combinations


GALLERY_DIR = "em_gallery"
GALLERY_UNI_DIR = os.path.join(GALLERY_DIR, "Univariadas")
GALLERY_BIV_DIR = os.path.join(GALLERY_DIR, "Bivariadas")
CARPETA_DIAGNOSTICO = "diagnostico"
DIAG_UNI_DIR = os.path.join(CARPETA_DIAGNOSTICO, "Univariados")
DIAG_BIV_DIR = os.path.join(CARPETA_DIAGNOSTICO, "Bivariados")
RECORDS_FILE = "em_saved_records.json"
GALLERY_MULTI_DIR = os.path.join(GALLERY_DIR, "Multivariadas")
DIAG_MULTI_DIR = os.path.join(CARPETA_DIAGNOSTICO, "Multivariados")
PCA_COMBOS_FILE = "pca_saved_combos.json"

def load_pca_combos():
    if not os.path.exists(PCA_COMBOS_FILE):
        return []
    try:
        with open(PCA_COMBOS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def save_pca_combos_list(new_entries):
    existing = load_pca_combos()
    by_name = {item["name"]: item for item in existing}
    for entry in new_entries:
        by_name[entry["name"]] = entry
    merged = sorted(by_name.values(), key=lambda x: (x.get("source", ""), x.get("k", 0)))
    with open(PCA_COMBOS_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=4, ensure_ascii=False)

def load_saved_records():
    if not os.path.exists(RECORDS_FILE):
        return []
    try:
        with open(RECORDS_FILE, "r", encoding="utf-8") as f:
            records = json.load(f)
            return sorted(records, key=lambda r: r.get("short_name", "").lower(), reverse=True)
    except Exception:
        return []

def save_new_record(record):
    records = load_saved_records()
    existing_names = {r["short_name"] for r in records}
    base_name = record["short_name"]
    counter = 1
    while record["short_name"] in existing_names:
        record["short_name"] = f"{base_name}_v{counter}"
        counter += 1
    records.append(record)
    with open(RECORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=4, ensure_ascii=False)
    return record["short_name"]

def build_short_name(filename, col_name, iters, tol, init_method, tipo):
    match_vars = re.search(r"(\d+)\s*Var(?:iables)?(_Fisher|_Var)?", filename, re.IGNORECASE)
    if match_vars:
        crit_part = match_vars.group(2) if match_vars.group(2) else ""
        var_part = f"_{match_vars.group(1)}var{crit_part}"
    else:
        var_part = ""
    
    clean_col = re.sub(r"[^a-zA-Z0-9_-]", "", col_name.replace(" vs ", "_"))
    clean_init = init_method.replace("/", "-").lower()
    return f"{clean_col}{var_part}_{iters}iter_{tol}_{clean_init}_{tipo}"

def extract_vars_label(filename):
    if not filename:
        return ""
    match = re.search(r"(\d+)\s*Var", filename, re.IGNORECASE)
    return f" - {match.group(1)} variables" if match else ""


def apply_dark_theme_styles():
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Treeview", background="#2e2e5c", foreground="white", fieldbackground="#2e2e5c", borderwidth=0)
    style.map('Treeview', background=[('selected', '#9a7fdd')])
    style.configure("Treeview.Heading", background="#4b4b8f", foreground="white", relief="flat")

    style.configure("Custom.Vertical.TScrollbar", background="#4b4b8f", troughcolor="#1a1a2e", bordercolor="#1a1a2e", arrowcolor="white")
    style.map("Custom.Vertical.TScrollbar", background=[("active", "#9a7fdd")])
    style.configure("Custom.Horizontal.TScrollbar", background="#4b4b8f", troughcolor="#1a1a2e", bordercolor="#1a1a2e", arrowcolor="white")
    style.map("Custom.Horizontal.TScrollbar", background=[("active", "#9a7fdd")])

def create_styled_treeview(parent, cols, widths, stretch=False):
    apply_dark_theme_styles()
    
    border_frame = tk.Frame(parent, bg="#2e2e5c", highlightbackground="white", highlightthickness=1, bd=0)
    border_frame.pack(fill="both", expand=True)
    border_frame.grid_rowconfigure(0, weight=1)
    border_frame.grid_columnconfigure(0, weight=1)

    tree = ttk.Treeview(border_frame, columns=cols, show="headings")
    for c, w in zip(cols, widths):
        tree.heading(c, text=c)
        tree.column(c, width=w, minwidth=w, anchor="center", stretch=stretch)

    vsb = ttk.Scrollbar(border_frame, orient="vertical", command=tree.yview, style="Custom.Vertical.TScrollbar")
    hsb = ttk.Scrollbar(border_frame, orient="horizontal", command=tree.xview, style="Custom.Horizontal.TScrollbar")

    def auto_yscroll(first, last):
        if float(first) <= 0.0 and float(last) >= 1.0:
            vsb.grid_remove()
        else:
            vsb.grid(row=0, column=1, sticky="ns")
        vsb.set(first, last)

    def auto_xscroll(first, last):
        if float(first) <= 0.0 and float(last) >= 1.0:
            hsb.grid_remove()
        else:
            hsb.grid(row=1, column=0, sticky="ew")
        hsb.set(first, last)

    tree.configure(yscrollcommand=auto_yscroll, xscrollcommand=auto_xscroll)
    tree.grid(row=0, column=0, sticky="nsew")
    return tree

def create_styled_scrollable_frame(parent, bg_color="#1a1a2e", allow_x=False):
    apply_dark_theme_styles()
    container = tk.Frame(parent, bg=bg_color)
    container.pack(fill="both", expand=True)
    container.grid_rowconfigure(0, weight=1)
    container.grid_columnconfigure(0, weight=1)

    canvas = tk.Canvas(container, bg=bg_color, highlightthickness=0, bd=0)
    vsb = ttk.Scrollbar(container, orient="vertical", command=canvas.yview, style="Custom.Vertical.TScrollbar")
    
    def auto_yscroll(first, last):
        if float(first) <= 0.0 and float(last) >= 1.0:
            vsb.grid_remove()
        else:
            vsb.grid(row=0, column=1, sticky="ns")
        vsb.set(first, last)

    canvas.configure(yscrollcommand=auto_yscroll)
    canvas.grid(row=0, column=0, sticky="nsew")

    if allow_x:
        def smooth_xview(*args):
            canvas.xview(*args)
            canvas.update_idletasks()

        hsb = ttk.Scrollbar(container, orient="horizontal", command=smooth_xview, style="Custom.Horizontal.TScrollbar")
        def auto_xscroll(first, last):
            if float(first) <= 0.0 and float(last) >= 1.0:
                hsb.grid_remove()
            else:
                hsb.grid(row=1, column=0, sticky="ew")
            hsb.set(first, last)
        canvas.configure(xscrollcommand=auto_xscroll)

    inner_frame = tk.Frame(canvas, bg=bg_color)
    inner_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=inner_frame, anchor="nw")
    
    return canvas, inner_frame   

def create_styled_text(parent, bg_color="#1a1a2e", fg_color="#d1c4e9", font_spec=("Consolas", 9), read_only=True):
    apply_dark_theme_styles()
    container = tk.Frame(parent, bg=bg_color)
    container.pack(fill="both", expand=True, padx=10, pady=10)
    container.grid_rowconfigure(0, weight=1)
    container.grid_columnconfigure(0, weight=1)

    txt = tk.Text(container, bg=bg_color, fg=fg_color, font=font_spec, relief="flat", wrap=tk.WORD, highlightthickness=0, bd=0)
    vsb = ttk.Scrollbar(container, orient="vertical", command=txt.yview, style="Custom.Vertical.TScrollbar")

    def auto_yscroll(first, last):
        if float(first) <= 0.0 and float(last) >= 1.0:
            vsb.grid_remove()
        else:
            vsb.grid(row=0, column=1, sticky="ns")
        vsb.set(first, last)

    txt.configure(yscrollcommand=auto_yscroll)
    txt.grid(row=0, column=0, sticky="nsew")
    return txt


class SavedRecordsWindow:
    def __init__(self, root, parent_window):
        self.root = root
        self.parent_window = parent_window
        self.window = tk.Toplevel(root)
        self.window.title("Historial de registros EM guardados")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=25, pady=25)
        main_container.pack(fill="both", expand=True)

        header = tk.Frame(main_container, bg="#1a1a2e")
        header.pack(fill="x", pady=(0, 20))
        tk.Button(header, text="Regresar", command=self.go_back, bg="#6c757d", fg="white", font=("Helvetica", 12, "bold"), relief="flat", width=15).pack(side="left")
        tk.Label(header, text="Historial de parámetros guardados (EM)", font=("Helvetica", 20, "bold"), bg="#1a1a2e", fg="white").pack(side="left", padx=20)
        tk.Button(header, text="Eliminar selección", command=self.delete_selected, bg="#dc3545", fg="white", font=("Helvetica", 11, "bold"), relief="flat", width=20).pack(side="right")

        cols = ("Nombre", "Tipo", "Iteraciones", "Tolerancia", "Archivo origen", "Parámetros N1 (Benigno)", "Parámetros N2 (Maligno)")
        widths = [225, 90, 80, 65, 225, 540, 540]
        self.tree = create_styled_treeview(main_container, cols, widths, stretch=False)

        self.tree.column("Nombre", anchor="w")
        self.tree.heading("Nombre", anchor="w")
        
        self.populate_table()
        
    def populate_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        records = load_saved_records()

        # Medir el ancho real en píxeles de Nombre, Tipo, N1 y N2
        tree_font = font.Font(family="TkDefaultFont", size=10)
        max_w_nom = max(tree_font.measure("Nombre") + 5, 225)
        max_w_tipo = max(tree_font.measure("Tipo") + 5, 90)
        max_w_p1 = max(tree_font.measure("Parámetros N1 (Benigno)") + 5, 540)
        max_w_p2 = max(tree_font.measure("Parámetros N2 (Maligno)") + 5, 540)

        for r in records:
            tol_lbl = r.get("tolerance", "1e-6")
            if r["type"] == "uni":
                p1 = f"π={r['pi1']:.8f}, μ={r['mu1']:.8f}, σ={r['sigma1']:.8f}"
                p2 = f"π={r['pi2']:.8f}, μ={r['mu2']:.8f}, σ={r['sigma2']:.8f}"
                tipo_lbl = "Univariado"
            elif r["type"] == "biv":
                c1_xy = r.get('cov1_xy', 0.0)
                c2_xy = r.get('cov2_xy', 0.0)
                p1 = f"π={r['pi1']:.8f}, μ=({r['mu1_x']:.8f},{r['mu1_y']:.8f}), σ=({r['sigma1_x']:.8f},{r['sigma1_y']:.8f}), σxy={c1_xy:.8f}"
                p2 = f"π={r['pi2']:.8f}, μ=({r['mu2_x']:.8f},{r['mu2_y']:.8f}), σ=({r['sigma2_x']:.8f},{r['sigma2_y']:.8f}), σxy={c2_xy:.8f}"
                tipo_lbl = "Bivariado"
            else:
                cols_str = ",".join(r.get("cols", []))
                m1_str = ",".join(f"{v:.8f}" for v in r.get("mu1", []))
                m2_str = ",".join(f"{v:.8f}" for v in r.get("mu2", []))
                s1_vals = np.sqrt(np.diag(np.array(r.get("cov1", [[0.0]]))))
                s2_vals = np.sqrt(np.diag(np.array(r.get("cov2", [[0.0]]))))
                s1_str = ",".join(f"{v:.8f}" for v in s1_vals)
                s2_str = ",".join(f"{v:.8f}" for v in s2_vals)
                p1 = f"π={r['pi1']:.8f}, μ=({m1_str}), σ=({s1_str}) [{cols_str}]"
                p2 = f"π={r['pi2']:.8f}, μ=({m2_str}), σ=({s2_str}) [{cols_str}]"
                tipo_lbl = f"Multivariado ({len(r.get('cols', []))}D)"

            nom_display = f"  {r['short_name']}"
            max_w_nom = max(max_w_nom, tree_font.measure(nom_display) + 5)
            max_w_tipo = max(max_w_tipo, tree_font.measure(tipo_lbl) + 5)
            max_w_p1 = max(max_w_p1, tree_font.measure(p1) + 5)
            max_w_p2 = max(max_w_p2, tree_font.measure(p2) + 5)

            self.tree.insert("", "end", values=(nom_display, tipo_lbl, r["iterations"], tol_lbl, r["source_file"], p1, p2))

        self.tree.column("Nombre", width=max_w_nom, minwidth=max_w_nom)
        self.tree.column("Tipo", width=max_w_tipo, minwidth=max_w_tipo)
        self.tree.column("Parámetros N1 (Benigno)", width=max_w_p1, minwidth=max_w_p1)
        self.tree.column("Parámetros N2 (Maligno)", width=max_w_p2, minwidth=max_w_p2)

    def delete_selected(self):
        sel = self.tree.selection()
        if not sel: return
        short_name = str(self.tree.item(sel[0])["values"][0]).strip()
        records = [r for r in load_saved_records() if r["short_name"] != short_name]
        with open(RECORDS_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=4, ensure_ascii=False)
        self.populate_table()

    def go_back(self):
        self.window.destroy()
        self.parent_window.deiconify()


# --- Clase Principal de la Aplicación ---
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Menú Principal - Simulador")
        apply_dark_theme_styles()
        try:
            os.makedirs(GALLERY_DIR, exist_ok=True)
            os.makedirs(GALLERY_UNI_DIR, exist_ok=True)
            os.makedirs(GALLERY_BIV_DIR, exist_ok=True)
            os.makedirs(CARPETA_DIAGNOSTICO, exist_ok=True)
            os.makedirs(DIAG_UNI_DIR, exist_ok=True)
            os.makedirs(DIAG_BIV_DIR, exist_ok=True)
            os.makedirs(GALLERY_MULTI_DIR, exist_ok=True)
            os.makedirs(DIAG_MULTI_DIR, exist_ok=True)

        except OSError as e:
            messagebox.showerror("Error", f"No se pudo crear carpeta:\n{e}")

        self.root.withdraw()
        self.show_main_menu()

    def show_main_menu(self):
        self.main_menu = tk.Toplevel(self.root)
        self.main_menu.title("Menú Principal")
        self.main_menu.attributes('-fullscreen', True)
        self.main_menu.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self.main_menu.configure(bg="#1a1a2e")

        title_font = font.Font(family="Helvetica", size=22, weight="bold")
        button_font = font.Font(family="Helvetica", size=14, weight="bold")

        content_frame = tk.Frame(self.main_menu, bg="#1a1a2e")
        content_frame.pack(expand=True)

        tk.Label(content_frame, text="Simulador EM y clasificador diagnóstico", font=title_font, bg="#1a1a2e", fg="white").pack(pady=(30, 20))

        simulator_commands = {
            "Algoritmo EM": lambda: self.open_simulator("Algoritmo EM", ["Número de Iteraciones"])
        }

        columns_frame = tk.Frame(content_frame, bg="#1a1a2e")
        columns_frame.pack(pady=10)

        left_frame = tk.Frame(columns_frame, bg="#1a1a2e")
        left_frame.pack(side="left", padx=20, anchor='n')
        right_frame = tk.Frame(columns_frame, bg="#1a1a2e")
        right_frame.pack(side="right", padx=20, anchor='n')

        for text, command in simulator_commands.items():
            tk.Button(left_frame, text=text, command=command, font=button_font, bg="#9a7fdd", fg="white", width=30, height=2, relief="flat").pack(pady=10)

        # --- Botones Adicionales ---
        tk.Button(left_frame, text="Clasificador diagnóstico", command=self.open_diagnosis, font=button_font, bg="#8b5ffa", fg="white", width=30, height=2, relief="flat").pack(pady=10)
        tk.Button(right_frame, text="Comparador de gráficas", command=self.open_comparator, font=button_font, bg="#8b5ffa", fg="white", width=30, height=2, relief="flat").pack(pady=10)
        tk.Button(right_frame, text="Verificar exactitud", command=self.open_accuracy, font=button_font, bg="#8b5ffa", fg="white", width=30, height=2, relief="flat").pack(pady=10)
        tk.Button(left_frame, text="Análisis PCA", command=self.open_pca, font=button_font, bg="#8b5ffa", fg="white", width=30, height=2, relief="flat").pack(pady=10)


        tk.Button(content_frame, text="Salir", command=self.root.destroy, font=button_font, bg="#dc3545", fg="white", width=30, height=2, relief="flat").pack(pady=(20, 10))

    def open_simulator(self, dist_type, params):
        self.main_menu.withdraw()
        SimulatorWindow(self.root, self.main_menu, dist_type, params)

    def open_comparator(self):
        self.main_menu.withdraw()
        ComparatorWindow(self.root, self.main_menu)

    def open_diagnosis(self):
        self.main_menu.withdraw()
        DiagnosisWindow(self.root, self.main_menu)
    
    def open_accuracy(self):
        self.main_menu.withdraw()
        AccuracyWindow(self.root, self.main_menu)
        
    def open_pca(self):
        self.main_menu.withdraw()
        PCAWindow(self.root, self.main_menu)



# --- CLASE: Comparación de Exactitud ---
class AccuracyWindow:
    def __init__(self, root, main_menu):
        self.root = root
        self.main_menu = main_menu
        self.window = tk.Toplevel(root)
        self.window.title("Verificar Exactitud de Diagnóstico")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_to_menu)

        self.df_root = None
        self.df_verify = None
        self.root_filename = ""
        self.verify_filename = ""
        self.accuracy_results = {}

        self.REPORT_DIR = "Informe de exactitud de diagnosticos"
        try:
            os.makedirs(self.REPORT_DIR, exist_ok=True)
        except OSError as e:
            messagebox.showerror("Error", f"No se pudo crear carpeta de reportes:\n{e}")

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=50, pady=30)
        main_container.pack(fill="both", expand=True)

        tk.Label(main_container, text="Verificación de Exactitud de Modelos", font=("Helvetica", 24, "bold"), bg="#1a1a2e", fg="white").pack(pady=(0, 30))

        # Botones Inferiores
        bottom_nav = tk.Frame(main_container, bg="#1a1a2e")
        bottom_nav.pack(side="bottom", fill="x", pady=(20, 0))

        tk.Button(bottom_nav, text="Regresar al menú", command=self.go_to_menu, bg="#6c757d", fg="white", font=("Helvetica", 12, "bold"), relief="flat", width=25).pack(side="left")
        tk.Button(bottom_nav, text="Comparar informes", command=self.open_report_comparator, bg="#9a7fdd", fg="white", font=("Helvetica", 12, "bold"), relief="flat", width=20).pack(side="left", padx=5)
        self.btn_download = tk.Button(bottom_nav, text="Descargar informe", command=self.generate_report, bg="#ff9800", fg="white", font=("Helvetica", 12, "bold"), relief="flat", width=25, state="disabled")
        self.btn_download.pack(side="right")

        # Carga de Archivos
        files_frame = tk.Frame(main_container, bg="#1a1a2e")
        files_frame.pack(fill="x", pady=(0, 20))

        root_frame = tk.LabelFrame(files_frame, text="1. Archivo de origen/raíz (Variable esperada: 'diagnosis')", bg="#2e2e5c", fg="cyan", font=("Helvetica", 12, "bold"), padx=20, pady=20)
        root_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self.lbl_root_status = tk.Label(root_frame, text="Ningún archivo cargado", bg="#2e2e5c", fg="#d1c4e9", font=("Helvetica", 10), wraplength=400)
        self.lbl_root_status.pack(pady=(0, 10))
        tk.Button(root_frame, text="Cargar archivo raíz", command=self.load_root_file, bg="#007bff", fg="white", font=("Helvetica", 11, "bold"), relief="flat").pack()

        verify_frame = tk.LabelFrame(files_frame, text="2. Archivo a verificar (Variable esperada: 'Diagnóstico')", bg="#2e2e5c", fg="magenta", font=("Helvetica", 12, "bold"), padx=20, pady=20)
        verify_frame.pack(side="right", fill="both", expand=True, padx=(10, 0))
        self.lbl_verify_status = tk.Label(verify_frame, text="Ningún archivo cargado", bg="#2e2e5c", fg="#d1c4e9", font=("Helvetica", 10), wraplength=400)
        self.lbl_verify_status.pack(pady=(0, 10))
        tk.Button(verify_frame, text="Cargar archivo a verificar", command=self.load_verify_file, bg="#9a7fdd", fg="white", font=("Helvetica", 11, "bold"), relief="flat").pack()

        self.btn_compare = tk.Button(main_container, text="3. Iniciar comparación", command=self.run_comparison, bg="#28a745", fg="white", font=("Helvetica", 12, "bold"), relief="flat", state="disabled", height=1)
        self.btn_compare.pack(fill="x", pady=10)

        results_frame = tk.LabelFrame(main_container, text="Resultados de exactitud", bg="#1a1a2e", fg="white", font=("Helvetica", 14, "bold"), padx=20, pady=20)
        results_frame.pack(fill="both", expand=True, pady=(0, 20))

        self.txt_results = create_styled_text(results_frame, bg_color="#2e2e5c", fg_color="white", font_spec=("Consolas", 12))
        self.txt_results.insert(tk.END, "Cargue ambos archivos e inicie la comparación para ver los resultados...")
        self.txt_results.config(state="disabled")

    def go_to_menu(self):
        self.window.destroy()
        self.main_menu.deiconify()

    def load_file_generic(self, expected_col, initial_dir=None):
        kwargs = {"filetypes": (("Excel/CSV", "*.xlsx *.csv"), ("All files", "*.*"))}
        if initial_dir and os.path.exists(initial_dir):
            kwargs["initialdir"] = initial_dir

        filepath = filedialog.askopenfilename(**kwargs)
        if not filepath: return None, None, None
        try:
            filename = os.path.basename(filepath)
            if filepath.endswith('.csv'): df = pd.read_csv(filepath)
            else: df = pd.read_excel(filepath)

            df.columns = df.columns.str.strip()

            if expected_col not in df.columns:
                messagebox.showerror("Error de Columna", f"El archivo no contiene la columna esperada: '{expected_col}'.\nColumnas encontradas: {list(df.columns)}")
                return None, filename, None
            return df, filename, len(df)
        except Exception as e:
            messagebox.showerror("Error de Carga", f"No se pudo cargar el archivo:\n{e}")
            return None, None, None

    def load_root_file(self):
        df, filename, rows = self.load_file_generic("diagnosis (M=malignant; B=benign)")
        if df is not None:
            self.df_root = df
            self.root_filename = os.path.splitext(filename)[0]
            self.lbl_root_status.config(text=f"Cargado: {filename}\n({rows} registros)", fg="cyan")
            self.check_ready()

    def load_verify_file(self):
        df, filename, rows = self.load_file_generic("Diagnóstico", initial_dir=CARPETA_DIAGNOSTICO)
        if df is not None:
            self.df_verify = df
            self.verify_filename = os.path.splitext(filename)[0]
            self.lbl_verify_status.config(text=f"Cargado: {filename}\n({rows} registros)", fg="magenta")
            self.check_ready()

    def check_ready(self):
        if self.df_root is not None and self.df_verify is not None:
            self.btn_compare.config(state="normal", bg="#28a745")
        else:
            self.btn_compare.config(state="disabled", bg="#6c757d")

    def run_comparison(self):
        if self.df_root is None or self.df_verify is None: return

        len_root = len(self.df_root)
        len_verify = len(self.df_verify)
        n_total = min(len_root, len_verify)

        if len_root != len_verify:
             messagebox.showwarning("Advertencia de Tamaño", f"Los archivos tienen diferente número de filas:\nRaíz: {len_root}\nVerificar: {len_verify}\n\nSe compararán solo las primeras {n_total} filas.")

        try:
            series_root = self.df_root["diagnosis (M=malignant; B=benign)"].iloc[:n_total].astype(str).str.strip().str.upper()
            series_verify = self.df_verify["Diagnóstico"].iloc[:n_total].astype(str).str.strip().str.upper()

            matches_mask = (series_root == series_verify)
            n_matches = matches_mask.sum()
            n_mismatches = n_total - n_matches
            accuracy = (n_matches / n_total) * 100 if n_total > 0 else 0

            true_pos = ((series_root == 'M') & (series_verify == 'M')).sum()
            true_neg = ((series_root == 'B') & (series_verify == 'B')).sum()
            false_pos = ((series_root == 'B') & (series_verify == 'M')).sum()
            false_neg = ((series_root == 'M') & (series_verify == 'B')).sum()
            
            total_malignos_reales = true_pos + false_neg
            total_benignos_reales = true_neg + false_pos

            sensibilidad = (true_pos / total_malignos_reales * 100) if total_malignos_reales > 0 else 0
            especificidad = (true_neg / total_benignos_reales * 100) if total_benignos_reales > 0 else 0

            self.accuracy_results = {
                "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "n_total": n_total,
                "n_matches": n_matches,
                "n_mismatches": n_mismatches,
                "accuracy": accuracy,
                "sensibilidad": sensibilidad,
                "especificidad": especificidad,
                "tp": true_pos, "tn": true_neg, "fp": false_pos, "fn": false_neg
            }

            report_text = f"--- RESULTADOS DE EXACTITUD ---\n"
            report_text += f"Fecha comparación:  {self.accuracy_results['date']}\n"
            report_text += f"Archivo raíz:       {self.root_filename}\n"
            report_text += f"Archivo Verificado: {self.verify_filename}\n"
            report_text += "-" * 56 + "\n"
            report_text += f"TOTAL REGISTROS COMPARADOS:. {n_total}\n"
            report_text += f"COINCIDENCIAS (Correctos):.. {n_matches}\n"
            report_text += f"DISCREPANCIAS (Errores):.... {n_mismatches}\n\n"
            report_text += f">>> EXACTITUD:.............. {accuracy:.7f} %\n"
            report_text += "-" * 56 + "\n"

            report_text += "--- PORCENTAJES POR CLASE ---\n"
            report_text += f"1. Sensibilidad (Malignos detectados correctos):\n"
            report_text += f"   >>> {sensibilidad:.4f}%  ({true_pos} de {total_malignos_reales} casos reales)\n\n"
            report_text += f"2. Especificidad (Benignos descartados correctos):\n"
            report_text += f"   >>> {especificidad:.4f}%  ({true_neg} de {total_benignos_reales} casos reales)\n"
            report_text += "-" * 56 + "\n"

            report_text += "Detalle (Asumiendo M=Positivo, B=Negativo):\n"
            report_text += f"Verdadero positivo (M correctos): {true_pos}\n"
            report_text += f"Verdadero negativo (B correctos): {true_neg}\n"
            report_text += f"Falso positivo (B predicho como M): {false_pos}\n"
            report_text += f"Falso negativo (M predicho como B): {false_neg}\n"

            self.txt_results.config(state="normal")
            self.txt_results.delete("1.0", tk.END)
            self.txt_results.insert(tk.END, report_text)
            self.txt_results.config(state="disabled")

            self.btn_download.config(state="normal")
            messagebox.showinfo("Comparación completada", f"Exactitud calculada: {accuracy:.3f}%")

        except Exception as e:
             messagebox.showerror("Error en comparación", f"Ocurrió un error al comparar los datos:\n{e}")

    def generate_report(self):
        if not self.accuracy_results: return

        try:
            existing_reports = [f for f in os.listdir(self.REPORT_DIR) if f.startswith("reporte_No") and f.endswith(".txt")]
            next_num = 1
            if existing_reports:
                nums = []
                for f in existing_reports:
                    try:
                        part = f.split("No")[1].split("_")[0]
                        nums.append(int(part))
                    except (IndexError, ValueError):
                        pass
                if nums:
                    next_num = max(nums) + 1

            def clean_name(s): return "".join(c for c in s.replace(" ", "_") if c.isalnum() or c in ('_', '-', '(', ')', '.'))
            safe_root = clean_name(self.root_filename)
            safe_verify = clean_name(self.verify_filename)

            base_suffix = f"({safe_root})_({safe_verify})"
            report_filename = f"reporte_No{next_num}_{base_suffix}.txt"

            if any(f"_{base_suffix}.txt" in f for f in existing_reports):
                version = 1
                while any(f"_{base_suffix}_V{version}.txt" in f for f in existing_reports):
                    version += 1
                report_filename = f"reporte_No{next_num}_{base_suffix}_V{version}.txt"

            report_path = os.path.join(self.REPORT_DIR, report_filename)

            report_content = self.txt_results.get("1.0", tk.END)

            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_content)

            messagebox.showinfo("Informe Guardado", f"Informe guardado exitosamente en:\n{self.REPORT_DIR}\n\nArchivo:\n{report_filename}")

        except Exception as e:
            messagebox.showerror("Error al Guardar Informe", f"No se pudo guardar el archivo de texto:\n{e}")


    def open_report_comparator(self):
        self.window.withdraw()
        ReportComparatorWindow(self.root, self.window)


# --- CLASE: Ventana de Diagnóstico ---
class DiagnosisWindow:
    def __init__(self, root, main_menu):
        self.root = root
        self.main_menu = main_menu
        self.window = tk.Toplevel(root)
        self.window.title("Clasificador de diagnóstico (GMM)")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_to_menu)

        self.df = None
        self.data = None
        self.loaded_base_filename = ""

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=20, pady=20)
        main_container.pack(fill="both", expand=True)

        tk.Label(main_container, text="Clasificador de diagnóstico", font=("Helvetica", 20, "bold"), bg="#1a1a2e", fg="white").pack(pady=(0, 20))

        controls_frame = tk.Frame(main_container, bg="#2e2e5c", padx=15, pady=15)
        controls_frame.pack(fill="x", pady=(0, 20))

        params_frame = tk.Frame(controls_frame, bg="#2e2e5c")
        params_frame.pack(side="left", fill="both", expand=True, padx=(0, 20))

        tk.Label(params_frame, text="Parámetros del modelo (obtenidos de EM)", font=("Helvetica", 14), bg="#2e2e5c", fg="white").pack(anchor="w", pady=(0, 10))

        self.selected_iters = ""
        self.selected_param_vars = ""
        self.selected_init_method = ""
        self.selected_tol = ""
        
        
        uni_records = [r for r in load_saved_records() if r.get("type") == "uni"]
        rec_names = [r["short_name"] for r in uni_records] if uni_records else ["Sin registros guardados"]
        
        sel_rec_frame = tk.Frame(params_frame, bg="#2e2e5c")
        sel_rec_frame.pack(fill="x", pady=(0, 8))
        tk.Label(sel_rec_frame, text="Cargar parámetros guardados:", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left")
        self.preset_var = tk.StringVar(value="Seleccionar registro...")
        preset_menu = OptionMenu(sel_rec_frame, self.preset_var, *rec_names, command=self.apply_saved_preset)
        preset_menu.config(bg="#1a1a2e", fg="white", highlightthickness=0, width=38)
        preset_menu.pack(side="left", padx=10)

        
        benign_frame = tk.LabelFrame(params_frame, text="Normal benigna (Cian)", bg="#2e2e5c", fg="cyan", font=("Helvetica", 12, "bold"))
        benign_frame.pack(fill="x", pady=5)
        self.benign_entries = self.create_param_entries(benign_frame, ["Media (μ)", "Desv. Std (σ)", "Peso (π)"])

        malignant_frame = tk.LabelFrame(params_frame, text="Normal maligna (Lila)", bg="#2e2e5c", fg="magenta", font=("Helvetica", 12, "bold"))
        malignant_frame.pack(fill="x", pady=5)

        #Slider de umbral de decisión
        thresh_frame = tk.Frame(params_frame, bg="#2e2e5c")
        thresh_frame.pack(fill="x", pady=(8, 0))
        tk.Label(thresh_frame, text="Umbral malignidad P(M):", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left")
        
        self.threshold_var = tk.DoubleVar(value=0.50)
        self.lbl_thresh_val = tk.Label(thresh_frame, text="0.50", bg="#2e2e5c", fg="cyan", font=("Consolas", 11, "bold"), width=5)
        self.lbl_thresh_val.pack(side="right")

        def on_thresh_slide(val):
            self.lbl_thresh_val.config(text=f"{float(val):.2f}")
            if self.tree_right.get_children():
                self.run_diagnosis(silent=True)

        thresh_slider = tk.Scale(
            thresh_frame, from_=0.10, to=0.90, resolution=0.01, orient="horizontal",
            variable=self.threshold_var, command=on_thresh_slide,
            bg="#2e2e5c", fg="white", troughcolor="#1a1a2e", activebackground="#9a7fdd",
            highlightthickness=0, showvalue=False, length=220
        )
        thresh_slider.pack(side="right", padx=10)


        self.malignant_entries = self.create_param_entries(malignant_frame, ["Media (μ)", "Desv. Std (σ)", "Peso (π)"])

        actions_frame = tk.Frame(controls_frame, bg="#2e2e5c")
        actions_frame.pack(side="right", fill="y")

        btn_font = ("Helvetica", 12, "bold")
        tk.Button(actions_frame, text="1. Cargar archivo (Componentes)", command=self.load_data, bg="#007bff", fg="white", font=btn_font, relief="flat", width=30).pack(pady=5)

        col_frame = tk.Frame(actions_frame, bg="#2e2e5c")
        col_frame.pack(pady=5, fill="x")
        tk.Label(col_frame, text="Var:", bg="#2e2e5c", fg="white").pack(side="left")
        self.column_var = tk.StringVar(value="Cargue archivo")
        self.column_menu = OptionMenu(col_frame, self.column_var, "")
        self.column_menu.config(bg="#1a1a2e", fg="white", highlightthickness=0, width=15)
        self.column_menu.pack(side="right", expand=True, fill="x", padx=5)

        btns_row = tk.Frame(actions_frame, bg="#2e2e5c")
        btns_row.pack(pady=10, fill="x")

        self.run_btn = tk.Button(btns_row, text="2. Localizar", command=self.run_diagnosis, bg="#28a745", fg="white", font=btn_font, relief="flat", state="disabled")
        self.run_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.download_btn = tk.Button(btns_row, text="Descargar excel", command=self.download_excel, bg="#ff9800", fg="white", font=btn_font, relief="flat", state="disabled")
        self.download_btn.pack(side="right", fill="x", expand=True, padx=(5, 0))

        tk.Button(actions_frame, text="Ir a clasificador bivariado", command=self.open_bivariate_diagnosis, bg="#9C27B0", fg="white", font=btn_font, relief="flat", width=30).pack(pady=(15, 5))
        tk.Button(actions_frame, text="Ir a clasificador multivariado", command=self.open_multivariate_diagnosis, bg="#673AB7", fg="white", font=btn_font, relief="flat", width=30).pack(pady=5)
        tk.Button(actions_frame, text="Regresar al menú", command=self.go_to_menu, bg="#6c757d", fg="white", font=btn_font, relief="flat", width=30).pack(pady=(15, 0))

        # Resultados
        results_container = tk.Frame(main_container, bg="#1a1a2e")
        results_container.pack(fill="both", expand=True)

        left_result = tk.LabelFrame(results_container, text="Ubicación cartesiana (Valor -> Punto en curva)", bg="#1a1a2e", fg="white", font=("Helvetica", 12), padx=5, pady=5)
        left_result.pack(side="left", fill="both", expand=True, padx=(0, 10))

        cols_left = ("Indice", "Valor PC", "Coord X", "Coord Y (Densidad)")
        self.tree_left = create_styled_treeview(left_result, cols_left, [65, 110, 110, 140], stretch=True)

        right_result = tk.LabelFrame(results_container, text="Diagnóstico final", bg="#1a1a2e", fg="white", font=("Helvetica", 12), padx=5, pady=5)
        right_result.pack(side="right", fill="both", expand=True, padx=(10, 0))

        cols_right = ("Indice", "Valor PC", "Diagnóstico", "Clase")
        self.tree_right = create_styled_treeview(right_result, cols_right, [60, 110, 90, 140], stretch=True)


    def create_param_entries(self, parent, labels):
        entries = {}
        frame = tk.Frame(parent, bg="#2e2e5c")
        frame.pack(fill="x", padx=10, pady=5)
        for label in labels:
            lbl = tk.Label(frame, text=label, bg="#2e2e5c", fg="#d1c4e9", width=15, anchor="w")
            lbl.pack(side="left")
            entry = tk.Entry(frame, bg="#1a1a2e", fg="white", insertbackground="white", width=10, relief="flat")
            entry.pack(side="left", padx=(0, 15))
            entries[label] = entry
            if "Peso" in label: entry.insert(0, "0.5")
            elif "Desv" in label: entry.insert(0, "1.0")
            else: entry.insert(0, "0.0")
        return entries

    def go_to_menu(self):
        self.window.destroy()
        self.main_menu.deiconify()
    
    def open_bivariate_diagnosis(self):
        self.window.withdraw()
        BivariateDiagnosisWindow(self.root, self.window)

    def load_data(self):
        kwargs = {"filetypes": (("Excel/CSV", "*.xlsx *.csv"), ("All files", "*.*"))}
        if os.path.exists("ArchivosPC"):
            kwargs["initialdir"] = "ArchivosPC"

        filepath = filedialog.askopenfilename(**kwargs)
        if not filepath: return        
        try:
            filename_with_ext = os.path.basename(filepath)
            self.loaded_base_filename = os.path.splitext(filename_with_ext)[0]

            if filepath.endswith('.csv'): self.df = pd.read_csv(filepath)
            else: self.df = pd.read_excel(filepath)
            
            self.clear_classification_fields()

            menu = self.column_menu["menu"]
            menu.delete(0, "end")
            numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
            for col in numeric_cols:
                menu.add_command(label=col, command=lambda v=col: self.on_column_select(v))
            
            if numeric_cols: self.on_column_select(numeric_cols[0])
            else: messagebox.showerror("Error", "No hay columnas numéricas.")
        except Exception as e:
            messagebox.showerror("Error de Carga", f"{e}")

    def on_column_select(self, col_name):
        self.column_var.set(col_name)
        self.data = pd.to_numeric(self.df[col_name], errors='coerce').dropna().values
        self.run_btn.config(state="normal")
        self.download_btn.config(state="disabled")

    def run_diagnosis(self, silent=False):
        if self.data is None: return
        for item in self.tree_left.get_children(): self.tree_left.delete(item)
        for item in self.tree_right.get_children(): self.tree_right.delete(item)

        try:
            mu_b = float(self.benign_entries["Media (μ)"].get())
            sigma_b = float(self.benign_entries["Desv. Std (σ)"].get())
            pi_b = float(self.benign_entries["Peso (π)"].get())
            mu_m = float(self.malignant_entries["Media (μ)"].get())
            sigma_m = float(self.malignant_entries["Desv. Std (σ)"].get())
            pi_m = float(self.malignant_entries["Peso (π)"].get())
            umbral = self.threshold_var.get()

            for i, val in enumerate(self.data):
                dens_b = pi_b * stats.norm.pdf(val, mu_b, sigma_b)
                dens_m = pi_m * stats.norm.pdf(val, mu_m, sigma_m)
                max_y = max(dens_b, dens_m)
                
                total_dens = dens_b + dens_m
                prob_m = (dens_m / total_dens) if total_dens > 0 else 0.0
                
                if prob_m >= umbral:
                    diag_code, diag_class, tag = "M", "Maligno (Lila)", "malignant"
                else:
                    diag_code, diag_class, tag = "B", "Benigno (Cian)", "benign"

                self.tree_left.insert("", "end", values=(i+1, val, val, max_y))
                self.tree_right.insert("", "end", values=(i+1, val, diag_code, diag_class), tags=(tag,))

            self.tree_right.tag_configure("malignant", foreground="magenta")
            self.tree_right.tag_configure("benign", foreground="cyan")
            
            self.download_btn.config(state="normal")
            if not silent:
                messagebox.showinfo("Éxito", f"Diagnóstico completado (Umbral P(M) ≥ {umbral:.2f}).")

        except ValueError:
            messagebox.showerror("Error de Parámetros", "Asegúrese de que todos los parámetros sean números válidos.")


    def download_excel(self):
        if not self.tree_left.get_children():
            messagebox.showwarning("Sin Datos", "Ejecute el diagnóstico primero.")
            return

        try:
            data_left = [self.tree_left.item(item_id)['values'] for item_id in self.tree_left.get_children()]
            data_right = [self.tree_right.item(item_id)['values'] for item_id in self.tree_right.get_children()]

            df_diag = pd.DataFrame(data_right, columns=["Indice", "Valor PC", "Diagnóstico", "Clase"])
            df_cartesian = pd.DataFrame(data_left, columns=["Indice", "Valor PC", "Coord X", "Coord Y (Densidad)"])

            def clean_name(s): return "".join(c for c in s.replace(" ", "_") if c.isalnum() or c in ('_', '-'))
            
            os.makedirs(DIAG_UNI_DIR, exist_ok=True)
            iter_tag = f"_Iter{self.selected_iters}{self.selected_param_vars}" if self.selected_iters else ""
            umb_tag = f"_umb{self.threshold_var.get():.2f}"
            base_name = f"{clean_name(self.loaded_base_filename)}_{clean_name(self.column_var.get())}{iter_tag}{self.selected_init_method}{umb_tag}{self.selected_tol}"
            filename = f"{base_name}.xlsx"
            save_path = os.path.join(DIAG_UNI_DIR, filename)

            version = 1
            while os.path.exists(save_path):
                filename = f"{base_name}_V{version}.xlsx"
                save_path = os.path.join(DIAG_UNI_DIR, filename)
                version += 1

            with pd.ExcelWriter(save_path) as writer:
                df_diag.to_excel(writer, sheet_name="Diagnostico Final", index=False)
                df_cartesian.to_excel(writer, sheet_name="Ubicación Cartesiana", index=False)

            messagebox.showinfo("Descarga Exitosa", f"Archivo guardado en 'diagnostico/Univariados':\n{filename}")

        except Exception as e:
            messagebox.showerror("Error al Descargar", f"No se pudo guardar el archivo Excel.\nError: {e}")

    def clear_classification_fields(self):
        if hasattr(self, 'tree_left') and self.tree_left:
            for item in self.tree_left.get_children(): 
                self.tree_left.delete(item)
                
        if hasattr(self, 'tree_right') and self.tree_right:
            for item in self.tree_right.get_children(): 
                self.tree_right.delete(item)
            
        if hasattr(self, 'run_btn') and self.run_btn:
            self.run_btn.config(state="disabled")
        if hasattr(self, 'download_btn') and self.download_btn:
            self.download_btn.config(state="disabled")

        for entries in (getattr(self, 'benign_entries', {}), getattr(self, 'malignant_entries', {})):
            for label, entry in entries.items():
                entry.delete(0, tk.END)
                if "Peso" in label: entry.insert(0, "0.5")
                elif "Desv" in label: entry.insert(0, "1.0")
                else: entry.insert(0, "0.0")

    def apply_saved_preset(self, selected_name):
        for r in load_saved_records():
            if r["short_name"] == selected_name and r.get("type") == "uni":
                self.selected_iters = str(r["iterations"])

                raw_init = r.get("init_method", "")
                self.selected_init_method = f"_{raw_init.replace('/', '-').lower()}" if raw_init else ""
                
                raw_tol = r.get("tolerance", "")
                self.selected_tol = f"_tol{raw_tol}" if raw_tol else ""
                
                match_vars = re.search(r"(\d+)\s*Var(?:iables)?(_Fisher|_Var)?", r.get("source_file", ""), re.IGNORECASE)
                if match_vars:
                    crit_part = match_vars.group(2) if match_vars.group(2) else ""
                    self.selected_param_vars = f"({match_vars.group(1)}var{crit_part})"
                else:
                    self.selected_param_vars = ""
                
                for entry, val in [
                    (self.benign_entries["Media (μ)"], r["mu1"]),
                    (self.benign_entries["Desv. Std (σ)"], r["sigma1"]),
                    (self.benign_entries["Peso (π)"], r["pi1"]),
                    (self.malignant_entries["Media (μ)"], r["mu2"]),
                    (self.malignant_entries["Desv. Std (σ)"], r["sigma2"]),
                    (self.malignant_entries["Peso (π)"], r["pi2"]),
                ]:
                    entry.delete(0, tk.END)
                    entry.insert(0, f"{val:.8f}")
                break

    def open_multivariate_diagnosis(self):
        self.window.withdraw()
        MultivariateDiagnosisWindow(self.root, self.window)




# --- CLASE: Ventana de Comparador de Reportes ---
class ReportComparatorWindow:
    def __init__(self, root, parent_window):
        self.root = root
        self.parent_window = parent_window
        self.window = tk.Toplevel(root)
        self.window.title("Comparador de informes técnicos")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)

        self.REPORT_DIR = "Informe de exactitud de diagnosticos"
        self.selected_files = []
        self.row_to_file = {}

        self.filter_type_var = tk.StringVar(value="Todos")
        self.sort_by_var = tk.StringVar(value="N° Reporte")

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=20, pady=20)
        main_container.pack(fill="both", expand=True)

        header_frame = tk.Frame(main_container, bg="#1a1a2e")
        header_frame.pack(fill="x", pady=(0, 20))
        
        tk.Button(header_frame, text="Regresar a verificación", command=self.go_back, 
                  bg="#6c757d", fg="white", font=("Helvetica", 11, "bold"), relief="flat").pack(side="left")
        
        tk.Label(header_frame, text="Comparador de informes", font=("Helvetica", 20, "bold"), 
                 bg="#1a1a2e", fg="white").pack(side="left", padx=20)

        tk.Button(header_frame, text="Tabla comparativa", command=self.open_table_comparison,
                  bg="#00bcd4", fg="white", font=("Helvetica", 10, "bold"), relief="flat", padx=12, pady=5).pack(side="left", padx=10)
        
        controls_bar = tk.Frame(header_frame, bg="#2e2e5c", padx=12, pady=5)
        controls_bar.pack(side="right")

        tk.Label(controls_bar, text="Tipo:", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left", padx=(0, 5))
        type_menu = OptionMenu(controls_bar, self.filter_type_var, "Todos", "Bivariado", "Multivariado", "PC1", command=self.on_type_filter_change)
        type_menu.config(bg="#1a1a2e", fg="white", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=12)
        type_menu["menu"].config(bg="#1a1a2e", fg="white")
        type_menu.pack(side="left", padx=(0, 15))

        tk.Label(controls_bar, text="Ordenar por:", bg="#2e2e5c", fg="cyan", font=("Helvetica", 10, "bold")).pack(side="left", padx=(0, 5))
        sort_menu = OptionMenu(controls_bar, self.sort_by_var, "N° Reporte", "Mayor exactitud", "Mejor balance", command=lambda _: self.load_file_list())
        sort_menu.config(bg="#1a1a2e", fg="white", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=15)
        sort_menu["menu"].config(bg="#1a1a2e", fg="white")
        sort_menu.pack(side="left")

        body_frame = tk.Frame(main_container, bg="#1a1a2e")
        body_frame.pack(fill="both", expand=True)

        right_panel = tk.LabelFrame(body_frame, text="Archivos disponibles", bg="#2e2e5c", fg="cyan", font=("Helvetica", 8, "bold"), width=350, padx=5, pady=5)
        right_panel.pack(side="right", fill="y", padx=(20, 0))
        right_panel.pack_propagate(False) 

        tk.Button(
            right_panel, text="Deseleccionar todos", command=self.clear_selection,
            bg="#dc3545", fg="white", font=("Helvetica", 9, "bold"), relief="flat"
        ).pack(side="bottom", fill="x", pady=(5, 0))

        self.tree_files = create_styled_treeview(right_panel, ("Reporte",), [330], stretch=False)
        self.tree_files.column("Reporte", anchor="w")
        self.tree_files.heading("Reporte", text="  Seleccione hasta 2 informes", anchor="w")
        self.tree_files.tag_configure("checked", foreground="cyan")
        self.tree_files.tag_configure("unchecked", foreground="white")
        self.tree_files.bind("<ButtonRelease-1>", self.on_tree_click)

        self.display_frame = tk.Frame(body_frame, bg="#1a1a2e")
        self.display_frame.pack(side="left", fill="both", expand=True)
        
        self.display_frame.columnconfigure(0, weight=1)
        self.display_frame.columnconfigure(1, weight=1)
        self.display_frame.rowconfigure(0, weight=1)

        self.load_file_list()

    def go_back(self):
        self.window.destroy()
        self.parent_window.deiconify()

    def get_report_scores(self, filename):
        filepath = os.path.join(self.REPORT_DIR, filename)
        acc, sens, spec = -1.0, -1.0, -1.0
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
                for idx, line in enumerate(lines):
                    if "EXACTITUD:" in line:
                        acc = float(line.split(":")[-1].replace("%", "").strip(" ."))
                    elif "1. Sensibilidad" in line and idx + 1 < len(lines):
                        val = lines[idx + 1].replace(">>>", "").strip().split("%")[0]
                        sens = float(val)
                    elif "2. Especificidad" in line and idx + 1 < len(lines):
                        val = lines[idx + 1].replace(">>>", "").strip().split("%")[0]
                        spec = float(val)
        except Exception:
            pass

        if sens > 0 and spec > 0:
            armonica = (2 * sens * spec) / (sens + spec)
            score_clinico = 0.5 * acc + 0.5 * armonica
        else:
            score_clinico = acc

        return {"acc": acc, "sens": sens, "balance": score_clinico}

    def on_type_filter_change(self, _=None):
        self.clear_selection()
        self.load_file_list()

    def clear_selection(self):
        self.selected_files.clear()
        for item_id in self.tree_files.get_children():
            current_txt = str(self.tree_files.item(item_id, "values")[0])
            if "☑" in current_txt:
                self.tree_files.item(item_id, values=(current_txt.replace("☑", "☐", 1),), tags=("unchecked",))
        self.tree_files.selection_remove(self.tree_files.selection())
        self.update_grid_display()

    def load_file_list(self):
        for item in self.tree_files.get_children():
            self.tree_files.delete(item)
        self.row_to_file.clear()

        try:
            if not os.path.exists(self.REPORT_DIR):
                self.tree_files.insert("", "end", values=("  No existe carpeta de reportes.",))
                return

            all_files = [f for f in os.listdir(self.REPORT_DIR) if f.endswith(".txt")]

            filtro = self.filter_type_var.get()
            if filtro == "Bivariado":
                files = [f for f in all_files if re.search(r"_(Biv|Bivariado)", f, re.IGNORECASE)]
            elif filtro == "Multivariado":
                files = [f for f in all_files if re.search(r"_Multi\d*D?", f, re.IGNORECASE)]
            elif filtro == "PC1":
                files = [f for f in all_files if "pc1" in f.lower()]
            else:
                files = all_files

            def get_report_number(filename):
                match = re.search(r"reporte_No(\d+)", filename, re.IGNORECASE)
                return int(match.group(1)) if match else 0

            sort_mode = self.sort_by_var.get()
            if sort_mode == "Mayor exactitud":
                files = sorted(
                    files,
                    key=lambda f: (self.get_report_scores(f)["acc"], self.get_report_scores(f)["sens"], get_report_number(f)),
                    reverse=True
                )
            elif sort_mode == "Mejor balance":
                files = sorted(
                    files,
                    key=lambda f: (self.get_report_scores(f)["balance"], self.get_report_scores(f)["sens"], get_report_number(f)),
                    reverse=True
                )
            else:
                files = sorted(files, key=get_report_number, reverse=True)

            if not files:
                self.tree_files.insert("", "end", values=(f"  No hay reportes para '{filtro}'.",))
                return

            tree_font = font.Font(family="TkDefaultFont", size=10)
            max_w = 330

            for f in files:
                display_name = f

                match_num = re.search(r"reporte_(No\d+)", f)
                report_num = match_num.group(1) if match_num else ""

                match_vars = re.search(r"(\d+)Variables", f, re.IGNORECASE)
                vars_text = f"{match_vars.group(1)}Var" if match_vars else ""

                match_tipo = re.search(r"_(Multi(\d*D?)|Biv(?:ariado)?|PC1)", f, re.IGNORECASE)
                raw_tipo = match_tipo.group(1) if match_tipo else ""
                if raw_tipo.lower().startswith("biv"):
                    tipo_text = "Biv"
                elif raw_tipo.lower().startswith("mult"):
                    dims = match_tipo.group(2).upper() if match_tipo.group(2) else ""
                    tipo_text = f"Mult{dims}"
                else:
                    tipo_text = raw_tipo

                match_iter = re.search(r"(?:Iter(\d+(?:\(\d+var\))?)|(\d+)iter)", f, re.IGNORECASE)
                if match_iter:
                    raw_iter = match_iter.group(1) or match_iter.group(2)
                    iter_text = f"It{raw_iter}"
                else:
                    iter_text = ""

                match_init = re.search(r"_(50-50|63-37|k-means)", f, re.IGNORECASE)
                init_text = match_init.group(1) if match_init else ""

                match_cov = re.search(r"_(diag|comp)(?![a-zA-Z])", f, re.IGNORECASE)
                cov_text = match_cov.group(1).lower() if match_cov else ""

                match_umb = re.search(r"_(umb\d+(?:\.\d+)?)", f, re.IGNORECASE)
                umb_text = match_umb.group(1) if match_umb else ""

                match_ver = re.search(r"_(V\d+)\.txt$", f, re.IGNORECASE)
                ver_text = match_ver.group(1) if match_ver else ""   

                if report_num and vars_text:
                    display_name = f"{report_num} - {vars_text}"
                    if tipo_text:
                        display_name += f" - {tipo_text}"
                    if iter_text:
                        display_name += f" - {iter_text}"
                    if init_text:
                        display_name += f" - {init_text}"
                    if cov_text:
                        display_name += f" - {cov_text}"
                    if umb_text:
                        display_name += f" - {umb_text}"
                    if ver_text:
                        display_name += f" - {ver_text}"
                elif len(f) > 30:
                    display_name = f[:25] + "..."

                is_checked = f in self.selected_files
                box_char = "☑" if is_checked else "☐"
                row_text = f" {box_char}  {display_name}"
                tag = "checked" if is_checked else "unchecked"

                item_id = self.tree_files.insert("", "end", values=(row_text,), tags=(tag,))
                self.row_to_file[item_id] = f
                max_w = max(max_w, tree_font.measure(row_text) + 35)

            self.tree_files.column("Reporte", width=max_w, minwidth=max_w)

        except Exception as e:
            messagebox.showerror("Error", f"Error leyendo carpeta: {e}")

    def on_tree_click(self, event):
        region = self.tree_files.identify("region", event.x, event.y)
        if region != "cell":
            return
        item_id = self.tree_files.identify_row(event.y)
        if not item_id or item_id not in self.row_to_file:
            return

        filename = self.row_to_file[item_id]
        current_txt = str(self.tree_files.item(item_id, "values")[0])

        if filename in self.selected_files:
            self.selected_files.remove(filename)
            self.tree_files.item(item_id, values=(current_txt.replace("☑", "☐", 1),), tags=("unchecked",))
        else:
            if len(self.selected_files) >= 2:
                messagebox.showwarning("Límite alcanzado", "Solo puedes comparar hasta 2 reportes a la vez.")
                return
            self.selected_files.append(filename)
            self.tree_files.item(item_id, values=(current_txt.replace("☐", "☑", 1),), tags=("checked",))

        self.tree_files.selection_remove(item_id)
        self.update_grid_display()

    def parse_report(self, filepath):
        data = {"Exactitud": "N/A", "Sensibilidad": "N/A", "Especificidad": "N/A", "Total": "N/A"}
        full_content = ""
        buscando_sensibilidad = False
        buscando_especificidad = False

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
                full_content = "".join(lines)
                
                for line in lines:
                    line = line.strip()
                    if "EXACTITUD:" in line:
                        parts = line.split(":")
                        if len(parts) > 1: data["Exactitud"] = parts[-1].strip(" .")
                    if "TOTAL REGISTROS" in line:
                        parts = line.split(":")
                        if len(parts) > 1: data["Total"] = parts[-1].strip(" .")
                    if "Sensibilidad" in line and "correctos" in line:
                        buscando_sensibilidad = True
                        continue
                    if "Especificidad" in line and "correctos" in line:
                        buscando_especificidad = True
                        continue
                    if buscando_sensibilidad and line.startswith(">>>"):
                        parts = line.replace(">>>", "").strip().split("%")
                        if len(parts) > 0: data["Sensibilidad"] = parts[0].strip() + "%"
                        buscando_sensibilidad = False
                    if buscando_especificidad and line.startswith(">>>"):
                        parts = line.replace(">>>", "").strip().split("%")
                        if len(parts) > 0: data["Especificidad"] = parts[0].strip() + "%"
                        buscando_especificidad = False
        except Exception:
            pass
        return data, full_content

    def update_grid_display(self):
        for widget in self.display_frame.winfo_children():
            widget.destroy()

        positions = [(0, 0), (0, 1)]

        for i, filename in enumerate(self.selected_files):
            if i >= len(positions): break
            r, c = positions[i]
            
            card = tk.Frame(self.display_frame, bg="#2e2e5c", bd=2, relief="groove")
            card.grid(row=r, column=c, padx=10, pady=10, sticky="nsew")
            
            filepath = os.path.join(self.REPORT_DIR, filename)
            info, raw_text = self.parse_report(filepath)

            titulo_limpio = filename.replace(".txt", "")
            tk.Label(card, text=titulo_limpio, font=("Helvetica", 8, "bold"), bg="#4b4b8f", fg="white", wraplength=400).pack(fill="x", pady=(0, 10))

            metrics_frame = tk.Frame(card, bg="#2e2e5c")
            metrics_frame.pack(fill="x", padx=10)

            def add_metric(label, value, color):
                row = tk.Frame(metrics_frame, bg="#2e2e5c")
                row.pack(fill="x", pady=4)
                tk.Label(row, text=label, font=("Helvetica", 12), bg="#2e2e5c", fg="#d1c4e9").pack(side="left")
                tk.Label(row, text=value, font=("Helvetica", 14, "bold"), bg="#2e2e5c", fg=color).pack(side="right")

            add_metric("Registros:", info["Total"], "white")
            add_metric("Exactitud:", info["Exactitud"], "#00ff00")
            tk.Frame(metrics_frame, height=2, bg="grey").pack(fill="x", pady=10)
            add_metric("Sensibilidad:", info["Sensibilidad"], "cyan")
            add_metric("Especificidad:", info["Especificidad"], "magenta")
            
            recipe_box = tk.LabelFrame(card, text="Construcción del modelo", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 9, "bold"), padx=8, pady=6)
            recipe_box.pack(fill="x", padx=10, pady=(10, 4))
            recipe_box.grid_rowconfigure(0, weight=1)
            recipe_box.grid_columnconfigure(0, weight=1)

            txt_recipe = tk.Text(
                recipe_box, height=3, bg="#2e2e5c", fg="cyan", font=("Consolas", 8),
                relief="flat", wrap=tk.NONE, highlightthickness=0, bd=0
            )
            hsb_rec = ttk.Scrollbar(recipe_box, orient="horizontal", command=txt_recipe.xview, style="Custom.Horizontal.TScrollbar")

            def auto_x_recipe(first, last, bar=hsb_rec):
                if float(first) <= 0.0 and float(last) >= 1.0:
                    bar.grid_remove()
                else:
                    bar.grid(row=1, column=0, sticky="ew", pady=(3, 0))
                bar.set(first, last)

            txt_recipe.configure(xscrollcommand=auto_x_recipe)
            txt_recipe.grid(row=0, column=0, sticky="nsew")
            txt_recipe.insert("1.0", self.parse_recipe(filename))
            txt_recipe.config(state="disabled")
            
            tk.Label(card, text="Detalle completo:", font=("Helvetica", 10), bg="#2e2e5c", fg="grey").pack(anchor="w", padx=10, pady=(10, 0))
            txt_detail = create_styled_text(card, bg_color="#1a1a2e", fg_color="#d1c4e9", font_spec=("Consolas", 9))
            txt_detail.insert("1.0", raw_text)
            txt_detail.config(state="disabled")

    def parse_recipe(self, filename):
        parts = re.findall(r"\(([^()]+(?:\([^()]*\)[^()]*)*)\)", filename)
        root_name = parts.pop(0) if parts else "Desconocido"
        ver_name = parts.pop(0) if parts else filename

        # 1. Datos evaluados (PCA)
        m_eval_vars = re.search(r"_ACP_(\d+)Variables(_Fisher|_Var)?", ver_name, re.IGNORECASE)
        if m_eval_vars:
            crit_eval = m_eval_vars.group(2).replace("_", "") if m_eval_vars.group(2) else "Estándar"
            pca_eval_txt = f"{m_eval_vars.group(1)} Variables ({crit_eval})"
        else:
            pca_eval_txt = "Archivo directo"

        # 2. Entrenamiento EM (Tipo, Archivo entrenado, Iteraciones, Inicio, Tolerancia)
        if re.search(r"_(Biv|Bivariado)", ver_name, re.IGNORECASE):
            tipo_em = "Bivariado (2D)"
            col_tag = "PC1_PC2"
            rec_suffix = "biv"
        elif re.search(r"_Multi(\d+)D", ver_name, re.IGNORECASE):
            dims = re.search(r"_Multi(\d+)D", ver_name, re.IGNORECASE).group(1)
            cov_m = "Diagonal" if "_diag" in ver_name.lower() else ("Completa" if "_comp" in ver_name.lower() else "Estándar")
            tipo_em = f"Multivariado ({dims}D - {cov_m})"
            col_tag = f"{dims}D"
            rec_suffix = "multi"
        else:
            m_col = re.search(r"_(PC\d+|COMPONENTE_SUMA)", ver_name, re.IGNORECASE)
            col_tag = m_col.group(1) if m_col else "PC1"
            tipo_em = f"Univariado ({col_tag})"
            rec_suffix = "uni"

        m_iter = re.search(r"Iter(\d+)(?:\((\d+)var(_Fisher|_Var)?\))?", ver_name, re.IGNORECASE)
        if m_iter:
            iters_n = m_iter.group(1)
            if m_iter.group(2):
                crit_tr = m_iter.group(3).replace("_", "") if m_iter.group(3) else "Estándar"
                train_src = f"{m_iter.group(2)} Variables ({crit_tr})"
                var_short = f"_{m_iter.group(2)}var{m_iter.group(3) or ''}"
            else:
                train_src = "Mismo archivo"
                var_short = ""
        else:
            iters_n, train_src, var_short = "?", "Manual", ""

        m_init = re.search(r"_(50-50|63-37|k-means)", ver_name, re.IGNORECASE)
        init_raw = m_init.group(1).lower() if m_init else "50-50"

        m_tol = re.search(r"_tol(1e-\d+)", ver_name, re.IGNORECASE)
        tol_raw = m_tol.group(1) if m_tol else "No registrada"
        tol_short = f"_{tol_raw}" if m_tol else ""

        # 3. Clasificación (Registro cargado y Umbral)
        m_umb = re.search(r"_umb(\d+(?:\.\d+)?)", ver_name, re.IGNORECASE)
        umb_txt = f"P(M) ≥ {m_umb.group(1)}" if m_umb else "P(M) ≥ 0.50"

        registro_estimado = f"{col_tag}{var_short}_{iters_n}iter{tol_short}_{init_raw}_{rec_suffix}"

        return (
            f"1. Origen / PCA:   {root_name}  -->  {pca_eval_txt}\n"
            f"2. Entrenamiento:  {tipo_em} | Base: {train_src} | {iters_n} iters | {init_raw} | Tol: {tol_raw}\n"
            f"3. Clasificación:  Registro [{registro_estimado}]  |  Umbral: {umb_txt}"
        )

    def open_table_comparison(self):
        self.window.withdraw()
        ReportTableComparisonWindow(self.root, self.window, list(self.selected_files))

class ReportTableComparisonWindow:
    def __init__(self, root, parent_window, initial_selected=None):
        self.root = root
        self.parent_window = parent_window
        self.window = tk.Toplevel(root)
        self.window.title("Tabla comparativa directa de reportes")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)

        self.REPORT_DIR = "Informe de exactitud de diagnosticos"
        self.selected_files = list(initial_selected) if initial_selected else []
        self.row_to_file = {}

        self.filter_type_var = tk.StringVar(value="Todos")
        self.sort_by_var = tk.StringVar(value="Mayor exactitud")

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=20, pady=20)
        main_container.pack(fill="both", expand=True)

        # Barra superior
        header_frame = tk.Frame(main_container, bg="#1a1a2e")
        header_frame.pack(fill="x", pady=(0, 15))

        tk.Button(header_frame, text="Regresar al comparador", command=self.go_back,
                  bg="#6c757d", fg="white", font=("Helvetica", 11, "bold"), relief="flat").pack(side="left")

        tk.Label(header_frame, text="Tabla comparativa directa (Máx. 2)", font=("Helvetica", 18, "bold"),
                 bg="#1a1a2e", fg="white").pack(side="left", padx=20)

        controls_bar = tk.Frame(header_frame, bg="#2e2e5c", padx=12, pady=5)
        controls_bar.pack(side="right")

        tk.Label(controls_bar, text="Tipo:", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left", padx=(0, 5))
        type_menu = OptionMenu(controls_bar, self.filter_type_var, "Todos", "Bivariado", "Multivariado", "PC1", command=lambda _: self.load_file_list())
        type_menu.config(bg="#1a1a2e", fg="white", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=12)
        type_menu["menu"].config(bg="#1a1a2e", fg="white")
        type_menu.pack(side="left", padx=(0, 15))

        tk.Label(controls_bar, text="Ordenar por:", bg="#2e2e5c", fg="cyan", font=("Helvetica", 10, "bold")).pack(side="left", padx=(0, 5))
        sort_menu = OptionMenu(controls_bar, self.sort_by_var, "N° Reporte", "Mayor exactitud", "Mejor balance", command=lambda _: self.load_file_list())
        sort_menu.config(bg="#1a1a2e", fg="white", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=15)
        sort_menu["menu"].config(bg="#1a1a2e", fg="white")
        sort_menu.pack(side="left")

        body_frame = tk.Frame(main_container, bg="#1a1a2e")
        body_frame.pack(fill="both", expand=True)

        right_panel = tk.LabelFrame(body_frame, text="Seleccionar reportes a comparar", bg="#2e2e5c", fg="cyan", font=("Helvetica", 9, "bold"), width=350, padx=5, pady=5)
        right_panel.pack(side="right", fill="y", padx=(15, 0))
        right_panel.pack_propagate(False)

        tk.Button(
            right_panel, text="Limpiar selección", command=self.clear_selection,
            bg="#dc3545", fg="white", font=("Helvetica", 9, "bold"), relief="flat"
        ).pack(side="bottom", fill="x", pady=(5, 0))

        self.tree_files = create_styled_treeview(right_panel, ("Reporte",), [330], stretch=False)
        self.tree_files.column("Reporte", anchor="w")
        self.tree_files.heading("Reporte", text="  Marque los reportes (máx. 2)", anchor="w")
        self.tree_files.tag_configure("checked", foreground="cyan")
        self.tree_files.tag_configure("unchecked", foreground="white")
        self.tree_files.bind("<ButtonRelease-1>", self.on_tree_click)

        self.table_container = tk.LabelFrame(body_frame, text="Comparación entre reportes", bg="#1a1a2e", fg="#FFD700", font=("Helvetica", 12, "bold"), padx=10, pady=10)
        self.table_container.pack(side="left", fill="both", expand=True)

        self.load_file_list()
        self.render_comparison_table()

    def go_back(self):
        self.window.destroy()
        self.parent_window.deiconify()

    def clear_selection(self):
        self.selected_files.clear()
        for item_id in self.tree_files.get_children():
            current_txt = str(self.tree_files.item(item_id, "values")[0])
            if "☑" in current_txt:
                self.tree_files.item(item_id, values=(current_txt.replace("☑", "☐", 1),), tags=("unchecked",))
        self.render_comparison_table()

    def get_report_scores(self, filename):
        filepath = os.path.join(self.REPORT_DIR, filename)
        acc, sens, spec = -1.0, -1.0, -1.0
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
                for idx, line in enumerate(lines):
                    if "EXACTITUD:" in line:
                        acc = float(line.split(":")[-1].replace("%", "").strip(" ."))
                    elif "1. Sensibilidad" in line and idx + 1 < len(lines):
                        sens = float(lines[idx + 1].replace(">>>", "").strip().split("%")[0])
                    elif "2. Especificidad" in line and idx + 1 < len(lines):
                        spec = float(lines[idx + 1].replace(">>>", "").strip().split("%")[0])
        except Exception:
            pass
        score_clinico = (0.5 * acc + 0.5 * ((2 * sens * spec) / (sens + spec))) if (sens > 0 and spec > 0) else acc
        return {"acc": acc, "sens": sens, "balance": score_clinico}

    def load_file_list(self):
        for item in self.tree_files.get_children():
            self.tree_files.delete(item)
        self.row_to_file.clear()

        if not os.path.exists(self.REPORT_DIR):
            return
        all_files = [f for f in os.listdir(self.REPORT_DIR) if f.endswith(".txt")]

        filtro = self.filter_type_var.get()
        if filtro == "Bivariado":
            files = [f for f in all_files if re.search(r"_(Biv|Bivariado)", f, re.IGNORECASE)]
        elif filtro == "Multivariado":
            files = [f for f in all_files if re.search(r"_Multi\d*D?", f, re.IGNORECASE)]
        elif filtro == "PC1":
            files = [f for f in all_files if "pc1" in f.lower()]
        else:
            files = all_files

        def get_num(fn):
            m = re.search(r"reporte_No(\d+)", fn, re.IGNORECASE)
            return int(m.group(1)) if m else 0

        sort_mode = self.sort_by_var.get()
        if sort_mode == "Mayor exactitud":
            files = sorted(files, key=lambda f: (self.get_report_scores(f)["acc"], self.get_report_scores(f)["sens"], get_num(f)), reverse=True)
        elif sort_mode == "Mejor balance":
            files = sorted(files, key=lambda f: (self.get_report_scores(f)["balance"], self.get_report_scores(f)["sens"], get_num(f)), reverse=True)
        else:
            files = sorted(files, key=get_num, reverse=True)

        tree_font = font.Font(family="TkDefaultFont", size=10)
        max_w = 330

        for f in files:
            m_num = re.search(r"reporte_(No\d+)", f)
            m_vars = re.search(r"(\d+)Variables", f, re.IGNORECASE)
            m_tipo = re.search(r"_(Multi(\d*D?)|Biv(?:ariado)?|PC1)", f, re.IGNORECASE)
            m_iter = re.search(r"(?:Iter(\d+(?:\(\d+var(?:_Fisher|_Var)?\))?)|(\d+)iter)", f, re.IGNORECASE)
            m_umb = re.search(r"_(umb\d+(?:\.\d+)?)", f, re.IGNORECASE)

            num_s = m_num.group(1) if m_num else ""
            var_s = f"{m_vars.group(1)}Var" if m_vars else ""
            raw_t = m_tipo.group(1) if m_tipo else ""
            tipo_s = "Biv" if raw_t.lower().startswith("biv") else (f"Mult{m_tipo.group(2).upper()}" if raw_t.lower().startswith("mult") else raw_t)
            it_s = f"It{m_iter.group(1) or m_iter.group(2)}" if m_iter else ""
            umb_s = m_umb.group(1) if m_umb else ""

            label_parts = [p for p in (num_s, var_s, tipo_s, it_s, umb_s) if p]
            short_lbl = " - ".join(label_parts) if label_parts else f[:30]

            is_chk = f in self.selected_files
            row_txt = f" {'☑' if is_chk else '☐'}  {short_lbl}"
            item_id = self.tree_files.insert("", "end", values=(row_txt,), tags=("checked" if is_chk else "unchecked",))
            self.row_to_file[item_id] = f
            max_w = max(max_w, tree_font.measure(row_txt) + 35)

        self.tree_files.column("Reporte", width=max_w, minwidth=max_w)

    def on_tree_click(self, event):
        if self.tree_files.identify("region", event.x, event.y) != "cell":
            return
        item_id = self.tree_files.identify_row(event.y)
        if not item_id or item_id not in self.row_to_file:
            return

        fn = self.row_to_file[item_id]
        cur_txt = str(self.tree_files.item(item_id, "values")[0])
        if fn in self.selected_files:
            self.selected_files.remove(fn)
            self.tree_files.item(item_id, values=(cur_txt.replace("☑", "☐", 1),), tags=("unchecked",))
        else:
            if len(self.selected_files) >= 2:
                messagebox.showwarning("Límite alcanzado", "Solo puedes comparar hasta 2 reportes a la vez.")
                return
            self.selected_files.append(fn)

        self.tree_files.selection_remove(item_id)
        self.render_comparison_table()

    def extract_full_metrics(self, filename):
        filepath = os.path.join(self.REPORT_DIR, filename)
        res = {
            "report_id": filename, "pca": "Directo", "em": "Manual", "umbral": "0.50",
            "acc": 0.0, "acc_str": "N/A", "err": "N/A", "sens": 0.0, "sens_str": "N/A",
            "spec": 0.0, "spec_str": "N/A", "fp": "N/A", "fn": "N/A"
        }
        m_no = re.search(r"reporte_(No\d+)", filename)
        if m_no:
            res["report_id"] = m_no.group(1)

        parts = re.findall(r"\(([^()]+(?:\([^()]*\)[^()]*)*)\)", filename)
        ver = parts[1] if len(parts) >= 2 else filename

        m_pca = re.search(r"_ACP_(\d+)Variables(_Fisher|_Var)?", ver, re.IGNORECASE)
        if m_pca:
            crit = f" ({m_pca.group(2).replace('_', '')})" if m_pca.group(2) else ""
            res["pca"] = f"{m_pca.group(1)} Variables{crit}"

        m_it = re.search(r"Iter(\d+)(?:\((\d+)var(_Fisher|_Var)?\))?", ver, re.IGNORECASE)
        m_init = re.search(r"_(50-50|63-37|k-means)", ver, re.IGNORECASE)
        m_tol = re.search(r"_tol(1e-\d+)", ver, re.IGNORECASE)
        col_m = "Biv (2D)" if "_biv" in ver.lower() else ("Multi" if "_multi" in ver.lower() else "PC1 (1D)")
        base_tr = f"{m_it.group(2)}Var{m_it.group(3) or ''}" if (m_it and m_it.group(2)) else "Mismo"
        iters_s = f"{m_it.group(1)}it" if m_it else "?"
        init_s = m_init.group(1) if m_init else "50-50"
        tol_s = f" | {m_tol.group(1)}" if m_tol else ""
        res["em"] = f"{col_m} | Base:{base_tr} | {iters_s} | {init_s}{tol_s}"

        m_umb = re.search(r"_umb(\d+(?:\.\d+)?)", ver, re.IGNORECASE)
        if m_umb:
            res["umbral"] = f"P(M) ≥ {m_umb.group(1)}"

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for idx, l in enumerate(lines):
                s = l.strip()
                if "EXACTITUD:" in s:
                    val = float(s.split(":")[-1].replace("%", "").strip(" ."))
                    res["acc"] = val
                    res["acc_str"] = f"{val:.4f}%"
                elif "DISCREPANCIAS" in s:
                    res["err"] = f"{s.split(':')[-1].strip(' .')} errores"
                elif "1. Sensibilidad" in s and idx + 1 < len(lines):
                    raw_s = lines[idx + 1].replace(">>>", "").strip()
                    res["sens"] = float(raw_s.split("%")[0])
                    res["sens_str"] = raw_s
                elif "2. Especificidad" in s and idx + 1 < len(lines):
                    raw_sp = lines[idx + 1].replace(">>>", "").strip()
                    res["spec"] = float(raw_sp.split("%")[0])
                    res["spec_str"] = raw_sp
                elif "Falso positivo" in s:
                    res["fp"] = s.split(":")[-1].strip()
                elif "Falso negativo" in s:
                    res["fn"] = s.split(":")[-1].strip()
        except Exception:
            pass
        return res

    def render_comparison_table(self):
        for w in self.table_container.winfo_children():
            w.destroy()

        if not self.selected_files:
            tk.Label(self.table_container, text="Marque 2 reportes en la lista derecha para ver la tabla comparativa.",
                     bg="#1a1a2e", fg="#d1c4e9", font=("Helvetica", 13)).pack(expand=True)
            return

        parsed_list = [self.extract_full_metrics(fn) for fn in self.selected_files]
        has_diff = (len(parsed_list) >= 2)

        cols = ["Característica"] + [f"{i+1}° ({p['report_id']})" for i, p in enumerate(parsed_list)]
        if has_diff:
            cols.append("Diferencia (1° vs 2°)")

        d_acc = f"{parsed_list[0]['acc'] - parsed_list[1]['acc']:+.4f}%" if has_diff else ""
        d_sens = f"{parsed_list[0]['sens'] - parsed_list[1]['sens']:+.2f}%" if has_diff else ""
        d_spec = f"{parsed_list[0]['spec'] - parsed_list[1]['spec']:+.2f}%" if has_diff else ""

        rows_spec = [
            ("  PCA Evaluado", [p["pca"] for p in parsed_list], "—", "normal"),
            ("  Entrenamiento EM", [p["em"] for p in parsed_list], "—", "normal"),
            ("  Umbral de Decisión", [p["umbral"] for p in parsed_list], "—", "normal"),
            ("  Exactitud Global", [p["acc_str"] for p in parsed_list], d_acc, "highlight"),
            ("  Discrepancias", [p["err"] for p in parsed_list], "—", "normal"),
            ("  Sensibilidad (Malignos)", [p["sens_str"] for p in parsed_list], d_sens, "highlight"),
            ("  Especificidad (Benignos)", [p["spec_str"] for p in parsed_list], d_spec, "highlight"),
            ("  Falsos Positivos (Falsa alarma)", [p["fp"] for p in parsed_list], "—", "normal"),
            ("  Falsos Negativos (Cáncer perdido)", [p["fn"] for p in parsed_list], "—", "normal"),
        ]

        # Calcular ancho dinámico exacto por columna según el texto más largo
        comp_font = font.Font(family="Consolas", size=10)
        all_rows = [[m] + v + ([d] if has_diff else []) for m, v, d, _ in rows_spec]
        widths = [
            max([comp_font.measure(str(c)) for c in [cols[idx]] + [r[idx] for r in all_rows]]) + 30
            for idx in range(len(cols))
        ]

        style = ttk.Style()
        style.configure("Comp.Treeview", background="#2e2e5c", foreground="white", fieldbackground="#2e2e5c", rowheight=34, font=("Consolas", 10))
        style.configure("Comp.Treeview.Heading", background="#4b4b8f", foreground="#FFD700", font=("Helvetica", 10, "bold"))

        tree = create_styled_treeview(self.table_container, cols, widths, stretch=False)
        tree.configure(style="Comp.Treeview")
        tree.column("Característica", anchor="w")
        tree.heading("Característica", anchor="w")

        tree.tag_configure("highlight", background="#36366e", foreground="cyan")
        tree.tag_configure("normal", background="#2e2e5c", foreground="white")

        for metric_name, vals, diff_val, tag in rows_spec:
            row_values = [metric_name] + vals + ([diff_val] if has_diff else [])
            tree.insert("", "end", values=row_values, tags=(tag,))

    

# --- CLASE: Ventana de Comparador de Gráficas ---
class ComparatorWindow:
    def __init__(self, root, main_menu):
        self.root = root
        self.main_menu = main_menu
        self.window = tk.Toplevel(root)
        self.window.title("Comparador de gráficas EM")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_to_menu)

        self.image_files = []  # Guarda rutas relativas reales (ej. "Univariadas/foto.png")
        self.img_ref_left = None
        self.img_ref_right = None
        self.filter_var = tk.StringVar(value="Todas")

        self.title_font = font.Font(family="Helvetica", size=18, weight="bold")
        self.list_font = font.Font(family="Consolas", size=10)

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=10, pady=10)
        main_container.pack(fill="both", expand=True)

        top_frame = tk.Frame(main_container, bg="#1a1a2e")
        top_frame.pack(side="top", fill="x", pady=10)

        tk.Label(top_frame, text="Comparador de gráficas guardadas", font=self.title_font, bg="#1a1a2e", fg="white").pack(side="left", padx=20)

        filter_frame = tk.Frame(top_frame, bg="#2e2e5c", padx=10, pady=4)
        filter_frame.pack(side="left", padx=20)
        tk.Label(filter_frame, text="Mostrar:", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left", padx=(0, 5))
        filter_menu = OptionMenu(filter_frame, self.filter_var, "Todas", "Univariadas", "Bivariadas", command=self.on_filter_change)
        filter_menu.config(bg="#1a1a2e", fg="white", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=12)
        filter_menu["menu"].config(bg="#1a1a2e", fg="white")
        filter_menu.pack(side="left")

        tk.Button(top_frame, text="Regresar al menú", command=self.go_to_menu, bg="#6c757d", fg="white", relief="flat", font=("Helvetica", 10, "bold"), padx=10, pady=5).pack(side="right", padx=20)
        tk.Button(top_frame, text="Actualizar lista", command=self.populate_lists, bg="#007bff", fg="white", relief="flat", font=("Helvetica", 10, "bold"), padx=10, pady=5).pack(side="right")

        content_frame = tk.Frame(main_container, bg="#1a1a2e")
        content_frame.pack(fill="both", expand=True, pady=10)

        # Panel Izquierdo
        left_panel = tk.Frame(content_frame, bg="#2e2e5c", padx=10, pady=10)
        left_panel.pack(side="left", fill="both", expand=True, padx=10)

        tk.Label(left_panel, text="Seleccionar gráfica izquierda:", font=self.title_font, bg="#2e2e5c", fg="white").pack(pady=5)

        list_frame_left = tk.Frame(left_panel, bg="#2e2e5c")
        list_frame_left.pack(fill="x", pady=5)

        scrollbar_left = ttk.Scrollbar(list_frame_left, orient="vertical", style="Custom.Vertical.TScrollbar")
        self.listbox_left = tk.Listbox(
            list_frame_left, yscrollcommand=scrollbar_left.set,
            bg="#1a1a2e", fg="white", selectbackground="#9a7fdd", selectforeground="white",
            height=5, font=self.list_font, relief="flat", highlightthickness=0, exportselection=False
        )
        scrollbar_left.config(command=self.listbox_left.yview)
        scrollbar_left.pack(side="right", fill="y")
        self.listbox_left.pack(side="left", fill="x", expand=True)
        self.listbox_left.bind("<<ListboxSelect>>", self.on_select_left)

        self.label_left = tk.Label(left_panel, text="Imagen izquierda", bg="#1a1a2e", fg="grey", font=self.title_font, height=20)
        self.label_left.pack(fill="both", expand=True, pady=10)

        # Panel Derecho
        right_panel = tk.Frame(content_frame, bg="#2e2e5c", padx=10, pady=10)
        right_panel.pack(side="right", fill="both", expand=True, padx=10)

        tk.Label(right_panel, text="Seleccionar gráfica derecha:", font=self.title_font, bg="#2e2e5c", fg="white").pack(pady=5)

        list_frame_right = tk.Frame(right_panel, bg="#2e2e5c")
        list_frame_right.pack(fill="x", pady=5)

        scrollbar_right = ttk.Scrollbar(list_frame_right, orient="vertical", style="Custom.Vertical.TScrollbar")
        self.listbox_right = tk.Listbox(
            list_frame_right, yscrollcommand=scrollbar_right.set,
            bg="#1a1a2e", fg="white", selectbackground="#9a7fdd", selectforeground="white",
            height=5, font=self.list_font, relief="flat", highlightthickness=0, exportselection=False
        )
        scrollbar_right.config(command=self.listbox_right.yview)
        scrollbar_right.pack(side="right", fill="y")
        self.listbox_right.pack(side="left", fill="x", expand=True)
        self.listbox_right.bind("<<ListboxSelect>>", self.on_select_right)

        self.label_right = tk.Label(right_panel, text="Imagen derecha", bg="#1a1a2e", fg="grey", font=self.title_font, height=20)
        self.label_right.pack(fill="both", expand=True, pady=10)

        self.populate_lists()
        self.label_left.bind("<Configure>", lambda e: self.on_select_left(None))
        self.label_right.bind("<Configure>", lambda e: self.on_select_right(None))

    def go_to_menu(self):
        self.window.destroy()
        self.main_menu.deiconify()

    def on_filter_change(self, _=None):
        # Limpiar selección de las listas
        self.listbox_left.selection_clear(0, tk.END)
        self.listbox_right.selection_clear(0, tk.END)
        
        # Limpiar referencias y restaurar vista inicial
        self.img_ref_left = None
        self.img_ref_right = None
        self.label_left.config(image='', text="Imagen izquierda")
        self.label_right.config(image='', text="Imagen derecha")
        
        # Recargar la lista con la nueva carpeta seleccionada
        self.populate_lists()


    def populate_lists(self):
        filtro = self.filter_var.get()
        found_files = []

        try:
            if filtro in ("Todas", "Univariadas") and os.path.exists(GALLERY_UNI_DIR):
                for f in sorted(os.listdir(GALLERY_UNI_DIR)):
                    if f.endswith(".png"):
                        found_files.append(f"Univariadas/{f}")

            if filtro in ("Todas", "Bivariadas") and os.path.exists(GALLERY_BIV_DIR):
                for f in sorted(os.listdir(GALLERY_BIV_DIR)):
                    if f.endswith(".png"):
                        found_files.append(f"Bivariadas/{f}")

            if filtro == "Todas" and os.path.exists(GALLERY_DIR):
                for f in sorted(os.listdir(GALLERY_DIR)):
                    if f.endswith(".png"):
                        found_files.append(f)

            self.image_files = found_files
        except Exception as e:
            messagebox.showerror("Error al leer Galería", f"Error: {e}")
            self.image_files = []

        self.listbox_left.delete(0, tk.END)
        self.listbox_right.delete(0, tk.END)

        if not self.image_files:
            msg = f"No hay gráficas en '{filtro}'"
            self.listbox_left.insert(tk.END, msg)
            self.listbox_right.insert(tk.END, msg)
        else:
            for rel_path in self.image_files:
                # Muestra solo el nombre del archivo sin la carpeta ("Univariadas/" o "Bivariadas/")
                clean_display = os.path.basename(rel_path)
                self.listbox_left.insert(tk.END, clean_display)
                self.listbox_right.insert(tk.END, clean_display)

    def on_select_left(self, event):
        if not self.listbox_left.curselection():
            if self.img_ref_left:
                self.load_image_to_label(self.img_ref_left.filename, self.label_left, "left")
            return
        selected_index = self.listbox_left.curselection()[0]
        if not self.image_files or selected_index >= len(self.image_files):
            return
        # Busca la ruta real en self.image_files usando el índice seleccionado
        rel_filename = self.image_files[selected_index]
        self.load_image_to_label(rel_filename, self.label_left, "left")

    def on_select_right(self, event):
        if not self.listbox_right.curselection():
            if self.img_ref_right:
                self.load_image_to_label(self.img_ref_right.filename, self.label_right, "right")
            return
        selected_index = self.listbox_right.curselection()[0]
        if not self.image_files or selected_index >= len(self.image_files):
            return
        rel_filename = self.image_files[selected_index]
        self.load_image_to_label(rel_filename, self.label_right, "right")

    def load_image_to_label(self, rel_filename, label, side):
        img_path = os.path.join(GALLERY_DIR, rel_filename.replace("/", os.sep))
        if not rel_filename or not os.path.exists(img_path):
            label.config(text="Seleccione una imagen", image='')
            if side == "left": self.img_ref_left = None
            else: self.img_ref_right = None
            return

        try:
            label.update_idletasks()
            max_w = label.winfo_width()
            max_h = label.winfo_height()

            if max_w < 50: max_w = 600
            if max_h < 50: max_h = 600

            img = Image.open(img_path)
            img.thumbnail((max_w - 10, max_h - 10), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)

            label.config(image=img_tk, text="")

            if side == "left":
                self.img_ref_left = img_tk
                self.img_ref_left.filename = rel_filename
            else:
                self.img_ref_right = img_tk
                self.img_ref_right.filename = rel_filename

        except Exception as e:
            label.config(text=f"Error al cargar:\n{rel_filename}\n{e}", image='')
            if side == "left": self.img_ref_left = None
            else: self.img_ref_right = None


# --- CLASE: Ventana Simulador Algoritmo EM ---
class SimulatorWindow:
    def __init__(self, root, main_menu, dist_type, params):
        self.root = root
        self.main_menu = main_menu
        self.dist_type = dist_type
        self.params = params
        self.df = None
        self.data = None
        self.show_final_mixture = False
        self.em_results = None
        self.em_history = []
        self.em_iteration_vars = []
        self.loaded_filename = "" 

        self.window = tk.Toplevel(root)
        self.window.title(f"Simulador - {dist_type}")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_to_menu)

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=20, pady=20)
        main_container.pack(fill="both", expand=True)

        controls_frame = tk.Frame(main_container, bg="#2e2e5c", padx=15, pady=15)
        controls_frame.pack(side="left", fill="y", padx=(0, 20))

        plot_frame = tk.Frame(main_container, bg="#1a1a2e")
        plot_frame.pack(side="right", fill="both", expand=True)

        button_frame_bottom = tk.Frame(controls_frame, bg="#2e2e5c")
        button_frame_bottom.pack(side="bottom", fill="x", pady=(10, 0))
        tk.Button(button_frame_bottom, text="Limpiar", command=self.clear_fields, bg="#f44336", fg="white", relief="flat").pack(fill="x", pady=2)
        tk.Button(button_frame_bottom, text="Regresar al Menú", command=self.go_to_menu, bg="#6c757d", fg="white", relief="flat").pack(fill="x", pady=2)

        top_controls_frame = tk.Frame(controls_frame, bg="#2e2e5c")
        top_controls_frame.pack(side="top", fill="both", expand=True)

        tk.Label(top_controls_frame, text=f"Simulador {dist_type}", font=("Helvetica", 18, "bold"), bg="#2e2e5c", fg="white").pack(pady=10)

        self.entries = {}
        for param in self.params:
            row = tk.Frame(top_controls_frame, bg="#2e2e5c")
            tk.Label(row, text=f"{param}:", width=15, anchor='w', bg="#2e2e5c", fg="white").pack(side="left")
            entry = tk.Entry(row, width=10, bg="#1a1a2e", fg="white", insertbackground="white", relief="flat")
            entry.pack(side="right", padx=5)
            row.pack(pady=5, fill="x")
            self.entries[param] = entry
            if param == "Número de Iteraciones":
                entry.insert(0, "2")

        # Selector de tolerancia de convergencia 
        tol_row = tk.Frame(top_controls_frame, bg="#2e2e5c")
        
        # Selector de Inicialización (50/50, 63/37, K-Means) ---
        init_row = tk.Frame(top_controls_frame, bg="#2e2e5c")
        init_row.pack(pady=5, fill="x")
        tk.Label(init_row, text="Inicialización:", width=15, anchor='w', bg="#2e2e5c", fg="white").pack(side="left")
        
        self.init_method_var = tk.StringVar(value="50/50")
        init_menu = OptionMenu(init_row, self.init_method_var, "50/50", "63/37", "K-Means")
        init_menu.config(bg="#1a1a2e", fg="#FFD700", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=7)
        init_menu["menu"].config(bg="#1a1a2e", fg="white")
        init_menu.pack(side="right", padx=5)

        tol_row.pack(pady=5, fill="x")
        tk.Label(tol_row, text="Tolerancia (ε):", width=15, anchor='w', bg="#2e2e5c", fg="white").pack(side="left")
        
        self.tol_var = tk.StringVar(value="1e-6")
        tol_menu = OptionMenu(tol_row, self.tol_var, "1e-4", "1e-6", "1e-8")
        tol_menu.config(bg="#1a1a2e", fg="cyan", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=7)
        tol_menu["menu"].config(bg="#1a1a2e", fg="white")
        tol_menu.pack(side="right", padx=5)

            

        # --- Botones de acción y control EM ---
        action_em_frame = tk.Frame(top_controls_frame, bg="#2e2e5c")
        action_em_frame.pack(pady=10, fill="x") 
        tk.Button(action_em_frame, text="EM Bivariado", command=self.open_bivariate_window, bg="#9C27B0", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="left", expand=True, fill="x", padx=(0, 3))
        tk.Button(action_em_frame, text="EM Multivariado", command=self.open_multivariate_window, bg="#673AB7", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="left", expand=True, fill="x", padx=3)
        tk.Button(action_em_frame, text="1. Cargar", command=self.load_em_data, bg="#007bff", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="right", expand=True, fill="x", padx=(3, 0))

        column_selection_frame = tk.Frame(top_controls_frame, bg="#2e2e5c")
        column_selection_frame.pack(pady=10, fill="x")

        tk.Label(column_selection_frame, text="Variable:", anchor='w', bg="#2e2e5c", fg="white").pack(side="left", padx=5) 

        self.em_column_var = tk.StringVar(self.window)
        self.em_column_var.set("Cargue archivo") 
        self.em_column_var.trace("w", self.on_column_change)

        self.column_menu = OptionMenu(column_selection_frame, self.em_column_var, "")
        self.column_menu.config(bg="#1a1a2e", fg="grey", activebackground="#9a7fdd", relief="flat", highlightthickness=0, state="disabled", width=15) 
        self.column_menu["menu"].config(bg="#1a1a2e", fg="white")
        self.column_menu.pack(side="left", expand=True, fill="x", padx=5)

        run_save_frame = tk.Frame(top_controls_frame, bg="#2e2e5c")
        run_save_frame.pack(pady=5, fill="x") 

        self.run_em_button = tk.Button(run_save_frame, text="Ejecutar EM", command=self.run_em_algorithm, bg="#4CAF50", fg="white", relief="flat", state="disabled")
        self.run_em_button.pack(side="left", padx=(0,5), fill="x", expand=True) 

        self.save_plot_button = tk.Button(run_save_frame, text="Guardar Gráfica", command=self.save_plot, bg="#ff9800", fg="white", relief="flat", state="disabled")
        self.save_plot_button.pack(side="left", padx=(5,0), fill="x", expand=True) 

        history_frame = tk.Frame(top_controls_frame, bg="#2e2e5c")
        saved_rec_frame = tk.Frame(top_controls_frame, bg="#2e2e5c")
        saved_rec_frame.pack(pady=5, fill="x")
        self.save_record_button = tk.Button(saved_rec_frame, text="Guardar Registro", command=self.save_current_record, bg="#00bcd4", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.save_record_button.pack(side="left", padx=(0, 5), fill="x", expand=True)
        tk.Button(saved_rec_frame, text="Registros Guardados", command=self.open_saved_records, bg="#3f51b5", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="left", padx=(5, 0), fill="x", expand=True)

        history_frame.pack(pady=5, fill="x") 
        self.history_button = tk.Button(history_frame, text="Ver Historial", command=self.show_history_window, bg="#6c757d", fg="white", relief="flat", state="disabled")
        self.history_button.pack(side="left", padx=(0,5), fill="x", expand=True) 
        tk.Button(history_frame, text="Limpiar Historial", command=self.clear_em_history, bg="#f44336", fg="white", relief="flat").pack(side="left", padx=(5,0), fill="x", expand=True) 

        tk.Button(top_controls_frame, text="Superponer Mezcla Final", command=self.toggle_final_mixture, bg="#9a7fdd", fg="white", relief="flat").pack(fill="x", pady=5)

        self.show_final_params = tk.BooleanVar(value=True)
        self.final_params_checkbox = tk.Checkbutton(top_controls_frame, text="Mostrar Parámetros Finales", variable=self.show_final_params, command=self.draw_plot, bg="#2e2e5c", fg="white", selectcolor="#1a1a2e", anchor='w', state="disabled")
        self.final_params_checkbox.pack(fill="x", pady=5, padx=5)

        self.show_all_equations_button = tk.Button(top_controls_frame, text="Ver Ecuaciones", command=self.show_all_equations_window, bg="#ff9800", fg="white", relief="flat", state="disabled")
        self.show_all_equations_button.pack(fill="x", pady=5)

        checklist_container = tk.Frame(top_controls_frame, bg="#2e2e5c")
        checklist_container.pack(fill="both", expand=True, pady=10)
        tk.Label(checklist_container, text="Superponer Iteraciones:", font=("Helvetica", 12), bg="#2e2e5c", fg="white").pack(anchor='w') 

        _, self.checklist_frame = create_styled_scrollable_frame(checklist_container, bg_color="#1a1a2e")

        plt.style.use('dark_background')
        self.fig, self.ax = plt.subplots(figsize=(8, 6), facecolor='#1a1a2e')
        self.ax.set_facecolor('#2e2e5c')
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg='#1a1a2e', highlightthickness=0, bd=0)
        widget.pack(fill="both", expand=True, padx=(0, 2)) 
        self.ax.set_title("El histograma aparecerá aquí")
        self.canvas.draw()

    def clear_fields(self):
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        if "Número de Iteraciones" in self.entries:
            self.entries["Número de Iteraciones"].insert(0, "2")
        self.tol_var.set("1e-6")
        self.init_method_var.set("50/50")
            
        self.df = None
        self.data = None
        self.em_results = None
        self.em_history = []
        self.show_final_mixture = False
        
        self.em_column_var.set("Cargue archivo") 
        self.column_menu.config(state="disabled", fg="grey")
        self.show_final_params.set(True)
        self.final_params_checkbox.config(state='disabled')
        self.show_all_equations_button.config(state="disabled")
        self.save_plot_button.config(state="disabled")
        self.run_em_button.config(state="disabled")
        self.history_button.config(state="disabled")
        self.save_record_button.config(state="disabled")
        
        for widget in self.checklist_frame.winfo_children():
            widget.destroy()
        self.em_iteration_vars = []

        self.ax.clear()
        self.ax.set_title("El histograma aparecerá aquí")
        self.canvas.draw()

    def go_to_menu(self):
        self.window.destroy()
        self.main_menu.deiconify()

    def open_bivariate_window(self):
        if self.df is None:
            messagebox.showinfo("Aviso", "Por favor cargue un archivo primero para analizar sus variables en 2D.")
            return
        self.window.withdraw()
        BivariateEMWindow(self.root, self.window, self.df, self.loaded_filename)
    
    def load_em_data(self):
        try:
            kwargs = {
                "title": "Selecciona el archivo de datos",
                "filetypes": (("Excel files", "*.xlsx"), ("CSV files", "*.csv"), ("All files", "*.*"))
            }
            if os.path.exists("ArchivosPC"):
                kwargs["initialdir"] = "ArchivosPC"

            filepath = filedialog.askopenfilename(**kwargs)
            if not filepath: return

            filename_with_ext = os.path.basename(filepath)
            new_loaded_filename = os.path.splitext(filename_with_ext)[0]
            
            self.clear_fields() 
            self.loaded_filename = new_loaded_filename

            if filepath.endswith('.csv'):
                self.df = pd.read_csv(filepath)
            else:
                self.df = pd.read_excel(filepath)

            menu = self.column_menu["menu"]
            menu.delete(0, "end")
            numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
            suggested_columns = [
                'radius (nucA)', 'texture (nucA)', 'perimeter (nucA)', 'area (nucA)',
                'smoothness (nucA)', 'compactness (nucA)', 'concavity (nucA)', 'concave points (nucA)',
                'symmetry (nucA)', 'fractal dimension (nucA)',
                'PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6'
            ]
            available_columns = [col for col in suggested_columns if col in numeric_cols]
            other_numeric_cols = [col for col in numeric_cols if col not in available_columns]
            available_columns.extend(other_numeric_cols)

            if not available_columns:
                messagebox.showerror("Error de Datos", "No se encontraron columnas numéricas.")
                return

            for col in available_columns:
                menu.add_command(label=col, command=lambda value=col: self.em_column_var.set(value))

            self.em_column_var.set(available_columns[0])
            self.column_menu.config(state="normal", fg="white")

        except Exception as e:
            messagebox.showerror("Error al Cargar Datos", f"Ocurrió un error: {e}")

    def on_column_change(self, *args):
        if self.df is None: return
        self.em_results = None
        self.show_final_mixture = False
        self.final_params_checkbox.config(state='disabled')
        self.show_all_equations_button.config(state="disabled")
        self.save_plot_button.config(state="disabled")
        self.save_record_button.config(state="disabled")

        for widget in self.checklist_frame.winfo_children(): widget.destroy()
        self.em_iteration_vars = []

        column = self.em_column_var.get()
        if not column or column == "Cargue archivo": return

        try:
            numeric_data = pd.to_numeric(self.df[column], errors='coerce')
            self.data = numeric_data.dropna().values

            if len(self.data) == 0:
                messagebox.showwarning("Datos Vacíos", f"La columna '{column}' está vacía.")
                self.run_em_button.config(state="disabled")
                self.ax.clear(); self.ax.set_title("Datos no válidos"); self.canvas.draw()
                return

            self.run_em_button.config(state="normal")
            self.draw_plot()

        except KeyError:
             messagebox.showerror("Error de Columna", f"Columna '{column}' no encontrada.")
             self.run_em_button.config(state="disabled")
        except Exception as e:
            messagebox.showerror("Error de Procesamiento", f"No se pudo procesar '{column}'.\nError: {e}")
            self.run_em_button.config(state="disabled")

    def run_em_algorithm(self):
        try:
            if self.data is None: messagebox.showinfo("Información", "No hay datos cargados."); return

            for widget in self.checklist_frame.winfo_children(): widget.destroy()
            self.em_iteration_vars = []

            num_iterations = int(self.entries["Número de Iteraciones"].get())
            if num_iterations <= 0: raise ValueError("Iteraciones debe ser > 0.")

            n_total = len(self.data)
            init_mode = self.init_method_var.get()

            if init_mode == "63/37":
                data_sorted = np.sort(self.data)
                n1 = int(n_total * 0.63)
                data1, data2 = data_sorted[:n1], data_sorted[n1:]
                pi1_init, pi2_init = 0.63, 0.37
                mu1_init = np.mean(data1) if len(data1) > 0 else np.mean(self.data) - np.std(self.data)
                mu2_init = np.mean(data2) if len(data2) > 0 else np.mean(self.data) + np.std(self.data)
                sigma1_init = np.std(data1) if len(data1) > 1 else np.std(self.data)
                sigma2_init = np.std(data2) if len(data2) > 1 else np.std(self.data)
            elif init_mode == "K-Means":
                centroids, labels = kmeans2(self.data.astype(float), 2, minit='points', iter=20)
                if centroids[0] > centroids[1]:
                    centroids = centroids[::-1]
                    labels = 1 - labels
                data1 = self.data[labels == 0]
                data2 = self.data[labels == 1]
                pi1_init = len(data1) / n_total if len(data1) > 0 else 0.5
                pi2_init = 1.0 - pi1_init
                mu1_init = centroids[0]
                mu2_init = centroids[1]
                sigma1_init = np.std(data1) if len(data1) > 1 else np.std(self.data)
                sigma2_init = np.std(data2) if len(data2) > 1 else np.std(self.data)
            else:  # "50/50"
                data_sorted = np.sort(self.data)
                n1 = n_total // 2
                data1, data2 = data_sorted[:n1], data_sorted[n1:]
                pi1_init, pi2_init = 0.5, 0.5
                mu1_init = np.mean(data1) if len(data1) > 0 else np.mean(self.data) - np.std(self.data)
                mu2_init = np.mean(data2) if len(data2) > 0 else np.mean(self.data) + np.std(self.data)
                sigma1_init = np.std(data1) if len(data1) > 1 else np.std(self.data)
                sigma2_init = np.std(data2) if len(data2) > 1 else np.std(self.data)

            params = {'pi1': pi1_init, 'pi2': pi2_init, 'mu1': mu1_init, 'mu2': mu2_init,
                      'sigma1': max(sigma1_init, 0.01), 'sigma2': max(sigma2_init, 0.01)}
            iteration_steps = []

            prev_log_likelihood = None
            tol = float(self.tol_var.get())
            converged_iter = None

            for i in range(num_iterations):
                pdf1 = stats.norm.pdf(self.data, params['mu1'], params['sigma1'])
                pdf2 = stats.norm.pdf(self.data, params['mu2'], params['sigma2'])
                numerator1 = params['pi1'] * pdf1 
                numerator2 = params['pi2'] * pdf2
                denominator = numerator1 + numerator2
                denominator[denominator == 0] = np.finfo(float).eps

                current_log_likelihood = np.mean(np.log(denominator))

                gamma1 = numerator1 / denominator
                gamma2 = 1 - gamma1
                sum_gamma1, sum_gamma2 = np.sum(gamma1), np.sum(gamma2)

                if sum_gamma1 < 1e-6 or sum_gamma2 < 1e-6:
                    break

                params['pi1'], params['pi2'] = sum_gamma1 / n_total, sum_gamma2 / n_total
                params['mu1'], params['mu2'] = np.sum(gamma1 * self.data) / sum_gamma1, np.sum(gamma2 * self.data) / sum_gamma2
                params['sigma1'] = np.sqrt(np.sum(gamma1 * (self.data - params['mu1']) ** 2) / sum_gamma1)
                params['sigma2'] = np.sqrt(np.sum(gamma2 * (self.data - params['mu2']) ** 2) / sum_gamma2)
                iteration_steps.append(params.copy())

                if prev_log_likelihood is not None and abs(current_log_likelihood - prev_log_likelihood) < tol:
                    converged_iter = i + 1
                    break
                prev_log_likelihood = current_log_likelihood

            if converged_iter:
                messagebox.showinfo("Optimización Alcanzada", f"El modelo alcanzó su punto máximo de optimización en la iteración {converged_iter} (de {num_iterations} solicitadas).")

            self.em_results = {"steps": iteration_steps}
            history_entry = {"column": self.em_column_var.get(), "iterations": num_iterations, "steps": iteration_steps}
            self.em_history.append(history_entry)
            self.history_button.config(state="normal")

            for i in range(len(iteration_steps)):
                iter_frame = tk.Frame(self.checklist_frame, bg="#2e2e5c")
                tk.Label(iter_frame, text=f"Iter {i+1}:", fg="white", bg="#2e2e5c").pack(side="left", padx=5) 
                var1 = tk.BooleanVar(); cb1 = tk.Checkbutton(iter_frame, text="N1", variable=var1, command=self.draw_plot, bg="#2e2e5c", fg="cyan", selectcolor="#1a1a2e"); cb1.pack(side="left")
                var2 = tk.BooleanVar(); cb2 = tk.Checkbutton(iter_frame, text="N2", variable=var2, command=self.draw_plot, bg="#2e2e5c", fg="magenta", selectcolor="#1a1a2e"); cb2.pack(side="left")
                var_mezcla = tk.BooleanVar(); cb_mezcla = tk.Checkbutton(iter_frame, text="Mezcla", variable=var_mezcla, command=self.draw_plot, bg="#2e2e5c", fg="yellow", selectcolor="#1a1a2e"); cb_mezcla.pack(side="left")
                var_params = tk.BooleanVar(value=True); cb_params = tk.Checkbutton(iter_frame, text="Val", variable=var_params, command=self.draw_plot, bg="#2e2e5c", fg="#FFD700", selectcolor="#1a1a2e"); cb_params.pack(side="left", padx=5) 
                self.em_iteration_vars.append((var1, var2, var_mezcla, var_params))
                iter_frame.pack(anchor="w", fill="x") 

            self.show_all_equations_button.config(state="normal")
            self.save_plot_button.config(state="normal")
            self.save_record_button.config(state="normal")
            self.draw_plot()

        except Exception as e: messagebox.showerror("Error en Algoritmo EM", f"Ocurrió un error: {e}")


    def save_plot(self):
        if self.df is None or self.fig is None or not self.em_results:
            messagebox.showwarning("Sin Gráfica", "Ejecute el algoritmo primero.")
            return
        try:
            os.makedirs(GALLERY_UNI_DIR, exist_ok=True)
            variable = self.em_column_var.get()
            real_iters = len(self.em_results['steps'])
            tol = self.tol_var.get()
            current_filename = self.loaded_filename if self.loaded_filename else "datos"
            def clean_filename(s):
                s = s.replace(" ", "_")
                return "".join(c for c in s if c.isalnum() or c in ('_', '-', '(', ')'))

            safe_filename = clean_filename(current_filename)
            safe_variable = clean_filename(variable)
            clean_init = self.init_method_var.get().replace("/", "-").lower()

            base_name = f"{safe_filename}_{safe_variable}_{real_iters}iters_{tol}_{clean_init}"
            filename = f"{base_name}.png"
            save_path = os.path.join(GALLERY_UNI_DIR, filename)

            version = 1
            while os.path.exists(save_path):
                filename = f"{base_name}_V{version}.png"
                save_path = os.path.join(GALLERY_UNI_DIR, filename)
                version += 1

            self.fig.patch.set_facecolor('#1a1a2e')
            self.fig.savefig(save_path, facecolor=self.fig.get_facecolor(), dpi=150, bbox_inches='tight')
            messagebox.showinfo("Éxito", f"Gráfica guardada en Univariadas:\n{filename}")


        except Exception as e:
            messagebox.showerror("Error al guardar", f"No se pudo guardar: {e}")

    def toggle_final_mixture(self):
        if self.em_results is None: messagebox.showinfo("Información", "Ejecute EM primero."); return
        self.show_final_mixture = not self.show_final_mixture
        new_state = "normal" if self.show_final_mixture else "disabled"
        self.final_params_checkbox.config(state=new_state)
        self.draw_plot()

    def draw_plot(self):
        if self.data is None: self.ax.clear(); self.ax.set_title("Cargue datos"); self.canvas.draw(); return
        self.ax.clear()

        selected_column = self.em_column_var.get(); bins = 50
        self.ax.hist(self.data, bins=bins, density=True, alpha=0.6, label=f"Datos '{selected_column}'", color="#9a7fdd")
        legend_needed = any(v.get() for row in self.em_iteration_vars for v in row[:3]) or self.show_final_mixture

        titulo = f"Distribución de {selected_column}"

        if self.em_results:
            x_curve = np.linspace(self.data.min(), self.data.max(), 500); num_iterations = len(self.em_iteration_vars)
            colors1 = plt.cm.cool(np.linspace(0.3, 1, num_iterations)); colors2 = plt.cm.autumn(np.linspace(0.3, 1, num_iterations)); colors_mezcla = plt.cm.summer(np.linspace(0.3, 1, num_iterations))
            for i, (var1, var2, var_mezcla, var_params) in enumerate(self.em_iteration_vars):
                if var1.get() or var2.get() or var_mezcla.get():
                    p = self.em_results['steps'][i]
                    if var1.get():
                        pdf1 = stats.norm.pdf(x_curve, p['mu1'], p['sigma1']) * p['pi1']; self.ax.plot(x_curve, pdf1, color=colors1[i], ls='--', label=f'N1 (Iter {i+1})')
                        if var_params.get(): peak_y1 = np.max(pdf1) if pdf1.size>0 else 0; peak_x1 = x_curve[np.argmax(pdf1)] if pdf1.size>0 else self.data.min(); param_text1 = f"μ₁={p['mu1']:.5f}\nσ₁={p['sigma1']:.5f}\nπ₁={p['pi1']:.5f}"; self.ax.text(peak_x1,peak_y1,param_text1,color=colors1[i],fontsize=8,va='bottom',ha='center',backgroundcolor=(0,0,0,0.5))
                    if var2.get():
                        pdf2 = stats.norm.pdf(x_curve, p['mu2'], p['sigma2']) * p['pi2']; self.ax.plot(x_curve, pdf2, color=colors2[i], ls=':', label=f'N2 (Iter {i+1})')
                        if var_params.get(): peak_y2 = np.max(pdf2) if pdf2.size>0 else 0; peak_x2 = x_curve[np.argmax(pdf2)] if pdf2.size>0 else self.data.max(); param_text2 = f"μ₂={p['mu2']:.5f}\nσ₂={p['sigma2']:.5f}\nπ₂={p['pi2']:.5f}"; self.ax.text(peak_x2,peak_y2,param_text2,color=colors2[i],fontsize=8,va='bottom',ha='center',backgroundcolor=(0,0,0,0.5))
                    if var_mezcla.get():
                        pdf1_m=stats.norm.pdf(x_curve, p['mu1'], p['sigma1'])*p['pi1']; pdf2_m=stats.norm.pdf(x_curve, p['mu2'], p['sigma2'])*p['pi2']; self.ax.plot(x_curve,pdf1_m+pdf2_m,color=colors_mezcla[i],ls='-',label=f'Mezcla (Iter {i+1})')
            if self.show_final_mixture and self.em_results['steps']:
                p_final = self.em_results['steps'][-1]; pdf1_final = stats.norm.pdf(x_curve, p_final['mu1'], p_final['sigma1']) * p_final['pi1']; pdf2_final = stats.norm.pdf(x_curve, p_final['mu2'], p_final['sigma2']) * p_final['pi2']
                self.ax.plot(x_curve, pdf1_final + pdf2_final, 'y-', lw=3, label="Mezcla Final"); self.ax.plot(x_curve, pdf1_final, color='cyan', ls='--', lw=1.5, alpha=0.8); self.ax.plot(x_curve, pdf2_final, color='magenta', ls=':', lw=1.5, alpha=0.8)
                if self.show_final_params.get():
                    peak_y1_final=np.max(pdf1_final) if pdf1_final.size>0 else 0; peak_x1_final=x_curve[np.argmax(pdf1_final)] if pdf1_final.size>0 else self.data.min(); param_text1_final=f"Final\nμ₁={p_final['mu1']:.5f}\nσ₁={p_final['sigma1']:.5f}\nπ₁={p_final['pi1']:.5f}"; self.ax.text(peak_x1_final,peak_y1_final,param_text1_final,color='cyan',fontsize=9,va='bottom',ha='center',backgroundcolor=(0,0,0,0.5))
                    peak_y2_final=np.max(pdf2_final) if pdf2_final.size>0 else 0; peak_x2_final=x_curve[np.argmax(pdf2_final)] if pdf2_final.size>0 else self.data.max(); param_text2_final=f"Final\nμ₂={p_final['mu2']:.5f}\nσ₂={p_final['sigma2']:.5f}\nπ₂={p_final['pi2']:.5f}"; self.ax.text(peak_x2_final,peak_y2_final,param_text2_final,color='magenta',fontsize=9,va='bottom',ha='center',backgroundcolor=(0,0,0,0.5))

            total_iters = len(self.em_results['steps']) if self.em_results else 0
            vars_lbl = extract_vars_label(self.loaded_filename)
            init_lbl = self.init_method_var.get()
            titulo = f"Análisis EM univariado: {selected_column} {total_iters} iteraciones{vars_lbl} - {init_lbl}"

        
        self.ax.set_title(titulo, color="white")
        self.ax.set_xlabel(f"Valor ({selected_column})")
        self.ax.set_ylabel("Densidad")
        if legend_needed: self.ax.legend(loc='upper right')
        self.fig.tight_layout()
        self.canvas.draw()

    def clear_em_history(self):
        self.em_history = []
        self.history_button.config(state="disabled")
        messagebox.showinfo("Historial", "Historial limpiado.")

    def show_history_window(self):
        if not self.em_history: messagebox.showinfo("Historial Vacío", "No hay ejecuciones."); return
        history_win = tk.Toplevel(self.window); history_win.title("Historial Ejecuciones EM"); history_win.geometry("1200x700"); history_win.configure(bg="#1a1a2e")
        main_frame = tk.Frame(history_win, bg="#1a1a2e"); main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        bottom_frame = tk.Frame(main_frame, bg="#1a1a2e"); bottom_frame.pack(side="bottom", fill="x", pady=(10, 0))
        def clear_and_close(): self.clear_em_history(); history_win.destroy()
        tk.Button(bottom_frame, text="Limpiar Historial", command=clear_and_close, bg="#f44336", fg="white", relief="flat").pack()
        top_frame = tk.Frame(main_frame, bg="#1a1a2e"); top_frame.pack(fill="both", expand=True)
        _, scrollable_frame = create_styled_scrollable_frame(top_frame, bg_color="#1a1a2e", allow_x=True)
        for i, entry in enumerate(self.em_history):
            exec_num = i + 1; iters = entry['iterations']; col_name = entry.get('column', 'N/A')
            col_frame = tk.Frame(scrollable_frame, bg="#2e2e5c", padx=10, pady=10, bd=1, relief="solid"); col_frame.grid(row=0, column=i, sticky="ns", padx=10, pady=10)
            header = f"Ejec. {exec_num} ({iters} iters)\nVar: {col_name}"; tk.Label(col_frame, text=header, font=("Courier", 12, "bold"), bg="#2e2e5c", fg="white", justify="left").pack(anchor='w', pady=(0, 10)) 
            for j, step_params in enumerate(entry['steps']):
                iter_header = f"-- Iter {j+1} --"; tk.Label(col_frame, text=iter_header, font=("Courier", 10, "underline"), bg="#2e2e5c", fg="white").pack(anchor='w', pady=(5,0)) 
                p = step_params
                tk.Label(col_frame, text=" G1:", font=("Courier", 10, "bold"), bg="#2e2e5c", fg="cyan").pack(anchor='w', pady=(5,0)); tk.Label(col_frame, text=f"  μ:{p['mu1']:.4f}", font=("Courier",10), bg="#2e2e5c", fg="white").pack(anchor='w'); tk.Label(col_frame, text=f"  σ:{p['sigma1']:.4f}", font=("Courier",10), bg="#2e2e5c", fg="white").pack(anchor='w'); tk.Label(col_frame, text=f"  π:{p['pi1']:.4f}", font=("Courier",10), bg="#2e2e5c", fg="white").pack(anchor='w') 
                tk.Label(col_frame, text=" G2:", font=("Courier", 10, "bold"), bg="#2e2e5c", fg="magenta").pack(anchor='w', pady=(5,0)); tk.Label(col_frame, text=f"  μ:{p['mu2']:.4f}", font=("Courier",10), bg="#2e2e5c", fg="white").pack(anchor='w'); tk.Label(col_frame, text=f"  σ:{p['sigma2']:.4f}", font=("Courier",10), bg="#2e2e5c", fg="white").pack(anchor='w'); tk.Label(col_frame, text=f"  π:{p['pi2']:.4f}", font=("Courier",10), bg="#2e2e5c", fg="white").pack(anchor='w') 

    def show_all_equations_window(self):
        if self.em_results is None: messagebox.showerror("Error", "Ejecute EM primero."); return
        eq_win = tk.Toplevel(self.window); eq_win.title("Ecuaciones Iteraciones"); eq_win.geometry("700x600"); eq_win.configure(bg="#1a1a2e")
        title_font = font.Font(family="Helvetica", size=16, weight="bold")
        iter_font = font.Font(family="Helvetica", size=14, weight="bold")
        eq_font = font.Font(family="Courier", size=14)
        tk.Label(eq_win, text="Ecuaciones de Mezcla de Normales por Iteración\n  π₁·N(x; μ₁, σ₁²) + π₂·N(y; μ₂, σ₂²)", font=title_font, bg="#1a1a2e", fg="white").pack(pady=(15, 10)) 
        main_frame = tk.Frame(eq_win, bg="#1a1a2e"); main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        _, scrollable_frame = create_styled_scrollable_frame(main_frame, bg_color="#1a1a2e")
        for i, params in enumerate(self.em_results['steps']):
            iter_container = tk.Frame(scrollable_frame, bg="#2e2e5c", pady=10); iter_container.pack(fill="x", expand=True, pady=10, padx=5)
            tk.Label(iter_container, text=f"Iteración {i + 1}", font=iter_font, bg="#2e2e5c", fg="white").pack(pady=(0, 10))
            eq_frame = tk.Frame(iter_container, bg="#2e2e5c"); eq_frame.pack(pady=5, expand=True)
            pi1, mu1, sigma1 = params['pi1'], params['mu1'], params['sigma1']; pi2, mu2, sigma2 = params['pi2'], params['mu2'], params['sigma2']
            tk.Label(eq_frame, text=f" {pi1:.3f}", font=eq_font, bg="#2e2e5c", fg="cyan").pack(side="left")
            tk.Label(eq_frame, text=f"·N(x; {mu1:.2f}, {sigma1**2:.2f})", font=eq_font, bg="#2e2e5c", fg="white").pack(side="left")
            tk.Label(eq_frame, text=" + ", font=eq_font, bg="#2e2e5c", fg="white").pack(side="left")
            tk.Label(eq_frame, text=f"{pi2:.3f}", font=eq_font, bg="#2e2e5c", fg="magenta").pack(side="left")
            tk.Label(eq_frame, text=f"·N(y; {mu2:.2f}, {sigma2**2:.2f})", font=eq_font, bg="#2e2e5c", fg="white").pack(side="left")

    def save_current_record(self):
        if not self.em_results or not self.em_results["steps"]: return
        final = self.em_results["steps"][-1]
        iters = len(self.em_results["steps"])
        tol = self.tol_var.get()
        init_m = self.init_method_var.get()
        col = self.em_column_var.get()
        src = self.loaded_filename if self.loaded_filename else "sin_archivo"
        short_name = build_short_name(src, col, iters, tol, init_m, "uni")

        record = {
            "short_name": short_name,
            "type": "uni",
            "source_file": src,
            "column": col,
            "iterations": iters,
            "tolerance": tol,
            "init_method": init_m,
            "pi1": float(final["pi1"]), "mu1": float(final["mu1"]), "sigma1": float(final["sigma1"]),
            "pi2": float(final["pi2"]), "mu2": float(final["mu2"]), "sigma2": float(final["sigma2"])
        }
        saved_as = save_new_record(record)
        messagebox.showinfo("Registro Guardado", f"Parámetros guardados como:\n{saved_as}")

    def open_saved_records(self):
        self.window.withdraw()
        SavedRecordsWindow(self.root, self.window)

    def open_multivariate_window(self):
        if self.df is None:
            messagebox.showinfo("Aviso", "Por favor cargue un archivo primero para analizar sus variables en N dimensiones.")
            return
        self.window.withdraw()
        MultivariateEMWindow(self.root, self.window, self.df, self.loaded_filename)




# --- CLASE: Ventana EM Bivariado ---
class BivariateEMWindow:
    def __init__(self, root, parent_window, df=None, loaded_filename=""):
        self.root = root
        self.parent_window = parent_window
        self.df = df
        self.loaded_filename = loaded_filename

        self.em_results = None       
        self.em_history = []         
        self.em_iteration_vars = []  
        self.show_final_mixture = False 
        self.show_final_params_var = tk.BooleanVar(value=True) 

        self.window = tk.Toplevel(root)
        self.window.title("Algoritmo EM Bivariado - Avanzado")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)

        self.var_x = tk.StringVar(value="Seleccione X")
        self.var_y = tk.StringVar(value="Seleccione Y")
        self.num_iterations = tk.StringVar(value="10")

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=10, pady=10)
        main_container.pack(fill="both", expand=True)

        # Panel Izquierdo
        left_panel = tk.Frame(main_container, bg="#2e2e5c", padx=8, pady=8, width=360)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False) 

        tk.Label(left_panel, text="EM Bivariado (2 Variables)", font=("Helvetica", 14, "bold"), bg="#2e2e5c", fg="white").pack(pady=(5, 10))
        
        sel_frame = tk.Frame(left_panel, bg="#2e2e5c")
        sel_frame.pack(fill="x", pady=2)
        
        tk.Label(sel_frame, text="Var X:", bg="#2e2e5c", fg="white", font=("Helvetica", 9, "bold")).grid(row=0, column=0, sticky="w")
        self.menu_x = OptionMenu(sel_frame, self.var_x, "")
        self.menu_x.config(bg="#1a1a2e", fg="white", highlightthickness=0, width=22)
        self.menu_x.grid(row=0, column=1, padx=5, pady=2)

        tk.Label(sel_frame, text="Var Y:", bg="#2e2e5c", fg="white", font=("Helvetica", 9, "bold")).grid(row=1, column=0, sticky="w")
        self.menu_y = OptionMenu(sel_frame, self.var_y, "")
        self.menu_y.config(bg="#1a1a2e", fg="white", highlightthickness=0, width=22)
        self.menu_y.grid(row=1, column=1, padx=5, pady=2)

        iter_frame = tk.Frame(left_panel, bg="#2e2e5c")

        # Selector de Inicialización en Bivariado ---
        init_biv_frame = tk.Frame(left_panel, bg="#2e2e5c")
        init_biv_frame.pack(fill="x", pady=3)
        tk.Label(init_biv_frame, text="Inicialización:", bg="#2e2e5c", fg="white").pack(side="left")
        self.init_biv_var = tk.StringVar(value="50/50")
        init_biv_menu = OptionMenu(init_biv_frame, self.init_biv_var, "50/50", "63/37", "K-Means")
        init_biv_menu.config(bg="#1a1a2e", fg="#FFD700", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=10)
        init_biv_menu["menu"].config(bg="#1a1a2e", fg="white")
        init_biv_menu.pack(side="left", padx=10)


        iter_frame.pack(fill="x", pady=5)
        tk.Label(iter_frame, text="Iteraciones:", bg="#2e2e5c", fg="white").pack(side="left")
        tk.Entry(iter_frame, textvariable=self.num_iterations, width=5, bg="#1a1a2e", fg="white", insertbackground="white").pack(side="left", padx=(5, 10))

        # Selector de Tolerancia en la misma fila ---
        tk.Label(iter_frame, text="Tol:", bg="#2e2e5c", fg="white").pack(side="left")
        self.tol_biv_var = tk.StringVar(value="1e-6")
        tol_biv_menu = OptionMenu(iter_frame, self.tol_biv_var, "1e-4", "1e-6", "1e-8")
        tol_biv_menu.config(bg="#1a1a2e", fg="cyan", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=5)
        tol_biv_menu["menu"].config(bg="#1a1a2e", fg="white")
        tol_biv_menu.pack(side="left", padx=5)

        btns_frame = tk.Frame(left_panel, bg="#2e2e5c")
        btns_frame.pack(fill="x", pady=5)

        self.btn_run = tk.Button(btns_frame, text="3. Ejecutar EM", command=self.run_bivariate_em, 
                  bg="#4CAF50", fg="white", font=("Helvetica", 9, "bold"), relief="flat")
        self.btn_run.pack(side="left", fill="x", expand=True, padx=(0, 2))

        self.btn_save = tk.Button(btns_frame, text="4. Guardar Gráfica", command=self.save_plot, 
                  bg="#ff9800", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_save.pack(side="right", fill="x", expand=True, padx=(2, 0))

        hist_frame = tk.Frame(left_panel, bg="#2e2e5c")
        saved_biv_frame = tk.Frame(left_panel, bg="#2e2e5c")
        saved_biv_frame.pack(fill="x", pady=5)
        self.btn_save_rec = tk.Button(saved_biv_frame, text="Guardar Registro", command=self.save_current_record, bg="#00bcd4", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_save_rec.pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(saved_biv_frame, text="Registros Guardados", command=self.open_saved_records, bg="#3f51b5", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="right", fill="x", expand=True, padx=(2, 0))

        hist_frame.pack(fill="x", pady=5)
        self.btn_history = tk.Button(hist_frame, text="Ver Historial", command=self.show_history_window, 
                  bg="#6c757d", fg="white", relief="flat", state="disabled", font=("Helvetica", 9))
        self.btn_history.pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(hist_frame, text="Limpiar Historial", command=self.clear_history, 
                  bg="#f44336", fg="white", relief="flat", font=("Helvetica", 9)).pack(side="right", fill="x", expand=True, padx=(2, 0))

        mix_3d_frame = tk.Frame(left_panel, bg="#2e2e5c")
        mix_3d_frame.pack(fill="x", pady=(5, 2))

        self.btn_final_mix = tk.Button(mix_3d_frame, text="Mezcla Final", command=self.toggle_final_mixture, 
                  bg="#9a7fdd", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_final_mix.pack(side="left", fill="x", expand=True, padx=(0, 2))

        self.btn_3d = tk.Button(mix_3d_frame, text="Vista 3D", command=self.open_3d_window, 
                  bg="#00bcd4", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_3d.pack(side="right", fill="x", expand=True, padx=(2, 0))

        self.chk_params = tk.Checkbutton(left_panel, text="Mostrar Parámetros Finales", variable=self.show_final_params_var, 
                       command=self.draw_plot, bg="#2e2e5c", fg="white", selectcolor="#1a1a2e", anchor="w", state="disabled")
        self.chk_params.pack(fill="x")

        self.btn_eq = tk.Button(left_panel, text="Ver Ecuaciones", command=self.show_equations_window, 
                  bg="#ff9800", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_eq.pack(fill="x", pady=5)

        bottom_btns_frame = tk.Frame(left_panel, bg="#2e2e5c")
        bottom_btns_frame.pack(fill="x", pady=10, side="bottom")

        tk.Button(bottom_btns_frame, text="Limpiar", command=self.clear_all, 
                  bg="#f44336", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="left", fill="x", expand=True, padx=(0, 2))
        
        tk.Button(bottom_btns_frame, text="Regresar", command=self.go_back, 
                  bg="#6c757d", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="right", fill="x", expand=True, padx=(2, 0))

        tk.Label(left_panel, text="Superponer Iteraciones:", font=("Helvetica", 10), bg="#2e2e5c", fg="white", anchor="w").pack(fill="x", pady=(5, 0))
        
        checklist_container = tk.Frame(left_panel, bg="#1a1a2e")
        checklist_container.pack(fill="both", expand=True, pady=5)
        
        self.canvas_chk, self.frame_chk = create_styled_scrollable_frame(checklist_container, bg_color="#1a1a2e")
        
        def _on_mousewheel(event):
            self.canvas_chk.yview_scroll(int(-1*(event.delta/120)), "units")
        
        self.canvas_chk.bind("<Enter>", lambda _: self.canvas_chk.bind_all("<MouseWheel>", _on_mousewheel))
        self.canvas_chk.bind("<Leave>", lambda _: self.canvas_chk.unbind_all("<MouseWheel>"))

        # Panel Derecho (Gráfica)
        plot_frame = tk.Frame(main_container, bg="#1a1a2e")
        plot_frame.pack(side="right", fill="both", expand=True)

        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.fig.patch.set_facecolor('#1a1a2e')
        self.ax.set_facecolor('#2e2e5c')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().configure(highlightthickness=0, bd=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        
        if self.df is not None:
            self.populate_menus()

    def go_back(self):
        self.window.destroy()
        self.parent_window.deiconify()

    def clear_all(self):
        self.em_results = None
        self.show_final_mixture = False
        self.ax.clear()
        self.ax.set_facecolor('#2e2e5c')
        self.canvas.draw()
        for widget in self.frame_chk.winfo_children(): widget.destroy()
        self.em_iteration_vars = []
        self.btn_save.config(state="disabled")
        self.btn_final_mix.config(state="disabled")
        self.btn_3d.config(state="disabled")
        self.chk_params.config(state="disabled")
        self.btn_eq.config(state="disabled")
        self.btn_save_rec.config(state="disabled")

    def clear_history(self):
        self.em_history = []
        self.btn_history.config(state="disabled")
        messagebox.showinfo("Historial", "Historial borrado.")

    def populate_menus(self):
        if self.df is None: return
        numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        menu_x = self.menu_x["menu"]; menu_x.delete(0, "end")
        menu_y = self.menu_y["menu"]; menu_y.delete(0, "end")
        for col in numeric_cols:
            menu_x.add_command(label=col, command=lambda v=col: self.var_x.set(v))
            menu_y.add_command(label=col, command=lambda v=col: self.var_y.set(v))
        if len(numeric_cols) >= 2:
            pc_cols = [c for c in numeric_cols if "PC" in c]
            if len(pc_cols) >= 2: self.var_x.set(pc_cols[0]); self.var_y.set(pc_cols[1])
            else: self.var_x.set(numeric_cols[0]); self.var_y.set(numeric_cols[1])

    def run_bivariate_em(self):
        col_x = self.var_x.get(); col_y = self.var_y.get()
        if self.df is None or col_x == "Seleccione X" or col_y == "Seleccione Y": return
        try: iters = int(self.num_iterations.get())
        except: return
        self.clear_all()

        data = self.df[[col_x, col_y]].dropna().values
        n_samples = len(data)
        init_mode = self.init_biv_var.get()

        if init_mode == "63/37":
            data_sorted = data[data[:, 0].argsort()]
            mid = int(n_samples * 0.63)
            mu1 = np.mean(data_sorted[:mid], axis=0); cov1 = np.cov(data_sorted[:mid], rowvar=False); pi1 = 0.63
            mu2 = np.mean(data_sorted[mid:], axis=0); cov2 = np.cov(data_sorted[mid:], rowvar=False); pi2 = 0.37
        elif init_mode == "K-Means":
            centroids, labels = kmeans2(data.astype(float), 2, minit='points', iter=20)
            if centroids[0][0] > centroids[1][0]:
                centroids = centroids[::-1]
                labels = 1 - labels
            g1 = data[labels == 0]
            g2 = data[labels == 1]
            pi1 = len(g1) / n_samples if len(g1) > 0 else 0.5
            pi2 = 1.0 - pi1
            mu1 = centroids[0]
            mu2 = centroids[1]
            cov1 = np.cov(g1, rowvar=False) if len(g1) > 1 else np.cov(data, rowvar=False)
            cov2 = np.cov(g2, rowvar=False) if len(g2) > 1 else np.cov(data, rowvar=False)
        else:  # "50/50"
            data_sorted = data[data[:, 0].argsort()]
            mid = n_samples // 2
            mu1 = np.mean(data_sorted[:mid], axis=0); cov1 = np.cov(data_sorted[:mid], rowvar=False); pi1 = 0.5
            mu2 = np.mean(data_sorted[mid:], axis=0); cov2 = np.cov(data_sorted[mid:], rowvar=False); pi2 = 0.5

        reg_cov = 1e-6 * np.eye(2); cov1 += reg_cov; cov2 += reg_cov
        iteration_steps = []

        prev_log_likelihood = None
        tol = float(self.tol_biv_var.get())
        converged_iter = None

        for i in range(iters):
            try:
                rv1 = multivariate_normal(mean=mu1, cov=cov1); rv2 = multivariate_normal(mean=mu2, cov=cov2)
                pdf1 = rv1.pdf(data); pdf2 = rv2.pdf(data)
                num1 = pi1 * pdf1; num2 = pi2 * pdf2
                denom = num1 + num2; denom[denom == 0] = 1e-10

                current_log_likelihood = np.mean(np.log(denom))

                gamma1 = num1 / denom; gamma2 = num2 / denom
                
                N1 = np.sum(gamma1); N2 = np.sum(gamma2)
                pi1 = N1 / n_samples; pi2 = N2 / n_samples
                mu1 = np.sum(gamma1[:, np.newaxis] * data, axis=0) / N1
                mu2 = np.sum(gamma2[:, np.newaxis] * data, axis=0) / N2
                diff1 = data - mu1; diff2 = data - mu2
                cov1 = (gamma1[:, np.newaxis, np.newaxis] * diff1[:, :, np.newaxis] @ diff1[:, np.newaxis, :]).sum(axis=0) / N1
                cov2 = (gamma2[:, np.newaxis, np.newaxis] * diff2[:, :, np.newaxis] @ diff2[:, np.newaxis, :]).sum(axis=0) / N2
                cov1 += reg_cov; cov2 += reg_cov
                
                iteration_steps.append({"iter": i+1, "mu1": mu1, "cov1": cov1, "pi1": pi1, "mu2": mu2, "cov2": cov2, "pi2": pi2})
            
                if prev_log_likelihood is not None and abs(current_log_likelihood - prev_log_likelihood) < tol:
                    converged_iter = i + 1
                    break
                prev_log_likelihood = current_log_likelihood

            except: break

        if converged_iter:
            messagebox.showinfo("Optimización Alcanzada", f"El modelo bivariado alcanzó su punto máximo en la iteración {converged_iter} (de {iters} solicitadas).")    
        
        self.em_results = {"steps": iteration_steps, "data": data, "cols": (col_x, col_y)}
        self.em_history.append({"vars": f"{col_x} vs {col_y}", "steps": iteration_steps})
        
        self.btn_save.config(state="normal"); self.btn_final_mix.config(state="normal")
        self.btn_3d.config(state="normal"); self.chk_params.config(state="normal")
        self.btn_eq.config(state="normal"); self.btn_history.config(state="normal")
        self.btn_save_rec.config(state="normal")

        for i in range(len(iteration_steps)):
            iter_frame = tk.Frame(self.frame_chk, bg="#1a1a2e")
            iter_frame.pack(fill="x", pady=2)
            tk.Label(iter_frame, text=f"Iter {i+1}:", bg="#1a1a2e", fg="white", width=6).pack(side="left")
            var1 = tk.BooleanVar(); cb1 = tk.Checkbutton(iter_frame, text="N1", variable=var1, command=self.draw_plot, bg="#1a1a2e", fg="cyan", selectcolor="#2e2e5c"); cb1.pack(side="left")
            var2 = tk.BooleanVar(); cb2 = tk.Checkbutton(iter_frame, text="N2", variable=var2, command=self.draw_plot, bg="#1a1a2e", fg="magenta", selectcolor="#2e2e5c"); cb2.pack(side="left")
            varM = tk.BooleanVar(); cbM = tk.Checkbutton(iter_frame, text="Mezcla", variable=varM, command=self.draw_plot, bg="#1a1a2e", fg="yellow", selectcolor="#2e2e5c"); cbM.pack(side="left")
            self.em_iteration_vars.append((var1, var2, varM))

        self.draw_plot()


    def toggle_final_mixture(self):
        self.show_final_mixture = not self.show_final_mixture
        self.draw_plot()

    def draw_plot(self):
        if self.em_results is None: return
        data = self.em_results["data"]; steps = self.em_results["steps"]; col_x, col_y = self.em_results["cols"]
        
        self.ax.clear(); self.ax.set_facecolor('#2e2e5c')
        self.ax.scatter(data[:, 0], data[:, 1], c='#9a7fdd', alpha=0.3, s=15, label="Datos")
        
        x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
        y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
        pos = np.dstack((xx, yy))

        for i, (v1, v2, vM) in enumerate(self.em_iteration_vars):
            if v1.get() or v2.get() or vM.get():
                step = steps[i]
                rv1 = multivariate_normal(step['mu1'], step['cov1']); z1 = rv1.pdf(pos) * step['pi1']
                rv2 = multivariate_normal(step['mu2'], step['cov2']); z2 = rv2.pdf(pos) * step['pi2']
                if v1.get(): self.ax.contour(xx, yy, z1, colors='cyan', linestyles='dashed', linewidths=1, alpha=0.7)
                if v2.get(): self.ax.contour(xx, yy, z2, colors='magenta', linestyles='dashed', linewidths=1, alpha=0.7)
                if vM.get(): self.ax.contour(xx, yy, z1 + z2, colors='yellow', linestyles='dashed', linewidths=1, alpha=0.7)

        if self.show_final_mixture and steps:
            final = steps[-1]
            rv1f = multivariate_normal(final['mu1'], final['cov1']); z1f = rv1f.pdf(pos) * final['pi1']
            rv2f = multivariate_normal(final['mu2'], final['cov2']); z2f = rv2f.pdf(pos) * final['pi2']
            self.ax.contour(xx, yy, z1f, colors='cyan', linewidths=2, alpha=0.9)
            self.ax.contour(xx, yy, z2f, colors='magenta', linewidths=2, alpha=0.9)
            self.ax.contour(xx, yy, z1f + z2f, colors='gold', linewidths=2, alpha=1.0)
            
            if self.show_final_params_var.get():
                s1 = np.sqrt(np.diag(final['cov1'])); s2 = np.sqrt(np.diag(final['cov2']))
                txt1 = f"N1 (Cian)\nπ={final['pi1']:.5f}\nμ=({final['mu1'][0]:.5f}, {final['mu1'][1]:.5f})\nσ=({s1[0]:.5f}, {s1[1]:.5f})"
                self.ax.text(final['mu1'][0], final['mu1'][1], txt1, color="cyan", fontsize=8, bbox=dict(facecolor='black', alpha=0.7, edgecolor='cyan'))
                txt2 = f"N2 (Magenta)\nπ={final['pi2']:.5f}\nμ=({final['mu2'][0]:.5f}, {final['mu2'][1]:.5f})\nσ=({s2[0]:.5f}, {s2[1]:.5f})"
                self.ax.text(final['mu2'][0], final['mu2'][1], txt2, color="magenta", fontsize=8, bbox=dict(facecolor='black', alpha=0.7, edgecolor='magenta'))

        num_iters = len(steps)
        vars_lbl = extract_vars_label(self.loaded_filename)
        init_lbl = self.init_biv_var.get()
        self.ax.set_title(f"Análisis EM bivariada: {col_x} vs {col_y} {num_iters} iteraciones{vars_lbl} - {init_lbl}", color="white")
        self.ax.set_xlabel(col_x, color="white"); self.ax.set_ylabel(col_y, color="white")
        self.canvas.draw()

    def open_3d_window(self):
        if self.em_results is None: return
        self.window.withdraw()
        BivariateEM3DWindow(self.root, self.window, self.em_results)

    def save_plot(self):
        if self.em_results is None or not self.em_results['steps']: return
        try:
            os.makedirs(GALLERY_BIV_DIR, exist_ok=True)
            real_iters = len(self.em_results['steps'])
            tol = self.tol_biv_var.get()
            col1 = self.em_results['cols'][0]
            col2 = self.em_results['cols'][1]

            match_vars = re.search(r"(\d+)\s*Var", self.loaded_filename, re.IGNORECASE)
            vars_tag = f"_{match_vars.group(1)}Var" if match_vars else ""
            clean_init = self.init_biv_var.get().replace("/", "-").lower()
            
            base_name = f"EM_2D_Bivariada{vars_tag}_{col1}_{col2}_Iter{real_iters}_{tol}_{clean_init}"
            filename = f"{base_name}.png"
            save_path = os.path.join(GALLERY_BIV_DIR, filename)

            version = 1
            while os.path.exists(save_path):
                filename = f"{base_name}_V{version}.png"
                save_path = os.path.join(GALLERY_BIV_DIR, filename)
                version += 1

            self.fig.savefig(save_path, facecolor=self.fig.get_facecolor(), dpi=150, bbox_inches='tight')
            messagebox.showinfo("Guardado", f"Guardado en Bivariadas:\n{filename}")
        except Exception as e: messagebox.showerror("Error", str(e))

    def show_equations_window(self):
        if self.em_results is None:
            messagebox.showwarning("Aviso", "Ejecute el algoritmo primero.")
            return

        win = tk.Toplevel(self.window)
        win.title("Ecuaciones por Iteración")
        win.geometry("900x600")
        win.configure(bg="#1a1a2e")
        
        tk.Label(win, text="Evolución de la Mezcla de Normales Bivariadas", 
                 font=("Helvetica", 16, "bold"), bg="#1a1a2e", fg="white").pack(pady=(20, 10))
        
        tk.Label(win, text="f(x) = π₁·N(x | μ₁, Σ₁) + π₂·N(x | μ₂, Σ₂)", 
                 font=("Consolas", 14), bg="#1a1a2e", fg="#d1c4e9").pack(pady=(0, 20))

        container = tk.Frame(win, bg="#1a1a2e")
        container.pack(fill="both", expand=True, padx=20, pady=10)
        
        canvas, scrollable_frame = create_styled_scrollable_frame(container, bg_color="#1a1a2e")

        canvas.bind("<Configure>", lambda e: canvas.itemconfig("all", width=e.width))
        
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        win.bind("<Destroy>", lambda e: canvas.unbind_all("<MouseWheel>")) 

        steps = self.em_results["steps"]

        for i, step in enumerate(steps):
            card = tk.Frame(scrollable_frame, bg="#2e2e5c", pady=10, padx=10)
            card.pack(fill="x", pady=5, padx=5)
            
            tk.Label(card, text=f"Iteración {i+1}", font=("Helvetica", 12, "bold"), bg="#2e2e5c", fg="white").pack()
            
            pi1, mu1 = step['pi1'], step['mu1']
            pi2, mu2 = step['pi2'], step['mu2']
            def vec_str(v): return f"[{v[0]:.2f}, {v[1]:.2f}]"
            
            eq_frame = tk.Frame(card, bg="#2e2e5c")
            eq_frame.pack(pady=5)
            
            tk.Label(eq_frame, text=f"{pi1:.3f}", fg="cyan", bg="#2e2e5c", font=("Consolas", 11, "bold")).pack(side="left")
            tk.Label(eq_frame, text=f"·N(x; {vec_str(mu1)}, Σ₁)  ", fg="#d1c4e9", bg="#2e2e5c", font=("Consolas", 11)).pack(side="left")
            tk.Label(eq_frame, text="+  ", fg="white", bg="#2e2e5c", font=("Consolas", 11)).pack(side="left")
            tk.Label(eq_frame, text=f"{pi2:.3f}", fg="magenta", bg="#2e2e5c", font=("Consolas", 11, "bold")).pack(side="left")
            tk.Label(eq_frame, text=f"·N(x; {vec_str(mu2)}, Σ₂)", fg="#d1c4e9", bg="#2e2e5c", font=("Consolas", 11)).pack(side="left")

    def show_history_window(self):
        win = tk.Toplevel(self.window); win.title("Historial"); win.geometry("600x500"); win.configure(bg="#1a1a2e")
        txt = create_styled_text(win, bg_color="#1a1a2e", fg_color="#00ff00", font_spec=("Consolas", 10))
        for i, h in enumerate(self.em_history): txt.insert(tk.END, f"Ejecución {i+1}: {h['vars']} ({len(h['steps'])} pasos)\n")
        txt.config(state="disabled")

    def save_current_record(self):
        if not self.em_results or not self.em_results["steps"]: return
        final = self.em_results["steps"][-1]
        iters = len(self.em_results["steps"])
        tol = self.tol_biv_var.get()
        init_m = self.init_biv_var.get()
        col_x, col_y = self.em_results["cols"]
        s1 = np.sqrt(np.diag(final["cov1"]))
        s2 = np.sqrt(np.diag(final["cov2"]))
        src = self.loaded_filename if self.loaded_filename else "sin_archivo"
        short_name = build_short_name(src, f"{col_x}_{col_y}", iters, tol, init_m, "biv")

        record = {
            "short_name": short_name,
            "type": "biv",
            "source_file": src,
            "cols": [col_x, col_y],
            "iterations": iters,
            "tolerance": tol,
            "init_method": init_m,
            "pi1": float(final["pi1"]), "mu1_x": float(final["mu1"][0]), "mu1_y": float(final["mu1"][1]),
            "sigma1_x": float(s1[0]), "sigma1_y": float(s1[1]), "cov1_xy": float(final["cov1"][0][1]),
            "pi2": float(final["pi2"]), "mu2_x": float(final["mu2"][0]), "mu2_y": float(final["mu2"][1]),
            "sigma2_x": float(s2[0]), "sigma2_y": float(s2[1]), "cov2_xy": float(final["cov2"][0][1])
        }

        saved_as = save_new_record(record)
        messagebox.showinfo("Registro Guardado", f"Parámetros guardados como:\n{saved_as}")

    def open_saved_records(self):
        self.window.withdraw()
        SavedRecordsWindow(self.root, self.window)


# --- CLASE: Ventana 3D ---
class BivariateEM3DWindow:
    def __init__(self, root, parent_window, em_results):
        self.root = root
        self.parent_window = parent_window
        self.em_results = em_results
        
        self.window = tk.Toplevel(root)
        self.window.title("Vista 3D - Algoritmo EM")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)

        self.iteration_vars_3d = []

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=10, pady=10)
        main_container.pack(fill="both", expand=True)

        left_panel = tk.Frame(main_container, bg="#2e2e5c", padx=10, pady=10, width=300)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)

        tk.Label(left_panel, text="Vista 3D Iteraciones", font=("Helvetica", 16, "bold"), bg="#2e2e5c", fg="white").pack(pady=(5, 20))

        chk_container = tk.Frame(left_panel, bg="#1a1a2e")
        chk_container.pack(fill="both", expand=True, pady=(0, 20))
        
        self.canvas, self.scrollable_frame = create_styled_scrollable_frame(chk_container, bg_color="#1a1a2e")
        
        def _on_mousewheel(event):
            self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        self.canvas.bind("<Enter>", lambda _: self.canvas.bind_all("<MouseWheel>", _on_mousewheel))
        self.canvas.bind("<Leave>", lambda _: self.canvas.unbind_all("<MouseWheel>"))

        steps = self.em_results["steps"]
        for i in range(len(steps)):
            row = tk.Frame(self.scrollable_frame, bg="#1a1a2e")
            row.pack(fill="x", pady=2, padx=5)
            
            lbl = tk.Label(row, text=f"Iter {i+1}:", fg="white", bg="#1a1a2e", width=6)
            lbl.pack(side="left")
            
            var = tk.BooleanVar()
            chk = tk.Checkbutton(row, text="Ver Superficie", variable=var, command=self.draw_3d, bg="#1a1a2e", fg="cyan", selectcolor="#2e2e5c", anchor="w")
            chk.pack(side="left", fill="x", expand=True)
            self.iteration_vars_3d.append(var)

        tk.Button(left_panel, text="Regresar a Bivariada", command=self.go_back, 
                  bg="#dc3545", fg="white", font=("Helvetica", 10, "bold"), relief="flat").pack(side="bottom", fill="x")

        plot_frame = tk.Frame(main_container, bg="#1a1a2e")
        plot_frame.pack(side="right", fill="both", expand=True)

        self.fig = plt.Figure(figsize=(8, 6), dpi=100)
        self.fig.patch.set_facecolor('#1a1a2e')
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('#1a1a2e')
        
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=plot_frame)
        widget_3d = self.canvas_plot.get_tk_widget()
        widget_3d.configure(bg='#1a1a2e', highlightthickness=0, bd=0)
        widget_3d.pack(fill="both", expand=True, padx=(0, 2))
        
        self.draw_3d()

    def go_back(self):
        self.window.destroy()
        self.parent_window.deiconify()

    def draw_3d(self):
        self.ax.clear()
        self.ax.set_facecolor('#1a1a2e')
        
        data = self.em_results["data"]
        col_x, col_y = self.em_results["cols"]
        self.ax.scatter(data[:, 0], data[:, 1], 0, c='#9a7fdd', alpha=0.2, s=10)
        
        x_min, x_max = data[:, 0].min(), data[:, 0].max()
        y_min, y_max = data[:, 1].min(), data[:, 1].max()
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 60), np.linspace(y_min, y_max, 60))
        pos = np.dstack((xx, yy))

        steps = self.em_results["steps"]
        
        for i, var in enumerate(self.iteration_vars_3d):
            if var.get():
                step = steps[i]
                rv1 = multivariate_normal(step['mu1'], step['cov1'])
                rv2 = multivariate_normal(step['mu2'], step['cov2'])
                z = (rv1.pdf(pos) * step['pi1']) + (rv2.pdf(pos) * step['pi2'])
                self.ax.plot_surface(xx, yy, z, cmap='viridis', alpha=0.5, rstride=2, cstride=2, edgecolor='none')

        self.ax.set_xlabel(col_x, color="white"); self.ax.set_ylabel(col_y, color="white"); self.ax.set_zlabel("Densidad", color="white")
        self.ax.tick_params(colors='white')
        self.canvas_plot.draw()


# --- CLASE: Clasificador Bivariado ---
class BivariateDiagnosisWindow:
    def __init__(self, root, main_menu):
        self.root = root
        self.main_menu = main_menu
        self.window = tk.Toplevel(root)
        self.window.title("Clasificador bivariado (Diagnóstico)")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)
        
        self.df = None
        self.loaded_base_filename = ""
        self.var_x = tk.StringVar(value="Seleccionar")
        self.var_y = tk.StringVar(value="Seleccionar")

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=20, pady=20)
        main_container.pack(fill="both", expand=True)

        tk.Label(main_container, text="Clasificador bivariado (2 Variables independientes)", 
                 font=("Helvetica", 22, "bold"), bg="#1a1a2e", fg="white").pack(pady=(0, 20))

        param_frame = tk.LabelFrame(main_container, text="Configuración de clases (Normal bivariada)", 
                                    bg="#2e2e5c", fg="white", font=("Helvetica", 12, "bold"), padx=10, pady=10)
        param_frame.pack(fill="x", pady=(0, 20))

        self.selected_iters = ""
        self.selected_param_vars = ""
        self.selected_init_method = ""
        self.selected_tol = ""

        biv_records = [r for r in load_saved_records() if r.get("type") == "biv"]
        rec_names = [r["short_name"] for r in biv_records] if biv_records else ["Sin registros guardados"]

        sel_biv_frame = tk.Frame(param_frame, bg="#2e2e5c")
        sel_biv_frame.pack(fill="x", pady=(0, 8))

        self.threshold_biv_var = tk.DoubleVar(value=0.50)
        self.lbl_thresh_biv = tk.Label(sel_biv_frame, text="0.50", bg="#2e2e5c", fg="cyan", font=("Consolas", 11, "bold"), width=5)
        self.lbl_thresh_biv.pack(side="right")

        def on_biv_thresh_slide(val):
            self.lbl_thresh_biv.config(text=f"{float(val):.2f}")
            if self.tree_right.get_children():
                self.run_classification(silent=True)

        thresh_biv_slider = tk.Scale(
            sel_biv_frame, from_=0.10, to=0.90, resolution=0.01, orient="horizontal",
            variable=self.threshold_biv_var, command=on_biv_thresh_slide,
            bg="#2e2e5c", fg="white", troughcolor="#1a1a2e", activebackground="#9a7fdd",
            highlightthickness=0, showvalue=False, length=200
        )
        thresh_biv_slider.pack(side="right", padx=10)
        tk.Label(sel_biv_frame, text="Umbral P(M):", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="right")

        
        tk.Label(sel_biv_frame, text="Cargar parámetros guardados:", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left")
        self.preset_biv_var = tk.StringVar(value="Seleccionar registro...")
        preset_biv_menu = OptionMenu(sel_biv_frame, self.preset_biv_var, *rec_names, command=self.apply_saved_preset)
        preset_biv_menu.config(bg="#1a1a2e", fg="white", highlightthickness=0, width=45)
        preset_biv_menu.pack(side="left", padx=10)


        headers_frame = tk.Frame(param_frame, bg="#2e2e5c")
        headers_frame.pack(fill="x")
        tk.Label(headers_frame, text="Clase", width=10, bg="#2e2e5c", fg="white", font=("Helvetica", 10, "bold")).pack(side="left")
        labels = ["Peso (π)", "Media X (μ1)", "Media Y (μ2)", "Desv.Std X (σ1)", "Desv.Std Y (σ2)", "Cov XY (σxy)"]
        for l in labels:
            tk.Label(headers_frame, text=l, width=15, bg="#2e2e5c", fg="#d1c4e9").pack(side="left", padx=2)

        def create_row(parent, name, color, defaults):
            row = tk.Frame(parent, bg="#2e2e5c")
            row.pack(fill="x", pady=5)
            tk.Label(row, text=name, width=15, bg="#2e2e5c", fg=color, font=("Helvetica", 11, "bold"), anchor="w").pack(side="left")
            entries = []
            for val in defaults:
                e = tk.Entry(row, width=15, bg="#1a1a2e", fg="white", insertbackground="white", justify="center")
                e.insert(0, str(val))
                e.pack(side="left", padx=2)
                entries.append(e)
            return entries

        self.ents_n1 = create_row(param_frame, "N1 (Benigno)", "cyan", [0, 0, 0, 0, 0, 0])
        self.ents_n2 = create_row(param_frame, "N2 (Maligno)", "magenta", [0, 0, 0, 0, 0, 0])


        ctrl_frame = tk.Frame(main_container, bg="#1a1a2e")
        ctrl_frame.pack(fill="x", pady=(0, 10))

        btn_style = {"font": ("Helvetica", 11, "bold"), "relief": "flat", "width": 18}

        tk.Button(ctrl_frame, text="1. Cargar archivo", command=self.load_file, bg="#007bff", fg="white", **btn_style).pack(side="left", padx=(0, 10))

        tk.Label(ctrl_frame, text="Variable X:", bg="#1a1a2e", fg="white").pack(side="left")
        self.menu_x = OptionMenu(ctrl_frame, self.var_x, "")
        self.menu_x.config(bg="#2e2e5c", fg="white", width=12, highlightthickness=0)
        self.menu_x.pack(side="left", padx=(5, 15))

        tk.Label(ctrl_frame, text="Variable Y:", bg="#1a1a2e", fg="white").pack(side="left")
        self.menu_y = OptionMenu(ctrl_frame, self.var_y, "")
        self.menu_y.config(bg="#2e2e5c", fg="white", width=12, highlightthickness=0)
        self.menu_y.pack(side="left", padx=5)

        self.btn_run = tk.Button(ctrl_frame, text="2. Localizar", command=self.run_classification, bg="#28a745", fg="white", state="disabled", **btn_style)
        self.btn_run.pack(side="left", padx=20)

        self.btn_download = tk.Button(ctrl_frame, text="Descargar Excel", command=self.download_excel, bg="#ff9800", fg="white", state="disabled", **btn_style)
        self.btn_download.pack(side="left", padx=5)

        tk.Button(ctrl_frame, text="Regresar", command=self.go_back, bg="#6c757d", fg="white", **btn_style).pack(side="right")

        split_frame = tk.Frame(main_container, bg="#1a1a2e")
        split_frame.pack(fill="both", expand=True)

        left_result = tk.LabelFrame(split_frame, text="Ubicación Cartesiana (Valores X, Y y Densidad)", bg="#1a1a2e", fg="white", font=("Helvetica", 11), padx=5, pady=5)
        left_result.pack(side="left", fill="both", expand=True, padx=(0, 5))

        cols_left = ("Indice", "Valor X", "Valor Y", "Densidad (Max)")
        self.tree_left = create_styled_treeview(left_result, cols_left, [60, 85, 85, 115], stretch=True)

        plot_frame = tk.LabelFrame(split_frame, text="Visualización", bg="#1a1a2e", fg="white")
        plot_frame.pack(side="left", fill="both", expand=True, padx=5)
        
        self.fig = plt.Figure(figsize=(3, 3), dpi=100)
        self.fig.patch.set_facecolor('#1a1a2e')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#2e2e5c')
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().configure(highlightthickness=0, bd=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        right_result = tk.LabelFrame(split_frame, text="Diagnóstico Final", bg="#1a1a2e", fg="white", font=("Helvetica", 11), padx=5, pady=5)
        right_result.pack(side="right", fill="both", expand=True, padx=(5, 0))

        cols_right = ("Indice", "Valor X", "Valor Y", "Diagnóstico", "Clase")
        self.tree_right = create_styled_treeview(right_result, cols_right, [60, 80, 80, 85, 120], stretch=True)

        self.tree_right.tag_configure("benign", foreground="cyan")
        self.tree_right.tag_configure("malignant", foreground="magenta")


    def go_back(self):
        self.window.destroy()
        self.main_menu.deiconify()

    def load_file(self):
        kwargs = {"filetypes": (("Excel/CSV", "*.xlsx *.csv"), ("All files", "*.*"))}
        if os.path.exists("ArchivosPC"):
            kwargs["initialdir"] = "ArchivosPC"

        filepath = filedialog.askopenfilename(**kwargs)
        if not filepath: return
        try:
            self.loaded_base_filename = os.path.splitext(os.path.basename(filepath))[0]
            if filepath.endswith('.csv'): self.df = pd.read_csv(filepath)
            else: self.df = pd.read_excel(filepath)
            
            nums = self.df.select_dtypes(include=np.number).columns.tolist()
            m_x = self.menu_x["menu"]; m_x.delete(0, "end")
            m_y = self.menu_y["menu"]; m_y.delete(0, "end")
            
            for c in nums:
                m_x.add_command(label=c, command=lambda v=c: self.var_x.set(v))
                m_y.add_command(label=c, command=lambda v=c: self.var_y.set(v))
            
            pc_cols = [c for c in nums if "PC" in c or "Component" in c]
            if len(pc_cols) >= 2:
                self.var_x.set(pc_cols[0])
                self.var_y.set(pc_cols[1])
            elif len(nums) >= 2:
                self.var_x.set(nums[0])
                self.var_y.set(nums[1])
                
            self.btn_run.config(state="normal")
            self.btn_download.config(state="disabled")
            messagebox.showinfo("Carga Exitosa", f"Archivo cargado: {len(self.df)} filas")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def run_classification(self, silent=False):
        col_x = self.var_x.get()
        col_y = self.var_y.get()
        
        if col_x == "Seleccionar" or col_y == "Seleccionar" or col_x == col_y:
            messagebox.showwarning("Error", "Seleccione dos variables distintas (X y Y).")
            return

        try:
            X_val = self.df[col_x].values
            Y_val = self.df[col_y].values
            umbral = self.threshold_biv_var.get()
            
            pi1 = float(self.ents_n1[0].get())
            mu1 = [float(self.ents_n1[1].get()), float(self.ents_n1[2].get())]
            cov1_xy = float(self.ents_n1[5].get())
            cov1 = [[float(self.ents_n1[3].get())**2, cov1_xy], [cov1_xy, float(self.ents_n1[4].get())**2]]
            
            pi2 = float(self.ents_n2[0].get())
            mu2 = [float(self.ents_n2[1].get()), float(self.ents_n2[2].get())]
            cov2_xy = float(self.ents_n2[5].get())
            cov2 = [[float(self.ents_n2[3].get())**2, cov2_xy], [cov2_xy, float(self.ents_n2[4].get())**2]]

            rv1 = multivariate_normal(mu1, cov1)
            rv2 = multivariate_normal(mu2, cov2)

            for item in self.tree_left.get_children(): self.tree_left.delete(item)
            for item in self.tree_right.get_children(): self.tree_right.delete(item)
            self.ax.clear()

            colors = []
            for i in range(len(X_val)):
                x, y = X_val[i], Y_val[i]
                prob1 = rv1.pdf([x, y]) * pi1
                prob2 = rv2.pdf([x, y]) * pi2
                
                max_dens = max(prob1, prob2)
                total_prob = prob1 + prob2
                post_m = (prob2 / total_prob) if total_prob > 0 else 0.0
                
                if post_m >= umbral:
                    diag = "M"
                    clase = "Maligno (Lila)"
                    tag = "malignant"
                    c = "magenta"
                else:
                    diag = "B"
                    clase = "Benigno (Cian)"
                    tag = "benign"
                    c = "cyan"
                
                self.tree_left.insert("", "end", values=(i+1, round(x,3), round(y,3), f"{max_dens:.4f}"))
                self.tree_right.insert("", "end", values=(i+1, round(x,3), round(y,3), diag, clase), tags=(tag,))
                colors.append(c)

            self.ax.scatter(X_val, Y_val, c=colors, s=20, edgecolors='white', linewidth=0.5, alpha=0.7)
            
            x_min, x_max = X_val.min()-1, X_val.max()+1
            y_min, y_max = Y_val.min()-1, Y_val.max()+1
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
            pos = np.dstack((xx, yy))
            
            self.ax.contour(xx, yy, rv1.pdf(pos), colors='cyan', alpha=0.5, levels=4)
            self.ax.contour(xx, yy, rv2.pdf(pos), colors='magenta', alpha=0.5, levels=4)

            self.ax.set_xlabel(col_x, color="white", fontsize=8)
            self.ax.set_ylabel(col_y, color="white", fontsize=8)
            self.ax.set_title(f"Clasificación Bivariada (Umbral P(M) ≥ {umbral:.2f})", color="white", fontsize=10)
            self.ax.tick_params(colors="white", labelsize=7)
            self.canvas.draw()
            
            self.btn_download.config(state="normal")
            if not silent:
                messagebox.showinfo("Completado", f"Clasificación finalizada (Umbral P(M) ≥ {umbral:.2f}).")

        except Exception as e:
            messagebox.showerror("Error Numérico", f"Revise que los datos y parámetros sean numéricos.\n{e}")


    def download_excel(self):
        if not self.tree_right.get_children(): return
        try:
            data_diag = [self.tree_right.item(item)['values'] for item in self.tree_right.get_children()]
            df_diag = pd.DataFrame(data_diag, columns=["Indice", "Valor X", "Valor Y", "Diagnóstico", "Clase"])

            data_loc = [self.tree_left.item(item)['values'] for item in self.tree_left.get_children()]
            df_loc = pd.DataFrame(data_loc, columns=["Indice", "Valor X", "Valor Y", "Densidad (Max)"])

            def clean(s): return "".join(c for c in s.replace(" ", "_") if c.isalnum() or c in ('_', '-'))
            
            os.makedirs(DIAG_BIV_DIR, exist_ok=True)
            iter_tag = f"_Iter{self.selected_iters}{self.selected_param_vars}" if self.selected_iters else ""
            umb_tag = f"_umb{self.threshold_biv_var.get():.2f}"
            base_name = f"{clean(self.loaded_base_filename)}_Biv{iter_tag}{self.selected_init_method}{umb_tag}{self.selected_tol}"


            filename = f"{base_name}.xlsx"
            save_path = os.path.join(DIAG_BIV_DIR, filename)
            
            count = 1
            while os.path.exists(save_path):
                save_path = os.path.join(DIAG_BIV_DIR, f"{base_name}_V{count}.xlsx")
                count += 1

            with pd.ExcelWriter(save_path) as writer:
                df_diag.to_excel(writer, sheet_name="Diagnostico Final", index=False)
                df_loc.to_excel(writer, sheet_name="Ubicación Cartesiana", index=False)
            
            messagebox.showinfo("Guardado", f"Archivo guardado en 'diagnostico/Bivariados':\n{os.path.basename(save_path)}")


        except Exception as e:
            messagebox.showerror("Error al guardar", f"No se pudo guardar el archivo:\n{e}")


    def apply_saved_preset(self, selected_name):
        for r in load_saved_records():
            if r["short_name"] == selected_name and r.get("type") == "biv":
                self.selected_iters = str(r["iterations"])

                raw_init = r.get("init_method", "")
                self.selected_init_method = f"_{raw_init.replace('/', '-').lower()}" if raw_init else ""
                
                raw_tol = r.get("tolerance", "")
                self.selected_tol = f"_tol{raw_tol}" if raw_tol else ""
                
                match_vars = re.search(r"(\d+)\s*Var(?:iables)?(_Fisher|_Var)?", r.get("source_file", ""), re.IGNORECASE)
                if match_vars:
                    crit_part = match_vars.group(2) if match_vars.group(2) else ""
                    self.selected_param_vars = f"({match_vars.group(1)}var{crit_part})"
                else:
                    self.selected_param_vars = ""
                
                vals_n1 = [r["pi1"], r["mu1_x"], r["mu1_y"], r["sigma1_x"], r["sigma1_y"], r.get("cov1_xy", 0.0)]
                vals_n2 = [r["pi2"], r["mu2_x"], r["mu2_y"], r["sigma2_x"], r["sigma2_y"], r.get("cov2_xy", 0.0)]
                for entry, val in zip(self.ents_n1, vals_n1):
                    entry.delete(0, tk.END)
                    entry.insert(0, f"{val:.8f}")
                for entry, val in zip(self.ents_n2, vals_n2):
                    entry.delete(0, tk.END)
                    entry.insert(0, f"{val:.8f}")
                break

# --- CLASE: Ventana EM Multivariado (N Variables) ---
class MultivariateEMWindow:
    def __init__(self, root, parent_window, df=None, loaded_filename=""):
        self.root = root
        self.parent_window = parent_window
        self.df = df
        self.loaded_filename = loaded_filename

        self.em_results = None
        self.em_history = []
        self.em_iteration_vars = []
        self.col_vars = {}
        self.show_final_mixture = False
        self.show_final_params_var = tk.BooleanVar(value=True)

        self.window = tk.Toplevel(root)
        self.window.title("Algoritmo EM Multivariado (N Variables)")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)

        self.num_iterations = tk.StringVar(value="100")
        self.tol_var = tk.StringVar(value="1e-6")
        self.init_var = tk.StringVar(value="K-Means")
        self.cov_type_var = tk.StringVar(value="Diagonal")

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=10, pady=10)
        main_container.pack(fill="both", expand=True)

        # Panel Izquierdo
        left_panel = tk.Frame(main_container, bg="#2e2e5c", padx=8, pady=8, width=360)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)

        tk.Label(left_panel, text="EM Multivariado (N Variables)", font=("Helvetica", 14, "bold"), bg="#2e2e5c", fg="white").pack(pady=(5, 6))

        # Selección múltiple de variables (compacta a 3 filas visibles con scroll)
        tk.Label(left_panel, text="Seleccione 3 o más variables:", font=("Helvetica", 9, "bold"), bg="#2e2e5c", fg="cyan", anchor="w").pack(fill="x")
        vars_box = tk.Frame(left_panel, bg="#1a1a2e", height=78)
        vars_box.pack(fill="x", pady=(2, 5))
        vars_box.pack_propagate(False)
        self.canvas_vars, self.vars_scroll_frame = create_styled_scrollable_frame(vars_box, bg_color="#1a1a2e")

        def _on_vars_wheel(event):
            self.canvas_vars.yview_scroll(int(-1*(event.delta/120)), "units")
        self.canvas_vars.bind("<Enter>", lambda _: self.canvas_vars.bind_all("<MouseWheel>", _on_vars_wheel))
        self.canvas_vars.bind("<Leave>", lambda _: self.canvas_vars.unbind_all("<MouseWheel>"))

        # Inicialización
        init_row = tk.Frame(left_panel, bg="#2e2e5c")
        init_row.pack(fill="x", pady=3)
        tk.Label(init_row, text="Inicio:", bg="#2e2e5c", fg="white").pack(side="left")
        m_init = OptionMenu(init_row, self.init_var, "50/50", "63/37", "K-Means")
        m_init.config(bg="#1a1a2e", fg="#FFD700", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=7)
        m_init["menu"].config(bg="#1a1a2e", fg="white")
        m_init.pack(side="left", padx=(4, 8))

        tk.Label(init_row, text="Cov:", bg="#2e2e5c", fg="white").pack(side="left")
        m_cov = OptionMenu(init_row, self.cov_type_var, "Diagonal", "Completa")
        m_cov.config(bg="#1a1a2e", fg="cyan", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=8)
        m_cov["menu"].config(bg="#1a1a2e", fg="white")
        m_cov.pack(side="left", padx=4)

        # Iteraciones y Tolerancia
        iter_row = tk.Frame(left_panel, bg="#2e2e5c")
        iter_row.pack(fill="x", pady=3)
        tk.Label(iter_row, text="Iteraciones:", bg="#2e2e5c", fg="white").pack(side="left")
        tk.Entry(iter_row, textvariable=self.num_iterations, width=5, bg="#1a1a2e", fg="white", insertbackground="white").pack(side="left", padx=(5, 10))
        tk.Label(iter_row, text="Tol:", bg="#2e2e5c", fg="white").pack(side="left")
        m_tol = OptionMenu(iter_row, self.tol_var, "1e-4", "1e-6", "1e-8")
        m_tol.config(bg="#1a1a2e", fg="cyan", activebackground="#9a7fdd", relief="flat", highlightthickness=0, width=5)
        m_tol["menu"].config(bg="#1a1a2e", fg="white")
        m_tol.pack(side="left", padx=5)

        # Botones Ejecutar y Guardar Gráfica
        btns_row = tk.Frame(left_panel, bg="#2e2e5c")
        btns_row.pack(fill="x", pady=4)
        self.btn_run = tk.Button(btns_row, text="3. Ejecutar EM", command=self.run_multivariate_em, bg="#4CAF50", fg="white", font=("Helvetica", 9, "bold"), relief="flat")
        self.btn_run.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.btn_save = tk.Button(btns_row, text="4. Guardar Gráfica", command=self.save_plot, bg="#ff9800", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_save.pack(side="right", fill="x", expand=True, padx=(2, 0))

        # Botones Guardar Registro y Registros Guardados
        rec_row = tk.Frame(left_panel, bg="#2e2e5c")
        rec_row.pack(fill="x", pady=4)
        self.btn_save_rec = tk.Button(rec_row, text="Guardar Registro", command=self.save_current_record, bg="#00bcd4", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_save_rec.pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(rec_row, text="Registros Guardados", command=self.open_saved_records, bg="#3f51b5", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="right", fill="x", expand=True, padx=(2, 0))

        # Botones Ver Historial y Limpiar Historial
        hist_frame = tk.Frame(left_panel, bg="#2e2e5c")
        hist_frame.pack(fill="x", pady=4)
        self.btn_history = tk.Button(hist_frame, text="Ver Historial", command=self.show_history_window, bg="#6c757d", fg="white", relief="flat", state="disabled", font=("Helvetica", 9))
        self.btn_history.pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(hist_frame, text="Limpiar Historial", command=self.clear_history, bg="#f44336", fg="white", relief="flat", font=("Helvetica", 9)).pack(side="right", fill="x", expand=True, padx=(2, 0))

        # Botones Mezcla Final y Vista 3D
        mix_3d_frame = tk.Frame(left_panel, bg="#2e2e5c")
        mix_3d_frame.pack(fill="x", pady=(4, 2))
        self.btn_final_mix = tk.Button(mix_3d_frame, text="Mezcla Final", command=self.toggle_final_mixture, bg="#9a7fdd", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_final_mix.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.btn_3d = tk.Button(mix_3d_frame, text="Vista 3D", command=self.open_3d_window, bg="#00bcd4", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_3d.pack(side="right", fill="x", expand=True, padx=(2, 0))

        # Checkbox Parámetros Finales
        self.chk_params = tk.Checkbutton(left_panel, text="Mostrar Parámetros Finales", variable=self.show_final_params_var, command=self.draw_plot, bg="#2e2e5c", fg="white", selectcolor="#1a1a2e", anchor="w", state="disabled")
        self.chk_params.pack(fill="x")

        # Botón Ver Ecuaciones
        self.btn_eq = tk.Button(left_panel, text="Ver Ecuaciones", command=self.show_equations_window, bg="#ff9800", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state="disabled")
        self.btn_eq.pack(fill="x", pady=4)

        # Botones Inferiores: Limpiar y Regresar
        bottom_btns_frame = tk.Frame(left_panel, bg="#2e2e5c")
        bottom_btns_frame.pack(fill="x", pady=(6, 2), side="bottom")
        tk.Button(bottom_btns_frame, text="Limpiar", command=self.clear_all, bg="#f44336", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(bottom_btns_frame, text="Regresar", command=self.go_back, bg="#6c757d", fg="white", font=("Helvetica", 9, "bold"), relief="flat").pack(side="right", fill="x", expand=True, padx=(2, 0))

        # Superponer Iteraciones
        tk.Label(left_panel, text="Superponer Iteraciones:", font=("Helvetica", 10), bg="#2e2e5c", fg="white", anchor="w").pack(fill="x", pady=(4, 0))
        checklist_container = tk.Frame(left_panel, bg="#1a1a2e")
        checklist_container.pack(fill="both", expand=True, pady=4)
        self.canvas_chk, self.frame_chk = create_styled_scrollable_frame(checklist_container, bg_color="#1a1a2e")

        def _on_iter_wheel(event):
            self.canvas_chk.yview_scroll(int(-1*(event.delta/120)), "units")
        self.canvas_chk.bind("<Enter>", lambda _: self.canvas_chk.bind_all("<MouseWheel>", _on_iter_wheel))
        self.canvas_chk.bind("<Leave>", lambda _: self.canvas_chk.unbind_all("<MouseWheel>"))

        # Panel Derecho (Proyección 2D)
        plot_frame = tk.Frame(main_container, bg="#1a1a2e")
        plot_frame.pack(side="right", fill="both", expand=True)

        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.fig.patch.set_facecolor('#1a1a2e')
        self.ax.set_facecolor('#2e2e5c')
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg='#1a1a2e', highlightthickness=0, bd=0)
        widget.pack(fill="both", expand=True, padx=(0, 2))

        if self.df is not None:
            self.populate_checkboxes()

    def populate_checkboxes(self):
        numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        for idx, col in enumerate(numeric_cols):
            default_on = ("PC" in col and idx < 4)
            var = tk.BooleanVar(value=default_on)
            self.col_vars[col] = var
            tk.Checkbutton(
                self.vars_scroll_frame, text=col, variable=var,
                bg="#1a1a2e", fg="white", selectcolor="#2e2e5c",
                activebackground="#1a1a2e", activeforeground="cyan", anchor="w"
            ).pack(fill="x", padx=5, pady=1)

    def clear_all(self):
        self.em_results = None
        self.show_final_mixture = False
        self.ax.clear()
        self.ax.set_facecolor('#2e2e5c')
        self.canvas.draw()
        for widget in self.frame_chk.winfo_children():
            widget.destroy()
        self.em_iteration_vars = []
        self.btn_save.config(state="disabled")
        self.btn_final_mix.config(state="disabled")
        self.btn_3d.config(state="disabled")
        self.chk_params.config(state="disabled")
        self.btn_eq.config(state="disabled")
        self.btn_save_rec.config(state="disabled")

    def clear_history(self):
        self.em_history = []
        self.btn_history.config(state="disabled")
        messagebox.showinfo("Historial", "Historial borrado.")

    def run_multivariate_em(self):
        selected_cols = [c for c, v in self.col_vars.items() if v.get()]
        if len(selected_cols) < 2:
            messagebox.showwarning("Variables insuficientes", "Seleccione al menos 2 variables (recomendado 3 a 6).")
            return
        try:
            iters = int(self.num_iterations.get())
            tol = float(self.tol_var.get())
        except ValueError:
            messagebox.showerror("Error", "Iteraciones y tolerancia deben ser numéricos.")
            return

        self.clear_all()
        data = self.df[selected_cols].dropna().values
        n_samples, n_dims = data.shape
        init_mode = self.init_var.get()
        is_diag = (self.cov_type_var.get() == "Diagonal")

        if init_mode == "63/37":
            data_sorted = data[data[:, 0].argsort()]
            mid = int(n_samples * 0.63)
            g1, g2 = data_sorted[:mid], data_sorted[mid:]
            pi1, pi2 = 0.63, 0.37
            mu1, mu2 = np.mean(g1, axis=0), np.mean(g2, axis=0)
            cov1, cov2 = np.cov(g1, rowvar=False), np.cov(g2, rowvar=False)
        elif init_mode == "K-Means":
            centroids, labels = kmeans2(data.astype(float), 2, minit='points', iter=25)
            if centroids[0][0] > centroids[1][0]:
                centroids = centroids[::-1]
                labels = 1 - labels
            g1, g2 = data[labels == 0], data[labels == 1]
            pi1 = len(g1) / n_samples if len(g1) > 0 else 0.5
            pi2 = 1.0 - pi1
            mu1, mu2 = centroids[0], centroids[1]
            cov1 = np.cov(g1, rowvar=False) if len(g1) > n_dims else np.cov(data, rowvar=False)
            cov2 = np.cov(g2, rowvar=False) if len(g2) > n_dims else np.cov(data, rowvar=False)
        else:
            data_sorted = data[data[:, 0].argsort()]
            mid = n_samples // 2
            g1, g2 = data_sorted[:mid], data_sorted[mid:]
            pi1, pi2 = 0.5, 0.5
            mu1, mu2 = np.mean(g1, axis=0), np.mean(g2, axis=0)
            cov1, cov2 = np.cov(g1, rowvar=False), np.cov(g2, rowvar=False)

        if is_diag:
            cov1 = np.diag(np.diag(cov1))
            cov2 = np.diag(np.diag(cov2))

        reg_cov = 1e-6 * np.eye(n_dims)
        cov1 += reg_cov
        cov2 += reg_cov

        iteration_steps = []
        prev_ll = None
        converged_iter = None

        for i in range(iters):
            try:
                rv1 = multivariate_normal(mean=mu1, cov=cov1, allow_singular=True)
                rv2 = multivariate_normal(mean=mu2, cov=cov2, allow_singular=True)
                num1 = pi1 * rv1.pdf(data)
                num2 = pi2 * rv2.pdf(data)
                denom = num1 + num2
                denom[denom == 0] = 1e-15

                curr_ll = np.mean(np.log(denom))
                gamma1 = num1 / denom
                gamma2 = 1.0 - gamma1

                N1, N2 = np.sum(gamma1), np.sum(gamma2)
                if N1 < 1e-6 or N2 < 1e-6:
                    break

                pi1, pi2 = N1 / n_samples, N2 / n_samples
                mu1 = np.sum(gamma1[:, np.newaxis] * data, axis=0) / N1
                mu2 = np.sum(gamma2[:, np.newaxis] * data, axis=0) / N2

                diff1 = data - mu1
                diff2 = data - mu2
                cov1 = (gamma1[:, np.newaxis, np.newaxis] * diff1[:, :, np.newaxis] @ diff1[:, np.newaxis, :]).sum(axis=0) / N1
                cov2 = (gamma2[:, np.newaxis, np.newaxis] * diff2[:, :, np.newaxis] @ diff2[:, np.newaxis, :]).sum(axis=0) / N2

                if is_diag:
                    cov1 = np.diag(np.diag(cov1))
                    cov2 = np.diag(np.diag(cov2))

                cov1 += reg_cov
                cov2 += reg_cov

                iteration_steps.append({
                    "iter": i + 1, "mu1": mu1.copy(), "cov1": cov1.copy(), "pi1": pi1,
                    "mu2": mu2.copy(), "cov2": cov2.copy(), "pi2": pi2
                })

                if prev_ll is not None and abs(curr_ll - prev_ll) < tol:
                    converged_iter = i + 1
                    break
                prev_ll = curr_ll
            except Exception:
                break

        if converged_iter:
            messagebox.showinfo("Optimización Alcanzada", f"El modelo multivariado ({n_dims}D - {self.cov_type_var.get()}) alcanzó su punto máximo en la iteración {converged_iter} (de {iters} solicitadas).")

        self.em_results = {"steps": iteration_steps, "data": data, "cols": selected_cols}
        self.em_history.append({"vars": ", ".join(selected_cols), "steps": iteration_steps})

        self.btn_save.config(state="normal")
        self.btn_final_mix.config(state="normal")
        self.btn_3d.config(state="normal")
        self.chk_params.config(state="normal")
        self.btn_eq.config(state="normal")
        self.btn_history.config(state="normal")
        self.btn_save_rec.config(state="normal")

        for i in range(len(iteration_steps)):
            iter_frame = tk.Frame(self.frame_chk, bg="#1a1a2e")
            iter_frame.pack(fill="x", pady=2)
            tk.Label(iter_frame, text=f"Iter {i+1}:", bg="#1a1a2e", fg="white", width=6).pack(side="left")
            var1 = tk.BooleanVar(); tk.Checkbutton(iter_frame, text="N1", variable=var1, command=self.draw_plot, bg="#1a1a2e", fg="cyan", selectcolor="#2e2e5c").pack(side="left")
            var2 = tk.BooleanVar(); tk.Checkbutton(iter_frame, text="N2", variable=var2, command=self.draw_plot, bg="#1a1a2e", fg="magenta", selectcolor="#2e2e5c").pack(side="left")
            varM = tk.BooleanVar(); tk.Checkbutton(iter_frame, text="Mezcla", variable=varM, command=self.draw_plot, bg="#1a1a2e", fg="yellow", selectcolor="#2e2e5c").pack(side="left")
            self.em_iteration_vars.append((var1, var2, varM))

        self.draw_plot()
        
    def toggle_final_mixture(self):
        self.show_final_mixture = not self.show_final_mixture
        self.draw_plot()

    def draw_plot(self):
        if not self.em_results or not self.em_results["steps"]: return
        data = self.em_results["data"]
        steps = self.em_results["steps"]
        cols = self.em_results["cols"]
        col_x, col_y = cols[0], cols[1]

        self.ax.clear()
        self.ax.set_facecolor('#2e2e5c')
        self.ax.scatter(data[:, 0], data[:, 1], c='#9a7fdd', alpha=0.3, s=15, label="Datos (Proyección 2D)")

        x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
        y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
        pos = np.dstack((xx, yy))

        for i, (v1, v2, vM) in enumerate(self.em_iteration_vars):
            if v1.get() or v2.get() or vM.get():
                step = steps[i]
                rv1 = multivariate_normal(step['mu1'][:2], step['cov1'][:2, :2]); z1 = rv1.pdf(pos) * step['pi1']
                rv2 = multivariate_normal(step['mu2'][:2], step['cov2'][:2, :2]); z2 = rv2.pdf(pos) * step['pi2']
                if v1.get(): self.ax.contour(xx, yy, z1, colors='cyan', linestyles='dashed', linewidths=1, alpha=0.7)
                if v2.get(): self.ax.contour(xx, yy, z2, colors='magenta', linestyles='dashed', linewidths=1, alpha=0.7)
                if vM.get(): self.ax.contour(xx, yy, z1 + z2, colors='yellow', linestyles='dashed', linewidths=1, alpha=0.7)

        if self.show_final_mixture and steps:
            final = steps[-1]
            rv1f = multivariate_normal(final['mu1'][:2], final['cov1'][:2, :2]); z1f = rv1f.pdf(pos) * final['pi1']
            rv2f = multivariate_normal(final['mu2'][:2], final['cov2'][:2, :2]); z2f = rv2f.pdf(pos) * final['pi2']
            self.ax.contour(xx, yy, z1f, colors='cyan', linewidths=2, alpha=0.9)
            self.ax.contour(xx, yy, z2f, colors='magenta', linewidths=2, alpha=0.9)
            self.ax.contour(xx, yy, z1f + z2f, colors='gold', linewidths=2, alpha=1.0)

            if self.show_final_params_var.get():
                s1 = np.sqrt(np.diag(final['cov1'])); s2 = np.sqrt(np.diag(final['cov2']))
                txt1 = f"N1 (Cian)\nπ={final['pi1']:.5f}\nμ=({final['mu1'][0]:.5f}, {final['mu1'][1]:.5f})\nσ=({s1[0]:.5f}, {s1[1]:.5f})"
                self.ax.text(final['mu1'][0], final['mu1'][1], txt1, color="cyan", fontsize=8, bbox=dict(facecolor='black', alpha=0.7, edgecolor='cyan'))
                txt2 = f"N2 (Magenta)\nπ={final['pi2']:.5f}\nμ=({final['mu2'][0]:.5f}, {final['mu2'][1]:.5f})\nσ=({s2[0]:.5f}, {s2[1]:.5f})"
                self.ax.text(final['mu2'][0], final['mu2'][1], txt2, color="magenta", fontsize=8, bbox=dict(facecolor='black', alpha=0.7, edgecolor='magenta'))

        num_iters = len(steps)
        vars_lbl = extract_vars_label(self.loaded_filename)
        init_lbl = self.init_var.get()
        cov_lbl = self.cov_type_var.get()
        self.ax.set_title(f"EM multivariada ({len(cols)}D: {', '.join(cols)}) {num_iters} iters{vars_lbl} - {init_lbl} [{cov_lbl}]", color="white", fontsize=10)
        self.ax.set_xlabel(col_x, color="white")
        self.ax.set_ylabel(col_y, color="white")
        self.ax.tick_params(colors='white')
        self.canvas.draw()

    def open_3d_window(self):
        if not self.em_results: return
        proj_results = {
            "data": self.em_results["data"][:, :2],
            "cols": (self.em_results["cols"][0], self.em_results["cols"][1]),
            "steps": [
                {
                    "mu1": s["mu1"][:2], "cov1": s["cov1"][:2, :2], "pi1": s["pi1"],
                    "mu2": s["mu2"][:2], "cov2": s["cov2"][:2, :2], "pi2": s["pi2"]
                }
                for s in self.em_results["steps"]
            ]
        }
        self.window.withdraw()
        BivariateEM3DWindow(self.root, self.window, proj_results)

    def show_equations_window(self):
        if not self.em_results:
            messagebox.showwarning("Aviso", "Ejecute el algoritmo primero.")
            return

        win = tk.Toplevel(self.window)
        win.title("Ecuaciones por Iteración (Multivariado)")
        win.geometry("950x600")
        win.configure(bg="#1a1a2e")

        cols = self.em_results["cols"]
        tk.Label(win, text=f"Evolución de la Mezcla Multivariada ({len(cols)}D: {', '.join(cols)})", font=("Helvetica", 15, "bold"), bg="#1a1a2e", fg="white").pack(pady=(20, 10))
        tk.Label(win, text="f(x) = π₁·N(x | μ₁, Σ₁) + π₂·N(x | μ₂, Σ₂)", font=("Consolas", 13), bg="#1a1a2e", fg="#d1c4e9").pack(pady=(0, 15))

        container = tk.Frame(win, bg="#1a1a2e")
        container.pack(fill="both", expand=True, padx=20, pady=10)
        canvas, scrollable_frame = create_styled_scrollable_frame(container, bg_color="#1a1a2e")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig("all", width=e.width))

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        win.bind("<Destroy>", lambda e: canvas.unbind_all("<MouseWheel>"))

        for i, step in enumerate(self.em_results["steps"]):
            card = tk.Frame(scrollable_frame, bg="#2e2e5c", pady=10, padx=10)
            card.pack(fill="x", pady=5, padx=5)
            tk.Label(card, text=f"Iteración {i+1}", font=("Helvetica", 12, "bold"), bg="#2e2e5c", fg="white").pack()

            v1 = "[" + ", ".join(f"{val:.2f}" for val in step["mu1"]) + "]"
            v2 = "[" + ", ".join(f"{val:.2f}" for val in step["mu2"]) + "]"
            eq_frame = tk.Frame(card, bg="#2e2e5c")
            eq_frame.pack(pady=5)
            tk.Label(eq_frame, text=f"{step['pi1']:.3f}", fg="cyan", bg="#2e2e5c", font=("Consolas", 10, "bold")).pack(side="left")
            tk.Label(eq_frame, text=f"·N(x; {v1}, Σ₁)  +  ", fg="#d1c4e9", bg="#2e2e5c", font=("Consolas", 10)).pack(side="left")
            tk.Label(eq_frame, text=f"{step['pi2']:.3f}", fg="magenta", bg="#2e2e5c", font=("Consolas", 10, "bold")).pack(side="left")
            tk.Label(eq_frame, text=f"·N(x; {v2}, Σ₂)", fg="#d1c4e9", bg="#2e2e5c", font=("Consolas", 10)).pack(side="left")

    def show_history_window(self):
        win = tk.Toplevel(self.window); win.title("Historial Multivariado"); win.geometry("600x500"); win.configure(bg="#1a1a2e")
        txt = create_styled_text(win, bg_color="#1a1a2e", fg_color="#00ff00", font_spec=("Consolas", 10))
        for i, h in enumerate(self.em_history):
            txt.insert(tk.END, f"Ejecución {i+1}: [{h['vars']}] ({len(h['steps'])} pasos)\n")
        txt.config(state="disabled")

    def save_plot(self):
        if not self.em_results or not self.em_results["steps"]: return
        os.makedirs(GALLERY_MULTI_DIR, exist_ok=True)
        n_dims = len(self.em_results["cols"])
        iters = len(self.em_results["steps"])
        tol = self.tol_var.get()
        clean_init = self.init_var.get().replace("/", "-").lower()
        cov_tag = "diag" if self.cov_type_var.get() == "Diagonal" else "comp"
        match_vars = re.search(r"(\d+)\s*Var", self.loaded_filename, re.IGNORECASE)
        vars_tag = f"_{match_vars.group(1)}Var" if match_vars else ""

        base_name = f"EM_Multi_{n_dims}D{vars_tag}_Iter{iters}_{tol}_{clean_init}_{cov_tag}"
        filename = f"{base_name}.png"
        save_path = os.path.join(GALLERY_MULTI_DIR, filename)
        v = 1
        while os.path.exists(save_path):
            filename = f"{base_name}_V{v}.png"
            save_path = os.path.join(GALLERY_MULTI_DIR, filename)
            v += 1
        self.fig.savefig(save_path, facecolor=self.fig.get_facecolor(), dpi=150, bbox_inches='tight')
        messagebox.showinfo("Guardado", f"Gráfica guardada en Multivariadas:\n{filename}")

    def save_current_record(self):
        if not self.em_results or not self.em_results["steps"]: return
        final = self.em_results["steps"][-1]
        cols = self.em_results["cols"]
        iters = len(self.em_results["steps"])
        tol = self.tol_var.get()
        init_m = self.init_var.get()
        cov_m = self.cov_type_var.get()
        cov_tag = "diag" if cov_m == "Diagonal" else "comp"
        src = self.loaded_filename if self.loaded_filename else "sin_archivo"
        col_tag = f"{len(cols)}D_{cols[0]}_{cols[-1]}_{cov_tag}"
        short_name = build_short_name(src, col_tag, iters, tol, init_m, "multi")

        record = {
            "short_name": short_name,
            "type": "multi",
            "cov_type": cov_m,
            "source_file": src,
            "cols": cols,
            "iterations": iters,
            "tolerance": tol,
            "init_method": init_m,
            "pi1": float(final["pi1"]),
            "mu1": [float(x) for x in final["mu1"]],
            "cov1": [[float(val) for val in row] for row in final["cov1"]],
            "pi2": float(final["pi2"]),
            "mu2": [float(x) for x in final["mu2"]],
            "cov2": [[float(val) for val in row] for row in final["cov2"]]
        }
        saved_as = save_new_record(record)
        messagebox.showinfo("Registro Guardado", f"Parámetros multivariados guardados como:\n{saved_as}")

    def open_saved_records(self):
        self.window.withdraw()
        SavedRecordsWindow(self.root, self.window)

    def go_back(self):
        self.window.destroy()
        self.parent_window.deiconify()
    


class MultivariateDiagnosisWindow:
    def __init__(self, root, parent_window):
        self.root = root
        self.parent_window = parent_window
        self.window = tk.Toplevel(root)
        self.window.title("Clasificador multivariado (N variables)")
        self.window.attributes('-fullscreen', True)
        self.window.configure(bg="#1a1a2e")
        self.window.protocol("WM_DELETE_WINDOW", self.go_back)
        self.df = None
        self.loaded_base_filename = ""
        self.active_record = None
        self.selected_iters = ""
        self.selected_param_vars = ""
        self.selected_init_method = ""
        self.selected_tol = ""
        
        self.selected_cov_tag = ""
        self.ents_n1 = {}
        self.ents_n2 = {}

        main_container = tk.Frame(self.window, bg="#1a1a2e", padx=20, pady=15)
        main_container.pack(fill="both", expand=True)

        tk.Label(
            main_container,
            text="Clasificador multivariado (N variables simultáneas)",
            font=("Helvetica", 20, "bold"),
            bg="#1a1a2e",
            fg="white"
        ).pack(pady=(0, 10))

        top_card = tk.LabelFrame(
            main_container,
            text="1. Configuración de clases (Normal multivariada) & umbral",
            bg="#2e2e5c",
            fg="white",
            font=("Helvetica", 11, "bold"),
            padx=12,
            pady=8
        )
        top_card.pack(fill="x", pady=(0, 10))

        row1 = tk.Frame(top_card, bg="#2e2e5c")
        row1.pack(fill="x", pady=(0, 6))

        multi_records = [r for r in load_saved_records() if r.get("type") == "multi"]
        rec_names = [r["short_name"] for r in multi_records] if multi_records else ["Sin registros multivariados guardados"]

        tk.Label(row1, text="Cargar parámetros guardados:", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left")
        self.preset_var = tk.StringVar(value="Seleccionar modelo...")
        preset_menu = OptionMenu(row1, self.preset_var, *rec_names, command=self.on_select_record)
        preset_menu.config(bg="#1a1a2e", fg="white", highlightthickness=0, width=42)
        preset_menu.pack(side="left", padx=10)

        # Slider de umbral
        self.threshold_var = tk.DoubleVar(value=0.50)
        self.lbl_thresh = tk.Label(row1, text="0.50", bg="#2e2e5c", fg="cyan", font=("Consolas", 11, "bold"), width=5)
        self.lbl_thresh.pack(side="right")

        def on_slide(val):
            self.lbl_thresh.config(text=f"{float(val):.2f}")
            if self.tree_right.get_children():
                self.run_classification(silent=True)

        tk.Scale(
            row1, from_=0.10, to=0.90, resolution=0.01, orient="horizontal",
            variable=self.threshold_var, command=on_slide,
            bg="#2e2e5c", fg="white", troughcolor="#1a1a2e", activebackground="#9a7fdd",
            highlightthickness=0, showvalue=False, length=200
        ).pack(side="right", padx=10)

        tk.Label(row1, text="Umbral P(M):", bg="#2e2e5c", fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="right")

        # Contenedor dinámico con scroll horizontal para Peso (π), Medias (μ) y Desviaciones (σ)
        params_box = tk.Frame(top_card, bg="#2e2e5c", height=105)
        params_box.pack(fill="x", pady=2)
        params_box.pack_propagate(False)
        _, self.params_inner = create_styled_scrollable_frame(params_box, bg_color="#2e2e5c", allow_x=True)
        self.build_param_grid(["PC1", "PC2", "PC3"])

        # Botones de acción
        ctrl_frame = tk.Frame(main_container, bg="#1a1a2e")
        ctrl_frame.pack(fill="x", pady=(0, 8))
        btn_style = {"font": ("Helvetica", 11, "bold"), "relief": "flat", "width": 20}

        tk.Button(ctrl_frame, text="2. Cargar archivo", command=self.load_file, bg="#007bff", fg="white", **btn_style).pack(side="left", padx=(0, 15))
        self.btn_run = tk.Button(ctrl_frame, text="3. Localizar (N-Dim)", command=self.run_classification, bg="#28a745", fg="white", state="disabled", **btn_style)
        self.btn_run.pack(side="left", padx=10)
        self.btn_download = tk.Button(ctrl_frame, text="Descargar Excel", command=self.download_excel, bg="#ff9800", fg="white", state="disabled", **btn_style)
        self.btn_download.pack(side="left", padx=10)
        tk.Button(ctrl_frame, text="Regresar", command=self.go_back, bg="#6c757d", fg="white", **btn_style).pack(side="right")

        # Panel dividido de resultados
        split_frame = tk.Frame(main_container, bg="#1a1a2e")
        split_frame.pack(fill="both", expand=True)

        left_res = tk.LabelFrame(split_frame, text="Probabilidades posteriores (N-Dimensional)", bg="#1a1a2e", fg="white", font=("Helvetica", 11), padx=5, pady=5)
        left_res.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self.tree_left = create_styled_treeview(left_res, ("Indice", "P(Benigno)", "P(Maligno)", "Densidad Max"), [65, 110, 110, 120], stretch=True)

        plot_frame = tk.LabelFrame(split_frame, text="Proyección 2D (Primeras 2 variables)", bg="#1a1a2e", fg="white")
        plot_frame.pack(side="left", fill="both", expand=True, padx=5)
        self.fig = plt.Figure(figsize=(3, 3), dpi=100)
        self.fig.patch.set_facecolor('#1a1a2e')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#2e2e5c')
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg='#1a1a2e', highlightthickness=0, bd=0)
        widget.pack(fill="both", expand=True)

        right_res = tk.LabelFrame(split_frame, text="Diagnóstico final", bg="#1a1a2e", fg="white", font=("Helvetica", 11), padx=5, pady=5)
        right_res.pack(side="right", fill="both", expand=True, padx=(5, 0))
        self.tree_right = create_styled_treeview(right_res, ("Indice", "PC1 / Var1", "PC2 / Var2", "Diagnóstico", "Clase"), [60, 85, 85, 85, 120], stretch=True)
        self.tree_right.tag_configure("benign", foreground="cyan")
        self.tree_right.tag_configure("malignant", foreground="magenta")

    def build_param_grid(self, cols):
        for w in self.params_inner.winfo_children():
            w.destroy()
        self.ents_n1 = {"pi": None, "mu": [], "sigma": []}
        self.ents_n2 = {"pi": None, "mu": [], "sigma": []}

        hdr = tk.Frame(self.params_inner, bg="#2e2e5c")
        hdr.pack(fill="x")
        tk.Label(hdr, text="Clase", width=13, bg="#2e2e5c", fg="white", font=("Helvetica", 9, "bold"), anchor="w").pack(side="left")
        tk.Label(hdr, text="Peso (π)", width=12, bg="#2e2e5c", fg="#d1c4e9", font=("Helvetica", 9, "bold")).pack(side="left", padx=2)
        for c in cols:
            tk.Label(hdr, text=f"Media ({c})", width=13, bg="#2e2e5c", fg="#d1c4e9", font=("Helvetica", 9)).pack(side="left", padx=2)
        for c in cols:
            tk.Label(hdr, text=f"Desv ({c})", width=13, bg="#2e2e5c", fg="#d1c4e9", font=("Helvetica", 9)).pack(side="left", padx=2)

        def make_row(label_text, color, store):
            row = tk.Frame(self.params_inner, bg="#2e2e5c")
            row.pack(fill="x", pady=3)
            tk.Label(row, text=label_text, width=13, bg="#2e2e5c", fg=color, font=("Helvetica", 10, "bold"), anchor="w").pack(side="left")
            e_pi = tk.Entry(row, width=12, bg="#1a1a2e", fg="white", insertbackground="white", justify="center")
            e_pi.insert(0, "0.5")
            e_pi.pack(side="left", padx=2)
            store["pi"] = e_pi

            for _ in cols:
                e_m = tk.Entry(row, width=13, bg="#1a1a2e", fg="white", insertbackground="white", justify="center")
                e_m.insert(0, "0.0")
                e_m.pack(side="left", padx=2)
                store["mu"].append(e_m)

            for _ in cols:
                e_s = tk.Entry(row, width=13, bg="#1a1a2e", fg="white", insertbackground="white", justify="center")
                e_s.insert(0, "1.0")
                e_s.pack(side="left", padx=2)
                store["sigma"].append(e_s)

        make_row("N1 (Benigno)", "cyan", self.ents_n1)
        make_row("N2 (Maligno)", "magenta", self.ents_n2)

    def on_select_record(self, selected_name):
        for r in load_saved_records():
            if r["short_name"] == selected_name and r.get("type") == "multi":
                self.active_record = r
                self.selected_iters = str(r["iterations"])
                
                raw_init = r.get("init_method", "")
                self.selected_init_method = f"_{raw_init.replace('/', '-').lower()}" if raw_init else ""
                
                raw_tol = r.get("tolerance", "")
                self.selected_tol = f"_tol{raw_tol}" if raw_tol else ""
                
                raw_cov = r.get("cov_type", "")
                if raw_cov == "Diagonal" or "_diag" in r.get("short_name", "").lower():
                    self.selected_cov_tag = "_diag"
                elif raw_cov == "Completa" or "_comp" in r.get("short_name", "").lower():
                    self.selected_cov_tag = "_comp"
                else:
                    self.selected_cov_tag = ""
                
                match_vars = re.search(r"(\d+)\s*Var(?:iables)?(_Fisher|_Var)?", r.get("source_file", ""), re.IGNORECASE)
                if match_vars:
                    crit_part = match_vars.group(2) if match_vars.group(2) else ""
                    self.selected_param_vars = f"({match_vars.group(1)}var{crit_part})"
                else:
                    self.selected_param_vars = ""

                cols = r.get("cols", [])
                self.build_param_grid(cols)

                # Rellenar cajas de N1 (Benigno)
                self.ents_n1["pi"].delete(0, tk.END)
                self.ents_n1["pi"].insert(0, f"{r['pi1']:.8f}")
                s1_diag = np.sqrt(np.diag(np.array(r["cov1"])))
                for e_m, val in zip(self.ents_n1["mu"], r["mu1"]):
                    e_m.delete(0, tk.END)
                    e_m.insert(0, f"{val:.8f}")
                for e_s, val in zip(self.ents_n1["sigma"], s1_diag):
                    e_s.delete(0, tk.END)
                    e_s.insert(0, f"{val:.8f}")

                # Rellenar cajas de N2 (Maligno)
                self.ents_n2["pi"].delete(0, tk.END)
                self.ents_n2["pi"].insert(0, f"{r['pi2']:.8f}")
                s2_diag = np.sqrt(np.diag(np.array(r["cov2"])))
                for e_m, val in zip(self.ents_n2["mu"], r["mu2"]):
                    e_m.delete(0, tk.END)
                    e_m.insert(0, f"{val:.8f}")
                for e_s, val in zip(self.ents_n2["sigma"], s2_diag):
                    e_s.delete(0, tk.END)
                    e_s.insert(0, f"{val:.8f}")

                if self.df is not None:
                    self.btn_run.config(state="normal")
                break

    def load_file(self):
        kwargs = {"filetypes": (("Excel/CSV", "*.xlsx *.csv"), ("All files", "*.*"))}
        if os.path.exists("ArchivosPC"):
            kwargs["initialdir"] = "ArchivosPC"

        filepath = filedialog.askopenfilename(**kwargs)
        if not filepath:
            return
        try:
            self.loaded_base_filename = os.path.splitext(os.path.basename(filepath))[0]
            if filepath.endswith('.csv'):
                self.df = pd.read_csv(filepath)
            else:
                self.df = pd.read_excel(filepath)
            if self.active_record is not None:
                self.btn_run.config(state="normal")
            self.btn_download.config(state="disabled")
            messagebox.showinfo("Carga Exitosa", f"Archivo cargado: {len(self.df)} filas")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def run_classification(self, silent=False):
        if self.df is None or self.active_record is None:
            messagebox.showwarning("Faltan datos", "Seleccione un modelo guardado y cargue un archivo de datos.")
            return
        cols = self.active_record["cols"]
        missing = [c for c in cols if c not in self.df.columns]
        if missing:
            messagebox.showerror("Columnas faltantes", f"El archivo cargado no tiene las columnas requeridas por el modelo:\n{missing}")
            return
        try:
            X_data = self.df[cols].values
            umbral = self.threshold_var.get()

            # Leer Peso (π), Medias (μ) y Desviaciones (σ) directamente de las cajas editables
            pi1 = float(self.ents_n1["pi"].get())
            mu1 = np.array([float(e.get()) for e in self.ents_n1["mu"]])
            s1_new = np.array([float(e.get()) for e in self.ents_n1["sigma"]])

            pi2 = float(self.ents_n2["pi"].get())
            mu2 = np.array([float(e.get()) for e in self.ents_n2["mu"]])
            s2_new = np.array([float(e.get()) for e in self.ents_n2["sigma"]])

            # Reconstruir matrices de covarianza manteniendo correlaciones del modelo pero respetando las σ editadas
            cov1_orig = np.array(self.active_record["cov1"])
            s1_orig = np.sqrt(np.diag(cov1_orig))
            s1_orig[s1_orig == 0] = 1.0
            corr1 = cov1_orig / np.outer(s1_orig, s1_orig)
            cov1 = corr1 * np.outer(s1_new, s1_new)

            cov2_orig = np.array(self.active_record["cov2"])
            s2_orig = np.sqrt(np.diag(cov2_orig))
            s2_orig[s2_orig == 0] = 1.0
            corr2 = cov2_orig / np.outer(s2_orig, s2_orig)
            cov2 = corr2 * np.outer(s2_new, s2_new)

            rv1 = multivariate_normal(mu1, cov1, allow_singular=True)
            rv2 = multivariate_normal(mu2, cov2, allow_singular=True)
            p1_all = rv1.pdf(X_data) * pi1
            p2_all = rv2.pdf(X_data) * pi2

            for item in self.tree_left.get_children():
                self.tree_left.delete(item)
            for item in self.tree_right.get_children():
                self.tree_right.delete(item)

            self.ax.clear()
            colors = []
            for i in range(len(X_data)):
                prob1, prob2 = p1_all[i], p2_all[i]
                total = prob1 + prob2
                post_b = (prob1 / total) if total > 0 else 0.5
                post_m = (prob2 / total) if total > 0 else 0.5
                max_d = max(prob1, prob2)

                if post_m >= umbral:
                    diag, clase, tag, c = "M", "Maligno (Lila)", "malignant", "magenta"
                else:
                    diag, clase, tag, c = "B", "Benigno (Cian)", "benign", "cyan"

                self.tree_left.insert("", "end", values=(i + 1, f"{post_b:.4f}", f"{post_m:.4f}", f"{max_d:.4e}"))
                self.tree_right.insert("", "end", values=(i + 1, round(X_data[i, 0], 3), round(X_data[i, 1], 3), diag, clase), tags=(tag,))
                colors.append(c)

            self.ax.scatter(X_data[:, 0], X_data[:, 1], c=colors, s=20, edgecolors='white', linewidth=0.5, alpha=0.7)
            self.ax.set_xlabel(cols[0], color="white", fontsize=8)
            self.ax.set_ylabel(cols[1], color="white", fontsize=8)
            self.ax.set_title(f"Clasificación {len(cols)}D (Umbral P(M) ≥ {umbral:.2f})", color="white", fontsize=10)
            self.ax.tick_params(colors="white", labelsize=7)
            self.canvas.draw()
            self.btn_download.config(state="normal")
            if not silent:
                messagebox.showinfo("Completado", f"Clasificación multivariada ({len(cols)}D) finalizada.")
        except Exception as e:
            messagebox.showerror("Error", f"Ocurrió un error al clasificar:\n{e}")

    def download_excel(self):
        if not self.tree_right.get_children() or not self.active_record:
            return
        try:
            data_diag = [self.tree_right.item(item)['values'] for item in self.tree_right.get_children()]
            df_diag = pd.DataFrame(data_diag, columns=["Indice", "Var1", "Var2", "Diagnóstico", "Clase"])
            data_loc = [self.tree_left.item(item)['values'] for item in self.tree_left.get_children()]
            df_loc = pd.DataFrame(data_loc, columns=["Indice", "P(Benigno)", "P(Maligno)", "Densidad Max"])

            # CORRECCIÓN: incluir '_' en los caracteres permitidos
            def clean(s):
                return "".join(c for c in str(s).replace(" ", "_") if c.isalnum() or c in ('_', '-'))

            os.makedirs(DIAG_MULTI_DIR, exist_ok=True)
            n_dims = len(self.active_record["cols"])
            iter_tag = f"_Iter{self.selected_iters}{self.selected_param_vars}" if self.selected_iters else ""
            umb_tag = f"_umb{self.threshold_var.get():.2f}"
            base_name = f"{clean(self.loaded_base_filename)}_Multi{n_dims}D{iter_tag}{self.selected_init_method}{self.selected_cov_tag}{umb_tag}{self.selected_tol}"
            save_path = os.path.join(DIAG_MULTI_DIR, f"{base_name}.xlsx")
            count = 1
            while os.path.exists(save_path):
                save_path = os.path.join(DIAG_MULTI_DIR, f"{base_name}_V{count}.xlsx")
                count += 1
            with pd.ExcelWriter(save_path) as writer:
                df_diag.to_excel(writer, sheet_name="Diagnostico Final", index=False)
                df_loc.to_excel(writer, sheet_name="Probabilidades", index=False)
            messagebox.showinfo("Guardado", f"Archivo guardado en 'diagnostico/Multivariados':\n{os.path.basename(save_path)}")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar el archivo:\n{e}")

    def go_back(self):
        self.window.destroy()
        self.parent_window.deiconify()
        
# --- CLASE: Ventana de Análisis de Componentes Principales (PCA) ---
class PCAWindow:
    def __init__(self, root, main_menu):
        self.root = root
        self.main_menu = main_menu
        self.window = tk.Toplevel(root)
        self.window.title("Análisis de Componentes Principales (PCA)")
        self.window.attributes('-fullscreen', True)

        self.BG_COLOR = "#1a1a2e"
        self.FG_COLOR = "#FFFFFF"
        self.TEXT_BG = "#2e2e5c"
        self.BTN_COLOR = "#9a7fdd"
        self.BTN_ACTIVE = "#7a5fbd"
        self.BTN_EXIT_BG = "#dc3545"
        self.SUCCESS_COLOR = "#4CAF50"
        self.WARN_COLOR = "#F44336"

        self.TITLE_FONT = ("Helvetica", 22, "bold")
        self.DESC_FONT = ("Helvetica", 12)
        self.BUTTON_FONT = ("Helvetica", 10, "bold")
        self.RESULT_FONT = ("Consolas", 11)
        self.FINAL_FONT = ("Consolas", 13, "bold")
        self.SIDEBAR_FONT = ("Helvetica", 10)

        self.window.configure(bg=self.BG_COLOR)
        self.window.protocol("WM_DELETE_WINDOW", self.go_to_menu)

        self.cov_matrix_df = None
        self.pca_cov_matrix_df = None
        self.data_transformed = None
        self.n_components_pca = 0
        self.spin_n_components = None

        self.data_raw = None
        self.all_column_names = []
        self.column_vars = []
        self.btn_analyze = None
        self.loaded_filepath = None
        self.selected_variable_count = 0
        self.active_combo_tag = ""
        self.search_var = tk.StringVar()

        self.crear_widgets()

    def go_to_menu(self):
        self.window.destroy()
        self.main_menu.deiconify()

    def _validate_spinbox_input(self, proposed_value):
        if proposed_value == "":
            return True
        try:
            value = int(proposed_value)
            max_comps = self.n_components_pca if self.n_components_pca > 0 else 10
            if 1 <= value <= max_comps:
                return True
            self.window.bell()
            return False
        except ValueError:
            self.window.bell()
            return False

    def crear_widgets(self):
        top_frame = tk.Frame(self.window, bg=self.BG_COLOR)
        top_frame.pack(side="top", fill="x", pady=(20, 10))

        bottom_frame = tk.Frame(self.window, bg=self.BG_COLOR)
        bottom_frame.pack(side="bottom", fill="x", pady=(10, 20))

        main_frame = tk.Frame(self.window, bg=self.BG_COLOR)
        main_frame.pack(side="top", fill="both", expand=True, padx=40, pady=10)

        try:
            screen_width = self.window.winfo_screenwidth()
        except tk.TclError:
            screen_width = 1920
        sidebar_width = screen_width // 4

        self.sidebar_frame = tk.Frame(main_frame, bg=self.BG_COLOR, width=sidebar_width)
        self.sidebar_frame.pack(side="left", fill="y", padx=(0, 20))
        self.sidebar_frame.pack_propagate(False)

        results_frame = tk.Frame(main_frame, bg=self.BG_COLOR)
        results_frame.pack(side="left", fill="both", expand=True)

        tk.Label(top_frame, text="Analizador de Componentes Principales (PCA)", font=self.TITLE_FONT, bg=self.BG_COLOR, fg=self.FG_COLOR).pack(pady=(5, 8))

        n_components_frame = tk.Frame(top_frame, bg=self.BG_COLOR)
        n_components_frame.pack(pady=5)

        tk.Label(n_components_frame, text="Número de componentes a retener (para cálculo de pérdida):", font=self.DESC_FONT, bg=self.BG_COLOR, fg=self.FG_COLOR).pack(side="left", padx=(0, 10))

        self.n_components_var = tk.StringVar(value="1")
        vcmd = (self.window.register(self._validate_spinbox_input), '%P')

        self.spin_n_components = tk.Spinbox(
            n_components_frame, from_=1, to=10, textvariable=self.n_components_var,
            width=4, font=self.DESC_FONT, bg=self.TEXT_BG, fg=self.FG_COLOR,
            relief=tk.FLAT, bd=0, buttonbackground=self.BTN_COLOR,
            readonlybackground=self.TEXT_BG, validate='key', validatecommand=vcmd
        )
        self.spin_n_components.pack(side="left")

        # Barra de botones limpia (sin botones de Ver Matriz)
        button_bar_frame = tk.Frame(top_frame, bg=self.BG_COLOR)
        button_bar_frame.pack(pady=(10, 5))

        tk.Button(button_bar_frame, text="1. Cargar Archivo (CSV/Excel)", font=self.BUTTON_FONT, bg="#007bff", fg=self.FG_COLOR, activebackground="#0056b3", command=self.cargar_archivo, relief=tk.FLAT, padx=15, pady=8).pack(side="left", padx=8)

        self.btn_analyze = tk.Button(button_bar_frame, text="2. Analizar variables", font=self.BUTTON_FONT, bg=self.SUCCESS_COLOR, fg=self.FG_COLOR, activebackground="#388E3C", command=self.iniciar_analisis_con_seleccion, relief=tk.FLAT, padx=15, pady=8, state=tk.DISABLED)
        self.btn_analyze.pack(side="left", padx=8)

        self.btn_combinations = tk.Button(button_bar_frame, text="🔍 Buscar Combinaciones", font=self.BUTTON_FONT, bg="#FF9800", fg=self.FG_COLOR, activebackground="#F57C00", command=self.abrir_ventana_combinaciones, relief=tk.FLAT, padx=15, pady=8, state=tk.DISABLED)
        self.btn_combinations.pack(side="left", padx=8)

        self.btn_guardar_pca = tk.Button(button_bar_frame, text="Guardar PCA (Excel)", font=self.BUTTON_FONT, bg="#00bcd4", fg=self.FG_COLOR, activebackground="#008ba3", command=self.guardar_datos_pca, relief=tk.FLAT, padx=15, pady=8, state=tk.DISABLED)
        self.btn_guardar_pca.pack(side="left", padx=8)

        # Panel Lateral (Sidebar con buscador)
        tk.Label(self.sidebar_frame, text="Variables del archivo", font=("Helvetica", 16, "bold"), bg=self.BG_COLOR, fg=self.BTN_COLOR).pack(side="top", fill="x", pady=(0, 5))
        tk.Label(self.sidebar_frame, text="Seleccione las variables a incluir:", font=("Helvetica", 10), bg=self.BG_COLOR, fg=self.FG_COLOR).pack(side="top", fill="x", pady=(0, 8))

        container_bus = tk.LabelFrame(self.sidebar_frame, text="Buscar variable:", bg=self.BG_COLOR, fg="cyan", font=("Helvetica", 9, "bold"), padx=6, pady=4)
        container_bus.pack(side="top", fill="x", padx=5, pady=(0, 8))
        
        combo_sel_frame = tk.LabelFrame(self.sidebar_frame, text="Cargar mejor combinación:", bg=self.BG_COLOR, fg="#FFD700", font=("Helvetica", 9, "bold"), padx=6, pady=4)
        combo_sel_frame.pack(side="top", fill="x", padx=5, pady=(0, 8))
        
        quick_sel_frame = tk.Frame(self.sidebar_frame, bg=self.BG_COLOR)
        quick_sel_frame.pack(side="top", fill="x", padx=5, pady=(0, 6))

        self.btn_base_vars = tk.Button(
            quick_sel_frame, text="Base (10 Var)", command=self.restaurar_seleccion_base,
            bg="#3f51b5", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state=tk.DISABLED
        )
        self.btn_base_vars.pack(side="left", fill="x", expand=True, padx=(0, 3))

        self.btn_deselect_vars = tk.Button(
            quick_sel_frame, text="Deseleccionar", command=self.deseleccionar_todas,
            bg="#dc3545", fg="white", font=("Helvetica", 9, "bold"), relief="flat", state=tk.DISABLED
        )
        self.btn_deselect_vars.pack(side="right", fill="x", expand=True, padx=(3, 0))

        self.combo_var = tk.StringVar(value="Seleccionar...")
        self.combo_menu = OptionMenu(combo_sel_frame, self.combo_var, "Sin combinaciones guardadas")
        self.combo_menu.config(bg=self.TEXT_BG, fg="white", activebackground=self.BTN_COLOR, relief="flat", highlightthickness=0, state=tk.DISABLED)
        self.combo_menu["menu"].config(bg=self.TEXT_BG, fg="white")
        self.combo_menu.pack(fill="x", padx=2, pady=2)
        self.actualizar_menu_combinaciones()
        
        entry_search = tk.Entry(container_bus, textvariable=self.search_var, bg=self.TEXT_BG, fg="white", insertbackground="white", relief=tk.FLAT, font=self.SIDEBAR_FONT)
        entry_search.pack(fill="x", padx=2, pady=2)
        self.search_var.trace_add("write", lambda *_: self.filtrar_sidebar())

        container_frame = tk.Frame(self.sidebar_frame, bg=self.TEXT_BG, highlightbackground=self.BTN_COLOR, highlightthickness=1)
        container_frame.pack(fill="both", expand=True, padx=5, pady=5)

        self.canvas_sidebar, self.checkbox_container = create_styled_scrollable_frame(container_frame, bg_color=self.TEXT_BG, allow_x=True)

        def _on_wheel(event):
            self.canvas_sidebar.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self.canvas_sidebar.bind("<Enter>", lambda _: self.canvas_sidebar.bind_all("<MouseWheel>", _on_wheel))
        self.canvas_sidebar.bind("<Leave>", lambda _: self.canvas_sidebar.unbind_all("<MouseWheel>"))

        # Panel de Resultados con scroll vertical y horizontal para que las matrices no se aprieten
        apply_dark_theme_styles()
        res_box = tk.Frame(results_frame, bg=self.TEXT_BG, highlightbackground="white", highlightthickness=1)
        res_box.pack(fill="both", expand=True)
        res_box.grid_rowconfigure(0, weight=1)
        res_box.grid_columnconfigure(0, weight=1)

        self.txt_results = tk.Text(
            res_box, bg=self.TEXT_BG, fg=self.FG_COLOR, font=self.RESULT_FONT,
            relief="flat", wrap=tk.NONE, highlightthickness=0, bd=10
        )
        vsb_res = ttk.Scrollbar(res_box, orient="vertical", command=self.txt_results.yview, style="Custom.Vertical.TScrollbar")
        hsb_res = ttk.Scrollbar(res_box, orient="horizontal", command=self.txt_results.xview, style="Custom.Horizontal.TScrollbar")

        def auto_y_res(first, last):
            if float(first) <= 0.0 and float(last) >= 1.0:
                vsb_res.grid_remove()
            else:
                vsb_res.grid(row=0, column=1, sticky="ns")
            vsb_res.set(first, last)

        def auto_x_res(first, last):
            if float(first) <= 0.0 and float(last) >= 1.0:
                hsb_res.grid_remove()
            else:
                hsb_res.grid(row=1, column=0, sticky="ew")
            hsb_res.set(first, last)

        self.txt_results.configure(yscrollcommand=auto_y_res, xscrollcommand=auto_x_res)
        self.txt_results.grid(row=0, column=0, sticky="nsew")

        tk.Button(bottom_frame, text="Regresar al menú", font=("Helvetica", 12, "bold"), bg="#6c757d", fg=self.FG_COLOR, activebackground="#5a6268", command=self.go_to_menu, relief=tk.FLAT, padx=25, pady=8).pack()

        self.txt_results.tag_config('title', font=(self.RESULT_FONT[0], 12, "bold"), foreground=self.BTN_COLOR, spacing1=5, spacing3=5)
        self.txt_results.tag_config('success', font=self.FINAL_FONT, foreground=self.SUCCESS_COLOR)
        self.txt_results.tag_config('warning', font=self.FINAL_FONT, foreground=self.WARN_COLOR)
        self.txt_results.tag_config('info', font=(self.RESULT_FONT[0], 10), foreground="#D1C4E9", lmargin1=10, lmargin2=10)

        self.txt_results.insert(tk.END, "Presione '1. Cargar Archivo (CSV/Excel)' para seleccionar un archivo...")
        self.txt_results.configure(state='disabled')
    
    def cargar_archivo(self):
        filepath = filedialog.askopenfilename(
            title="Seleccionar archivo CSV o Excel para analizar",
            filetypes=[("Archivos CSV / Excel", "*.csv *.xlsx *.xls"), ("Todos los archivos", "*.*")]
        )
        if not filepath:
            return

        self.loaded_filepath = filepath
        try:
            ext = os.path.splitext(filepath)[1].lower()
            if ext == ".csv":
                self.data_raw = pd.read_csv(filepath)
            else:
                self.data_raw = pd.read_excel(filepath)

            self.all_column_names = self.data_raw.columns.tolist()
            self.search_var.set("")
            self.poblar_sidebar()

            if self.btn_analyze:
                self.btn_analyze.config(state=tk.NORMAL)
            self.btn_base_vars.config(state=tk.NORMAL)
            self.btn_deselect_vars.config(state=tk.NORMAL)
            self.combo_menu.config(state=tk.NORMAL)

            self.txt_results.configure(state='normal')
            self.txt_results.delete(1.0, tk.END)
            self.txt_results.insert(tk.END, f"Archivo cargado: {os.path.basename(filepath)}\n\n")
            self.txt_results.insert(tk.END, f"Se encontraron {len(self.all_column_names)} columnas y {len(self.data_raw)} registros.\n")
            self.txt_results.insert(tk.END, "Seleccione las variables en el panel izquierdo y presione '2. Analizar variables'.\n")
            self.txt_results.configure(state='disabled')

            self.btn_guardar_pca.config(state=tk.DISABLED)
            self.btn_combinations.config(state=tk.NORMAL)

        except Exception as e:
            messagebox.showerror("Error al leer archivo", f"No se pudo leer el archivo:\n{e}")

    def poblar_sidebar(self):
        for widget in self.checkbox_container.winfo_children():
            widget.destroy()

        self.column_vars = []
        self.checkbuttons = []
        style = {
            'bg': self.TEXT_BG, 'fg': self.FG_COLOR, 'selectcolor': self.BG_COLOR,
            'activebackground': self.BG_COLOR, 'activeforeground': "cyan",
            'font': self.SIDEBAR_FONT, 'relief': tk.FLAT, 'bd': 0, 'highlightthickness': 0
        }

        for i, col_name in enumerate(self.all_column_names):
            var = tk.BooleanVar(value=(2 <= i <= 11 and not str(col_name).startswith("Unnamed")))
            cb = tk.Checkbutton(self.checkbox_container, text=col_name, variable=var, anchor="w", **style)
            cb.pack(side="top", fill="x", padx=10, pady=2)
            self.column_vars.append(var)
            self.checkbuttons.append((col_name, cb))

        self.canvas_sidebar.yview_moveto(0)

    def filtrar_sidebar(self):
        if not hasattr(self, "checkbuttons"):
            return
        query = self.search_var.get().strip().lower()

        # Desempacar todos primero para preservar siempre el orden original exacto al reempacar
        for _, cb in self.checkbuttons:
            cb.pack_forget()

        for col_name, cb in self.checkbuttons:
            if not query or query in str(col_name).lower():
                cb.pack(side="top", fill="x", padx=10, pady=2)

        self.canvas_sidebar.yview_moveto(0)
    
    def actualizar_menu_combinaciones(self):
        combos = load_pca_combos()
        menu = self.combo_menu["menu"]
        menu.delete(0, "end")
        if not combos:
            menu.add_command(label="Sin combinaciones guardadas", command=lambda: self.combo_var.set("Sin combinaciones guardadas"))
            return
        for item in combos:
            name = item["name"]
            cols = item["cols"]
            menu.add_command(label=name, command=lambda n=name, c=cols: self.aplicar_combinacion_guardada(n, c))

    def aplicar_combinacion_guardada(self, name, target_cols):
        self.combo_var.set(name)
        if "_Fisher" in name:
            self.active_combo_tag = "_Fisher"
        elif "_Var" in name:
            self.active_combo_tag = "_Var"
        else:
            self.active_combo_tag = ""

        if not self.all_column_names or not self.column_vars:
            messagebox.showinfo("Aviso", "Primero cargue el archivo CSV/Excel para marcar las variables.")
            return
        for idx, col_name in enumerate(self.all_column_names):
            self.column_vars[idx].set(col_name in target_cols)
            
    def restaurar_seleccion_base(self):
        if not self.column_vars:
            return
        self.combo_var.set("Seleccionar...")
        self.active_combo_tag = ""
        for i, col_name in enumerate(self.all_column_names):
            self.column_vars[i].set(2 <= i <= 11 and not str(col_name).startswith("Unnamed"))

    def deseleccionar_todas(self):
        if not self.column_vars:
            return
        self.combo_var.set("Seleccionar...")
        self.active_combo_tag = ""
        for var in self.column_vars:
            var.set(False)

    def iniciar_analisis_con_seleccion(self):
        if self.data_raw is None:
            messagebox.showwarning("Sin Datos", "Por favor, cargue un archivo primero.")
            return

        selected_column_names = [self.all_column_names[i] for i, var in enumerate(self.column_vars) if var.get()]
        if not selected_column_names:
            messagebox.showwarning("Sin Selección", "Por favor, seleccione al menos una variable para analizar.")
            return

        self.selected_variable_count = len(selected_column_names)
        self.ejecutar_analisis(selected_column_names)

    def ejecutar_analisis(self, selected_columns):
        try:
            self.btn_guardar_pca.config(state=tk.DISABLED)
            self.cov_matrix_df = None
            self.pca_cov_matrix_df = None
            self.data_transformed = None
            self.n_components_pca = 0

            self.txt_results.configure(state='normal')
            self.txt_results.delete(1.0, tk.END)
            self.txt_results.insert(tk.END, f"Iniciando análisis con {len(selected_columns)} variables seleccionadas...\n\n")
            self.window.update_idletasks()

            data_raw_cleaned = self.data_raw.loc[:, ~self.data_raw.columns.str.contains('^Unnamed')]
            data_numeric = data_raw_cleaned[selected_columns].copy()
            column_names = data_numeric.columns.tolist()

            for col in data_numeric.columns:
                data_numeric[col] = pd.to_numeric(data_numeric[col], errors='coerce')

            original_rows = len(data_numeric)
            data_numeric = data_numeric.dropna()
            cleaned_rows = len(data_numeric)
            rows_dropped = original_rows - cleaned_rows

            self.txt_results.insert(tk.END, f"Se cargaron {original_rows} filas.\n")
            if rows_dropped > 0:
                self.txt_results.insert(tk.END, f"Se eliminaron {rows_dropped} filas con datos faltantes o no numéricos.\n", 'warning')
            if cleaned_rows == 0:
                messagebox.showerror("Error de Datos", "No quedaron filas válidas después de limpiar los datos.")
                return

            self.txt_results.insert(tk.END, f"Analizando {cleaned_rows} filas y {len(column_names)} variables:\n")
            self.txt_results.insert(tk.END, ", ".join(column_names) + "\n\n")

            self.txt_results.insert(tk.END, "--- 1. Matriz de varianza-covarianza (Datos originales) ---\n", 'title')
            self.cov_matrix_df = data_numeric.cov()
            self.txt_results.insert(tk.END, self.cov_matrix_df.to_string(float_format="%.4f") + "\n\n")

            scaler = StandardScaler()
            data_scaled = scaler.fit_transform(data_numeric)

            self.txt_results.insert(tk.END, "--- 2. Análisis de Componentes Principales (sobre datos estandarizados) ---\n", 'title')
            pca = PCA()
            self.data_transformed = pca.fit_transform(data_scaled)
            self.n_components_pca = pca.n_components_

            if self.spin_n_components:
                max_comps_posibles = min(cleaned_rows, len(column_names))
                self.spin_n_components.config(to=max_comps_posibles)
                try:
                    if int(self.n_components_var.get()) > max_comps_posibles:
                        self.n_components_var.set(str(max_comps_posibles))
                except ValueError:
                    self.n_components_var.set("1")

            explained_variance = pca.explained_variance_ratio_
            self.txt_results.insert(tk.END, "Varianza explicada por cada componente:\n")
            for i, var in enumerate(explained_variance):
                self.txt_results.insert(tk.END, f"  Componente principal {i+1}: {var*100:6.2f}%\n")

            self.txt_results.insert(tk.END, "\n--- 3. Matriz de covarianza (Nuevas variables PCA) ---\n", 'title')
            self.txt_results.insert(tk.END, "Las nuevas variables (Componentes Principales) son ortogonales entre sí (valores fuera de la diagonal ~0).\n\n", 'info')

            pca_cov_matrix = np.cov(self.data_transformed, rowvar=False)
            pc_names = [f"PC{i+1}" for i in range(self.n_components_pca)]
            self.pca_cov_matrix_df = pd.DataFrame(pca_cov_matrix, columns=pc_names, index=pc_names)
            self.txt_results.insert(tk.END, self.pca_cov_matrix_df.to_string(float_format="%.4f") + "\n\n")

            try:
                n_comps_display = int(self.n_components_var.get())
                max_comps_spinbox = int(self.spin_n_components.cget('to'))
                if not (1 <= n_comps_display <= max_comps_spinbox):
                    n_comps_display = 1
                    self.n_components_var.set("1")
            except ValueError:
                n_comps_display = 1
                self.n_components_var.set("1")

            self.txt_results.insert(tk.END, f"\n--- 4. Resultado de reducción a {n_comps_display} Componente(s) ---\n", 'title')
            info_kept = np.sum(explained_variance[:n_comps_display]) * 100
            info_lost = 100.0 - info_kept

            s_comps = "s" if n_comps_display > 1 else ""
            s_pc = f"PC1 a PC{n_comps_display}" if n_comps_display > 1 else "PC1"

            self.txt_results.insert(tk.END, f"\nPorcentaje de información (varianza) retenida por {s_pc}: \n", 'success')
            self.txt_results.insert(tk.END, f"{info_kept:.2f}%\n\n", 'success')
            self.txt_results.insert(tk.END, f"Porcentaje de información (varianza) PERDIDA al reducir a {n_comps_display} componente{s_comps}: \n", 'warning')
            self.txt_results.insert(tk.END, f"{info_lost:.2f}%\n", 'warning')

            self.btn_guardar_pca.config(state=tk.NORMAL)

        except Exception as e:
            messagebox.showerror("Error", f"Ocurrió un error inesperado durante el análisis:\n{e}")
        finally:
            self.txt_results.configure(state='disabled')

    def guardar_datos_pca(self):
        if self.data_transformed is None or self.n_components_pca == 0:
            messagebox.showwarning("Sin Datos", "No hay datos transformados para guardar.")
            return

        n_comps_to_save = self.n_components_pca
        base_name = os.path.splitext(os.path.basename(self.loaded_filepath))[0] if self.loaded_filepath else "datos_analizados"
        
        output_dir = "ArchivosPC"
        os.makedirs(output_dir, exist_ok=True)

        base_filename = f"{base_name}_ACP_{self.selected_variable_count}Variables{self.active_combo_tag}"
        filename = f"{base_filename}.xlsx"
        filepath = os.path.join(output_dir, filename)

        version = 1
        while os.path.exists(filepath):
            filename = f"{base_filename}_V{version}.xlsx"
            filepath = os.path.join(output_dir, filename)
            version += 1

        try:
            pc_names = [f"PC{i+1}" for i in range(n_comps_to_save)]
            df_to_save = pd.DataFrame(data=self.data_transformed[:, :n_comps_to_save], columns=pc_names)
            df_to_save['COMPONENTE_SUMA'] = df_to_save.sum(axis=1)
            df_to_save.to_excel(filepath, index=False, engine='openpyxl')
            messagebox.showinfo("Guardado Exitoso", f"Archivo guardado automáticamente en '{output_dir}':\n\n{filename}")
        except Exception as e:
            messagebox.showerror("Error al Guardar", f"Ocurrió un error al guardar el archivo:\n{e}")

    def _crear_ventana_generica_matriz(self, titulo, label_text, matrix_df):
        apply_dark_theme_styles()
        win_matriz = tk.Toplevel(self.window)
        win_matriz.title(titulo)
        win_matriz.geometry("950x550")
        win_matriz.configure(bg=self.BG_COLOR)

        tk.Label(win_matriz, text=label_text, font=("Helvetica", 18, "bold"), bg=self.BG_COLOR, fg=self.FG_COLOR).pack(pady=(20, 10))

        bottom_frame = tk.Frame(win_matriz, bg=self.BG_COLOR)
        bottom_frame.pack(side="bottom", fill="x", pady=12)
        tk.Button(bottom_frame, text="Cerrar", font=self.BUTTON_FONT, bg=self.BTN_EXIT_BG, fg=self.FG_COLOR, command=win_matriz.destroy, relief=tk.FLAT, padx=20, pady=8).pack()

        text_frame = tk.Frame(win_matriz, bg=self.TEXT_BG, highlightbackground="white", highlightthickness=1)
        text_frame.pack(fill="both", expand=True, padx=20, pady=10)
        text_frame.grid_rowconfigure(0, weight=1)
        text_frame.grid_columnconfigure(0, weight=1)

        xscrollbar = ttk.Scrollbar(text_frame, orient=tk.HORIZONTAL, style="Custom.Horizontal.TScrollbar")
        yscrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, style="Custom.Vertical.TScrollbar")

        txt_matriz = tk.Text(text_frame, wrap=tk.NONE, font=self.RESULT_FONT, bg=self.TEXT_BG, fg=self.FG_COLOR, relief=tk.FLAT, borderwidth=0, xscrollcommand=xscrollbar.set, yscrollcommand=yscrollbar.set)
        xscrollbar.config(command=txt_matriz.xview)
        yscrollbar.config(command=txt_matriz.yview)

        txt_matriz.grid(row=0, column=0, sticky="nsew")
        yscrollbar.grid(row=0, column=1, sticky="ns")
        xscrollbar.grid(row=1, column=0, sticky="ew")

        txt_matriz.insert(tk.END, matrix_df.to_string(float_format="%.4f"))
        txt_matriz.configure(state='disabled')

        win_matriz.transient(self.window)
        win_matriz.grab_set()
        self.window.wait_window(win_matriz)

    def abrir_ventana_combinaciones(self):
        if self.data_raw is None:
            return

        self.last_found_combos = []
        win_combo = tk.Toplevel(self.window)
        win_combo.title("Mejores Combinaciones de Variables")
        win_combo.geometry("880x650")
        win_combo.configure(bg=self.BG_COLOR)

        tk.Label(
            win_combo, text="Buscador Inteligente de Combinaciones PCA",
            font=("Helvetica", 16, "bold"), bg=self.BG_COLOR, fg=self.FG_COLOR
        ).pack(side="top", pady=(12, 6))

        # 1. Barra superior fija (side="top") para el criterio Fisher / Varianza
        crit_bar = tk.Frame(win_combo, bg=self.TEXT_BG, padx=12, pady=8, highlightbackground="cyan", highlightthickness=1)
        crit_bar.pack(side="top", fill="x", padx=20, pady=(0, 8))

        tk.Label(crit_bar, text="Criterio de optimización:", bg=self.TEXT_BG, fg="#FFD700", font=("Helvetica", 10, "bold")).pack(side="left")

        has_diag = any("diagnosis" in str(c).lower() for c in self.data_raw.columns)
        default_crit = "Máxima Separación B/M (Fisher)" if has_diag else "Máxima Varianza PC1"
        self.combo_crit_var = tk.StringVar(value=default_crit)

        crit_menu = OptionMenu(crit_bar, self.combo_crit_var, "Máxima Separación B/M (Fisher)", "Máxima Varianza PC1")
        crit_menu.config(bg=self.BG_COLOR, fg="cyan", activebackground=self.BTN_COLOR, relief="flat", highlightthickness=0, width=26)
        crit_menu["menu"].config(bg=self.BG_COLOR, fg="white")
        crit_menu.pack(side="left", padx=10)

        # 2. Botones inferiores fijos (side="bottom") antes de expandir el cuadro de texto
        btn_frame = tk.Frame(win_combo, bg=self.BG_COLOR)
        btn_frame.pack(side="bottom", pady=12)

        # 3. Cuadro central de resultados (ocupa todo el espacio restante)
        box_combo = tk.Frame(win_combo, bg=self.TEXT_BG, highlightbackground="white", highlightthickness=1)
        box_combo.pack(side="top", fill="both", expand=True, padx=20, pady=4)
        txt_combo = create_styled_text(box_combo, bg_color=self.TEXT_BG, fg_color=self.FG_COLOR, font_spec=self.RESULT_FONT)

        txt_combo.tag_config('header', font=self.FINAL_FONT, foreground="#FF9800")
        txt_combo.tag_config('var_list', foreground="#4CAF50")
        txt_combo.tag_config('fisher', foreground="cyan")

        def recalcular():
            self.last_found_combos = []
            txt_combo.configure(state="normal")
            txt_combo.delete(1.0, tk.END)
            self.calcular_mejores_combinaciones(txt_combo)

        tk.Button(
            crit_bar, text="Recalcular", font=self.BUTTON_FONT,
            bg=self.SUCCESS_COLOR, fg="white", command=recalcular, relief=tk.FLAT, padx=12, pady=3
        ).pack(side="right")

        def guardar_combos_encontradas():
            if not self.last_found_combos:
                messagebox.showwarning("Sin datos", "Espere a que finalice el cálculo de combinaciones.")
                return
            save_pca_combos_list(self.last_found_combos)
            self.actualizar_menu_combinaciones()
            messagebox.showinfo("Guardado", f"Se guardaron {len(self.last_found_combos)} registros en el selector.")

        tk.Button(btn_frame, text="Guardar Combinaciones", font=self.BUTTON_FONT, bg="#00bcd4", fg=self.FG_COLOR, command=guardar_combos_encontradas, relief=tk.FLAT, padx=15, pady=8).pack(side="left", padx=10)
        tk.Button(btn_frame, text="Descargar Informe (.txt)", font=self.BUTTON_FONT, bg="#2196F3", fg=self.FG_COLOR, command=lambda: self.descargar_reporte(txt_combo), relief=tk.FLAT, padx=15, pady=8).pack(side="left", padx=10)
        tk.Button(btn_frame, text="Cerrar", font=self.BUTTON_FONT, bg=self.BTN_EXIT_BG, fg=self.FG_COLOR, command=win_combo.destroy, relief=tk.FLAT, padx=15, pady=8).pack(side="left", padx=10)

        self.window.after(100, lambda: self.calcular_mejores_combinaciones(txt_combo))

    def descargar_reporte(self, text_widget):
        content = text_widget.get("1.0", tk.END).strip()
        if not content or "Calculando..." in content:
            messagebox.showwarning("Espera", "Espera a que termine el cálculo antes de descargar.")
            return

        folder_name = "Mejores Combinaciones"
        os.makedirs(folder_name, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(self.loaded_filepath))[0] if self.loaded_filepath else "datos_desconocidos"
        current_files = [f for f in os.listdir(folder_name) if f.startswith("Reporte_No_") and base_name in f and f.endswith(".txt")]
        filename = f"Reporte_No_{len(current_files) + 1}_{base_name}.txt"
        full_path = os.path.join(folder_name, filename)

        try:
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)
            messagebox.showinfo("Informe Guardado", f"Se ha guardado el reporte exitosamente en:\n\n{full_path}")
        except Exception as e:
            messagebox.showerror("Error al guardar", f"No se pudo guardar el archivo:\n{e}")

    def calcular_mejores_combinaciones(self, text_widget):
        text_widget.insert(tk.END, "Calculando... por favor espere.\n\n")
        self.window.update_idletasks()

        selected_source_cols = [self.all_column_names[i] for i, var in enumerate(self.column_vars) if var.get()]
        n_total = len(selected_source_cols)
        if n_total < 2:
            text_widget.insert(tk.END, "Error: Necesitas seleccionar al menos 2 variables en el panel lateral.")
            return

        criterio = self.combo_crit_var.get()
        use_fisher = ("Fisher" in criterio)
        diag_col = next((c for c in self.data_raw.columns if "diagnosis" in str(c).lower()), None)

        if use_fisher and diag_col is None:
            messagebox.showwarning("Columna no encontrada", "El archivo no contiene columna 'diagnosis'. Se usará Máxima Varianza PC1.")
            use_fisher = False

        try:
            cols_needed = list(selected_source_cols) + ([diag_col] if use_fisher else [])
            df_sub = self.data_raw[cols_needed].copy()
            for c in selected_source_cols:
                df_sub[c] = pd.to_numeric(df_sub[c], errors='coerce')
            df_sub = df_sub.dropna()

            data_clean = df_sub[selected_source_cols]
            if use_fisher:
                labels = df_sub[diag_col].astype(str).str.strip().str.upper().values
                mask_m = (labels == 'M')
                mask_b = (labels == 'B')
                if mask_m.sum() == 0 or mask_b.sum() == 0:
                    use_fisher = False
        except Exception as e:
            text_widget.insert(tk.END, f"Error en los datos: {e}")
            return

        base_name = os.path.splitext(os.path.basename(self.loaded_filepath))[0] if self.loaded_filepath else "datos_origen"
        crit_suffix = "Fisher" if use_fisher else "Var"

        text_widget.delete(1.0, tk.END)
        text_widget.insert(tk.END, f"Criterio activo: {criterio}\n")
        text_widget.insert(tk.END, f"Analizando combinaciones posibles desde {n_total} variables base...\n")
        text_widget.insert(tk.END, "-" * 60 + "\n", 'info')

        max_k = min(9, n_total)
        for k in range(2, max_k + 1):
            best_score = -1.0
            best_var_pct = 0.0
            best_cols = None
            combos = list(combinations(selected_source_cols, k))
            if len(combos) > 5000:
                text_widget.insert(tk.END, f"Saltando k={k} (demasiadas combinaciones: {len(combos)})...\n")
                continue

            for cols in combos:
                sub_scaled = StandardScaler().fit_transform(data_clean[list(cols)])
                if use_fisher:
                    n_c = min(2, k)
                    pca = PCA(n_components=n_c)
                    pcs = pca.fit_transform(sub_scaled)
                    var_pct = np.sum(pca.explained_variance_ratio_) * 100

                    # Índice de Separabilidad de Fisher entre Malignos (M) y Benignos (B)
                    j_total = 0.0
                    for d in range(n_c):
                        comp = pcs[:, d]
                        mu_m, var_m = np.mean(comp[mask_m]), np.var(comp[mask_m])
                        mu_b, var_b = np.mean(comp[mask_b]), np.var(comp[mask_b])
                        denom = var_m + var_b
                        if denom > 1e-12:
                            j_total += ((mu_m - mu_b) ** 2) / denom
                    score = j_total
                else:
                    pca = PCA(n_components=1).fit(sub_scaled)
                    var_pct = pca.explained_variance_ratio_[0] * 100
                    score = var_pct

                if score > best_score:
                    best_score = score
                    best_var_pct = var_pct
                    best_cols = cols

            if best_cols:
                record_name = f"{base_name}_{k}Var_{crit_suffix}"
                self.last_found_combos.append({
                    "name": record_name,
                    "source": base_name,
                    "k": k,
                    "retention": round(best_var_pct, 2),
                    "cols": list(best_cols)
                })
                text_widget.insert(tk.END, f"\nMejores {k} Variables:\n", 'header')
                if use_fisher:
                    text_widget.insert(tk.END, f"Separabilidad Fisher (PC1+PC2): {best_score:.4f}  |  Varianza retenida: {best_var_pct:.2f}%\n", 'fisher')
                else:
                    text_widget.insert(tk.END, f"Retención (PC1): {best_var_pct:.2f}%\n")
                text_widget.insert(tk.END, f"Variables: {', '.join(best_cols)}\n", 'var_list')
                text_widget.see(tk.END)
                self.window.update_idletasks()

        text_widget.insert(tk.END, "\n" + "=" * 60 + "\nAnálisis Finalizado.")


if __name__ == "__main__":
    main_root = tk.Tk()
    app = App(main_root)
    main_root.mainloop()