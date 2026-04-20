"""
╔══════════════════════════════════════════════════════════════╗
║         Calculadora Gauss-Jordan 3×3                        ║
║         Interfaz gráfica moderna con CustomTkinter          ║
║                                                              ║
║  Instalación:                                                ║
║    pip install customtkinter                                 ║
║  Ejecución:                                                  ║
║    python gauss_jordan_calculadora.py                        ║
╚══════════════════════════════════════════════════════════════╝
"""

import customtkinter as ctk
from fractions import Fraction
import copy
import sys

# ─────────────────────────────────────────────
#  LÓGICA MATEMÁTICA
# ─────────────────────────────────────────────

def fraction_matrix(mat):
    """Convierte todos los elementos a Fraction para aritmética exacta."""
    return [[Fraction(str(x)) for x in row] for row in mat]

def format_frac(f: Fraction) -> str:
    """Formatea una fracción de forma legible."""
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"

def matrix_to_str(mat, col_labels=None) -> str:
    """Convierte una matriz a string alineado."""
    rows = len(mat)
    cols = len(mat[0])
    cells = [[format_frac(mat[r][c]) for c in range(cols)] for r in range(rows)]
    widths = [max(len(cells[r][c]) for r in range(rows)) for c in range(cols)]
    lines = []
    for r in range(rows):
        parts = [cells[r][c].rjust(widths[c]) for c in range(cols)]
        lines.append("  [ " + "   ".join(parts) + " ]")
    return "\n".join(lines)

def augmented_to_str(mat, n=3) -> str:
    """Muestra la matriz aumentada con barra separadora."""
    rows = len(mat)
    cols = len(mat[0])
    cells = [[format_frac(mat[r][c]) for c in range(cols)] for r in range(rows)]
    w_left  = [max(len(cells[r][c]) for r in range(rows)) for c in range(n)]
    w_right = [max(len(cells[r][c]) for r in range(rows)) for c in range(n, cols)]
    lines = []
    for r in range(rows):
        left  = "  ".join(cells[r][c].rjust(w_left[c])  for c in range(n))
        right = "  ".join(cells[r][c].rjust(w_right[c]) for c in range(n, cols))
        lines.append(f"  [ {left}  |  {right} ]")
    return "\n".join(lines)

# ─────────────────────────────────────────────
#  GAUSS-JORDAN — SISTEMA [A|b]
# ─────────────────────────────────────────────

def gauss_jordan_sistema(A_raw, b_raw):
    """
    Resuelve Ax = b con Gauss-Jordan.
    Devuelve: (tipo, resultado, pasos)
      tipo: 'unica' | 'infinitas' | 'sin_solucion'
      resultado: dict con info según tipo
      pasos: lista de strings descriptivos
    """
    n = 3
    # Construir matriz aumentada con Fractions
    aug = [[Fraction(str(A_raw[r][c])) for c in range(n)] + [Fraction(str(b_raw[r]))]
           for r in range(n)]
    pasos = []

    pasos.append("━━━ Matriz aumentada inicial [A | b] ━━━")
    pasos.append(augmented_to_str(aug))

    pivot_cols = []  # columnas con pivote real

    col = 0
    row = 0
    while row < n and col < n:
        # Buscar pivote no-cero en columna `col` desde fila `row` hacia abajo
        pivot_row = None
        for r in range(row, n):
            if aug[r][col] != 0:
                pivot_row = r
                break

        if pivot_row is None:
            pasos.append(f"\n  → Columna {col+1}: todos los elementos son 0, se omite.")
            col += 1
            continue

        # Intercambiar si es necesario
        if pivot_row != row:
            aug[row], aug[pivot_row] = aug[pivot_row], aug[row]
            pasos.append(f"\n━━━ Intercambio: F{row+1} ↔ F{pivot_row+1} ━━━")
            pasos.append(augmented_to_str(aug))

        # Normalizar fila pivote
        pivot_val = aug[row][col]
        if pivot_val != 1:
            pasos.append(f"\n━━━ Normalizar F{row+1}: F{row+1} ÷ {format_frac(pivot_val)} ━━━")
            aug[row] = [x / pivot_val for x in aug[row]]
            pasos.append(augmented_to_str(aug))

        pivot_cols.append(col)

        # Eliminar en todas las demás filas
        changed = False
        for r in range(n):
            if r == row:
                continue
            factor = aug[r][col]
            if factor == 0:
                continue
            changed = True
            sign = "-" if factor > 0 else "+"
            abs_f = abs(factor)
            fstr = format_frac(abs_f)
            op = f"F{r+1} = F{r+1} {sign} {fstr}·F{row+1}" if abs_f != 1 else f"F{r+1} = F{r+1} {sign} F{row+1}"
            aug[r] = [aug[r][c] - factor * aug[row][c] for c in range(n + 1)]

        if changed:
            pasos.append(f"\n━━━ Eliminar col {col+1} en otras filas ━━━")
            pasos.append(augmented_to_str(aug))

        row += 1
        col += 1

    # ── Clasificar resultado ──
    # Detectar filas inconsistentes [0 0 0 | k≠0]
    for r in range(n):
        if all(aug[r][c] == 0 for c in range(n)) and aug[r][n] != 0:
            pasos.append("\n━━━ Resultado ━━━")
            pasos.append(f"  Fila {r+1}: [ 0  0  0 | {format_frac(aug[r][n])} ]")
            pasos.append("  → Esto significa 0 = k ≠ 0 → contradicción.")
            return "sin_solucion", {}, pasos

    # Rango de A y [A|b]
    rango_A  = sum(1 for r in range(n) if any(aug[r][c] != 0 for c in range(n)))
    rango_Ab = sum(1 for r in range(n) if any(aug[r][c] != 0 for c in range(n + 1)))

    if rango_A < rango_Ab:
        return "sin_solucion", {}, pasos

    if rango_A == n:
        # Solución única
        x = [aug[r][n] for r in range(n)]
        pasos.append("\n━━━ Matriz reducida final ━━━")
        pasos.append(augmented_to_str(aug))
        return "unica", {"x": x}, pasos
    else:
        # Infinitas soluciones
        pasos.append("\n━━━ Matriz reducida final ━━━")
        pasos.append(augmented_to_str(aug))
        # Identificar variables libres
        variables_libres = [c for c in range(n) if c not in pivot_cols]
        return "infinitas", {
            "pivot_cols": pivot_cols,
            "variables_libres": variables_libres,
            "aug_final": aug
        }, pasos

# ─────────────────────────────────────────────
#  GAUSS-JORDAN — MATRIZ INVERSA
# ─────────────────────────────────────────────

def gauss_jordan_inversa(A_raw):
    """
    Calcula la inversa de A por Gauss-Jordan.
    Devuelve: (invertible: bool, inversa o None, pasos)
    """
    n = 3
    # Matriz aumentada [A | I]
    aug = [[Fraction(str(A_raw[r][c])) for c in range(n)] +
           [Fraction(1 if r == c else 0) for c in range(n)]
           for r in range(n)]
    pasos = []
    pasos.append("━━━ Matriz aumentada inicial [A | I] ━━━")
    pasos.append(augmented_to_str(aug, n))

    for col in range(n):
        # Buscar pivote
        pivot_row = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            pasos.append(f"\n  → Col {col+1} sin pivote: A es singular (det = 0).")
            return False, None, pasos

        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
            pasos.append(f"\n━━━ Intercambio: F{col+1} ↔ F{pivot_row+1} ━━━")
            pasos.append(augmented_to_str(aug, n))

        pivot_val = aug[col][col]
        if pivot_val != 1:
            pasos.append(f"\n━━━ Normalizar F{col+1}: F{col+1} ÷ {format_frac(pivot_val)} ━━━")
            aug[col] = [x / pivot_val for x in aug[col]]
            pasos.append(augmented_to_str(aug, n))

        changed = False
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0:
                continue
            changed = True
            aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]

        if changed:
            pasos.append(f"\n━━━ Eliminar col {col+1} en otras filas ━━━")
            pasos.append(augmented_to_str(aug, n))

    inversa = [[aug[r][n + c] for c in range(n)] for r in range(n)]
    pasos.append("\n━━━ Matriz reducida final [I | A⁻¹] ━━━")
    pasos.append(augmented_to_str(aug, n))
    return True, inversa, pasos

# ─────────────────────────────────────────────
#  DETERMINANTE (Expansión por cofactores)
# ─────────────────────────────────────────────

def determinante_3x3(A):
    """Calcula determinante usando Fractions."""
    a = [[Fraction(str(A[r][c])) for c in range(3)] for r in range(3)]
    det = (a[0][0] * (a[1][1]*a[2][2] - a[1][2]*a[2][1])
         - a[0][1] * (a[1][0]*a[2][2] - a[1][2]*a[2][0])
         + a[0][2] * (a[1][0]*a[2][1] - a[1][1]*a[2][0]))
    return det

# ─────────────────────────────────────────────
#  INTERFAZ GRÁFICA
# ─────────────────────────────────────────────

COLORES = {
    "bg":          "#0f0f13",
    "surface":     "#1a1a24",
    "surface2":    "#22222f",
    "border":      "#2e2e42",
    "accent":      "#7c6af7",
    "accent2":     "#5b4fe0",
    "teal":        "#2dd4bf",
    "success":     "#22c55e",
    "warning":     "#f59e0b",
    "danger":      "#ef4444",
    "text":        "#f1f0ff",
    "text_dim":    "#8b8aa8",
    "text_muted":  "#4a4a6a",
}

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Calculadora Gauss-Jordan 3×3")
        self.geometry("1100x780")
        self.minsize(920, 680)
        self.configure(fg_color=COLORES["bg"])

        self._build_ui()

    # ── UI principal ──────────────────────────────
    def _build_ui(self):
        # Título
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=28, pady=(22, 4))

        ctk.CTkLabel(
            header, text="Gauss-Jordan  3×3",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=COLORES["text"]
        ).pack(side="left")

        ctk.CTkLabel(
            header, text="calculadora matricial",
            font=ctk.CTkFont(size=13),
            text_color=COLORES["text_dim"]
        ).pack(side="left", padx=(10, 0), pady=(6, 0))

        # Selector de modo
        mode_bar = ctk.CTkFrame(self, fg_color=COLORES["surface"], corner_radius=12)
        mode_bar.pack(fill="x", padx=28, pady=(6, 14))

        self.mode_var = ctk.StringVar(value="sistema")
        modes = [
            ("Sistema Ax = b", "sistema"),
            ("Matriz Inversa", "inversa"),
            ("Determinante",   "determinante"),
        ]
        for label, val in modes:
            btn = ctk.CTkRadioButton(
                mode_bar, text=label, variable=self.mode_var, value=val,
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color=COLORES["text"],
                fg_color=COLORES["accent"],
                border_color=COLORES["border"],
                hover_color=COLORES["accent2"],
                command=self._on_mode_change
            )
            btn.pack(side="left", padx=18, pady=10)

        # Layout principal: izquierda (entradas) + derecha (resultados)
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=28, pady=0)
        main.columnconfigure(0, weight=0)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # Panel izquierdo
        self.left_panel = ctk.CTkFrame(
            main, fg_color=COLORES["surface"],
            corner_radius=16, width=370
        )
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=0)
        self.left_panel.pack_propagate(False)

        # Panel derecho
        self.right_panel = ctk.CTkFrame(
            main, fg_color=COLORES["surface"],
            corner_radius=16
        )
        self.right_panel.grid(row=0, column=1, sticky="nsew", pady=0)

        self._build_left_panel()
        self._build_right_panel()

    # ── Panel izquierdo ──────────────────────────
    def _build_left_panel(self):
        for w in self.left_panel.winfo_children():
            w.destroy()

        ctk.CTkLabel(
            self.left_panel,
            text="Matriz A  (coeficientes)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORES["accent"]
        ).pack(pady=(20, 6), padx=20, anchor="w")

        ctk.CTkLabel(
            self.left_panel,
            text="Acepta enteros, decimales y fracciones (ej: 1/3)",
            font=ctk.CTkFont(size=11),
            text_color=COLORES["text_dim"]
        ).pack(padx=20, anchor="w")

        # Encabezados de columnas
        hdr = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(10, 2))
        ctk.CTkLabel(hdr, text="", width=22).pack(side="left")
        for h in ["x₁", "x₂", "x₃"]:
            ctk.CTkLabel(
                hdr, text=h, width=74,
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=COLORES["teal"]
            ).pack(side="left", padx=3)

        # Entradas de la matriz A
        self.entries_A = []
        for i in range(3):
            row_f = ctk.CTkFrame(self.left_panel, fg_color="transparent")
            row_f.pack(fill="x", padx=20, pady=3)
            ctk.CTkLabel(
                row_f, text=f"F{i+1}", width=22,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=COLORES["text_dim"]
            ).pack(side="left")
            row_entries = []
            for j in range(3):
                e = ctk.CTkEntry(
                    row_f, width=74, height=38,
                    font=ctk.CTkFont(size=14),
                    fg_color=COLORES["surface2"],
                    border_color=COLORES["border"],
                    text_color=COLORES["text"],
                    corner_radius=8
                )
                e.pack(side="left", padx=3)
                e.insert(0, "0")
                row_entries.append(e)
            self.entries_A.append(row_entries)

        # Vector b (solo en modo sistema)
        self.b_section = ctk.CTkFrame(self.left_panel, fg_color="transparent")

        ctk.CTkLabel(
            self.b_section,
            text="Vector b  (términos independientes)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORES["accent"]
        ).pack(pady=(16, 6), padx=0, anchor="w")

        self.entries_b = []
        for i in range(3):
            row_f = ctk.CTkFrame(self.b_section, fg_color="transparent")
            row_f.pack(fill="x", pady=3)
            ctk.CTkLabel(
                row_f, text=f"b{i+1}", width=22,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=COLORES["text_dim"]
            ).pack(side="left")
            e = ctk.CTkEntry(
                row_f, width=74, height=38,
                font=ctk.CTkFont(size=14),
                fg_color=COLORES["surface2"],
                border_color=COLORES["border"],
                text_color=COLORES["text"],
                corner_radius=8
            )
            e.pack(side="left", padx=3)
            e.insert(0, "0")
            self.entries_b.append(e)

        if self.mode_var.get() == "sistema":
            self.b_section.pack(fill="x", padx=20)

        # Matrices de ejemplo
        ctk.CTkLabel(
            self.left_panel,
            text="Ejemplos rápidos",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORES["accent"]
        ).pack(pady=(18, 6), padx=20, anchor="w")

        examples_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        examples_frame.pack(fill="x", padx=20)

        ejemplos = self._get_ejemplos()
        for i, (label, A, b) in enumerate(ejemplos):
            btn = ctk.CTkButton(
                examples_frame, text=label,
                width=148, height=30,
                font=ctk.CTkFont(size=11),
                fg_color=COLORES["surface2"],
                hover_color=COLORES["border"],
                text_color=COLORES["text_dim"],
                corner_radius=8,
                command=lambda A=A, b=b: self._cargar_ejemplo(A, b)
            )
            btn.grid(row=i//2, column=i%2, padx=3, pady=3)

        # Botones de acción
        btn_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        btn_frame.pack(fill="x", padx=20, pady=(18, 20))

        ctk.CTkButton(
            btn_frame, text="Calcular",
            height=42,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color=COLORES["accent"],
            hover_color=COLORES["accent2"],
            corner_radius=10,
            command=self._calcular
        ).pack(fill="x", pady=(0, 8))

        ctk.CTkButton(
            btn_frame, text="Limpiar",
            height=36,
            font=ctk.CTkFont(size=13),
            fg_color=COLORES["surface2"],
            hover_color=COLORES["border"],
            text_color=COLORES["text_dim"],
            corner_radius=10,
            command=self._limpiar
        ).pack(fill="x")

    # ── Panel derecho ─────────────────────────────
    def _build_right_panel(self):
        for w in self.right_panel.winfo_children():
            w.destroy()

        ctk.CTkLabel(
            self.right_panel,
            text="Resultado",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORES["accent"]
        ).pack(pady=(20, 8), padx=20, anchor="w")

        self.result_text = ctk.CTkTextbox(
            self.right_panel,
            font=ctk.CTkFont(family="Courier", size=13),
            fg_color=COLORES["surface2"],
            text_color=COLORES["text"],
            border_color=COLORES["border"],
            border_width=1,
            corner_radius=12,
            wrap="none",
            scrollbar_button_color=COLORES["border"],
            scrollbar_button_hover_color=COLORES["accent"]
        )
        self.result_text.pack(fill="both", expand=True, padx=20, pady=(0, 8))

        ctk.CTkLabel(
            self.right_panel,
            text="Pasos detallados",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORES["accent"]
        ).pack(pady=(4, 6), padx=20, anchor="w")

        self.steps_text = ctk.CTkTextbox(
            self.right_panel,
            font=ctk.CTkFont(family="Courier", size=12),
            fg_color=COLORES["surface2"],
            text_color=COLORES["text_dim"],
            border_color=COLORES["border"],
            border_width=1,
            corner_radius=12,
            wrap="none",
            height=260,
            scrollbar_button_color=COLORES["border"],
            scrollbar_button_hover_color=COLORES["accent"]
        )
        self.steps_text.pack(fill="x", padx=20, pady=(0, 20))

        self._mostrar_bienvenida()

    # ── Bienvenida ────────────────────────────────
    def _mostrar_bienvenida(self):
        msg = (
            "  Bienvenido a la calculadora Gauss-Jordan 3×3\n"
            "  ─────────────────────────────────────────────\n\n"
            "  Modos disponibles:\n\n"
            "  ▸ Sistema Ax = b\n"
            "    Resuelve un sistema de 3 ecuaciones con 3 incógnitas.\n"
            "    Detecta: solución única, infinitas soluciones\n"
            "    o sistema incompatible (sin solución).\n\n"
            "  ▸ Matriz Inversa\n"
            "    Calcula A⁻¹ si existe.\n"
            "    Detecta si A es singular (det = 0).\n\n"
            "  ▸ Determinante\n"
            "    Calcula det(A) de forma exacta.\n\n"
            "  Ingresa los valores en la matriz y pulsa Calcular."
        )
        self._write_result(msg)

    # ── Cambio de modo ────────────────────────────
    def _on_mode_change(self):
        mode = self.mode_var.get()
        if mode == "sistema":
            self.b_section.pack(fill="x", padx=20)
        else:
            self.b_section.pack_forget()
        self._mostrar_bienvenida()
        self._write_steps("")

    # ── Leer entradas ─────────────────────────────
    def _leer_A(self):
        A = []
        for i in range(3):
            row = []
            for j in range(3):
                val = self.entries_A[i][j].get().strip()
                try:
                    row.append(Fraction(val))
                except Exception:
                    raise ValueError(f"Valor inválido en A[{i+1},{j+1}]: '{val}'")
            A.append(row)
        return A

    def _leer_b(self):
        b = []
        for i in range(3):
            val = self.entries_b[i].get().strip()
            try:
                b.append(Fraction(val))
            except Exception:
                raise ValueError(f"Valor inválido en b{i+1}: '{val}'")
        return b

    # ── Calcular ──────────────────────────────────
    def _calcular(self):
        try:
            A = self._leer_A()
        except ValueError as e:
            self._write_result(f"  Error de entrada:\n  {e}")
            return

        mode = self.mode_var.get()

        if mode == "sistema":
            try:
                b = self._leer_b()
            except ValueError as e:
                self._write_result(f"  Error de entrada:\n  {e}")
                return
            self._resolver_sistema(A, b)

        elif mode == "inversa":
            self._resolver_inversa(A)

        elif mode == "determinante":
            self._resolver_determinante(A)

    # ── Resolver: Sistema ─────────────────────────
    def _resolver_sistema(self, A, b):
        tipo, resultado, pasos = gauss_jordan_sistema(A, b)
        det = determinante_3x3(A)

        if tipo == "sin_solucion":
            txt = (
                "  ╔══════════════════════════════════════╗\n"
                "  ║   SISTEMA SIN SOLUCIÓN               ║\n"
                "  ╚══════════════════════════════════════╝\n\n"
                "  El sistema es INCOMPATIBLE.\n\n"
                "  Una fila condujo a la contradicción:\n"
                "      0 = k  (con k ≠ 0)\n\n"
                "  Esto ocurre cuando las ecuaciones se\n"
                "  contradicen entre sí (planos paralelos\n"
                "  sin punto en común).\n\n"
                f"  det(A) = {format_frac(det)}"
            )

        elif tipo == "unica":
            x = resultado["x"]
            xs = [format_frac(xi) for xi in x]
            maxw = max(len(s) for s in xs)
            txt = (
                "  ╔══════════════════════════════════════╗\n"
                "  ║   SOLUCIÓN ÚNICA                     ║\n"
                "  ╚══════════════════════════════════════╝\n\n"
            )
            for i, (xi, s) in enumerate(zip(x, xs)):
                txt += f"  x{i+1}  =  {s.rjust(maxw)}"
                # Agregar valor decimal si no es entero
                if xi.denominator != 1:
                    txt += f"   ≈  {float(xi):.6f}"
                txt += "\n"
            txt += (
                f"\n  Verificación:\n"
            )
            for i in range(3):
                lhs = sum(A[i][j] * x[j] for j in range(3))
                txt += f"  Eq.{i+1}:  {format_frac(lhs)}  {'✓' if lhs == b[i] else '✗'}\n"
            txt += f"\n  det(A) = {format_frac(det)}"

        else:  # infinitas
            pcs  = resultado["pivot_cols"]
            libr = resultado["variables_libres"]
            aug  = resultado["aug_final"]
            txt = (
                "  ╔══════════════════════════════════════╗\n"
                "  ║   INFINITAS SOLUCIONES               ║\n"
                "  ╚══════════════════════════════════════╝\n\n"
                f"  Rango de A = {len(pcs)}  (< 3)\n\n"
            )
            if libr:
                vl = ", ".join(f"x{c+1}" for c in libr)
                txt += f"  Variable(s) libre(s): {vl}\n\n"
                txt += "  Solución paramétrica:\n"
                for c in libr:
                    txt += f"    x{c+1} = t{libr.index(c)+1}  (parámetro libre)\n"
                txt += "\n  Variables dependientes:\n"
                for r, pc in enumerate(pcs):
                    expr = format_frac(aug[r][3])
                    for lc in libr:
                        coef = aug[r][lc]
                        if coef != 0:
                            s = "-" if coef > 0 else "+"
                            expr += f" {s} {format_frac(abs(coef))}·t{libr.index(lc)+1}"
                    txt += f"    x{pc+1} = {expr}\n"
            txt += f"\n  det(A) = {format_frac(det)}"

        self._write_result(txt)
        self._write_steps("\n".join(pasos))

    # ── Resolver: Inversa ─────────────────────────
    def _resolver_inversa(self, A):
        det = determinante_3x3(A)
        invertible, inv, pasos = gauss_jordan_inversa(A)

        if not invertible:
            txt = (
                "  ╔══════════════════════════════════════╗\n"
                "  ║   MATRIZ SINGULAR — NO INVERTIBLE    ║\n"
                "  ╚══════════════════════════════════════╝\n\n"
                f"  det(A) = {format_frac(det)} = 0\n\n"
                "  Una matriz es invertible sólo si\n"
                "  su determinante es distinto de cero.\n\n"
                "  Causas posibles:\n"
                "  • Filas o columnas linealmente dependientes\n"
                "  • Fila de puros ceros\n"
                "  • Una fila es combinación de las otras"
            )
        else:
            txt = (
                "  ╔══════════════════════════════════════╗\n"
                "  ║   MATRIZ INVERSA A⁻¹                 ║\n"
                "  ╚══════════════════════════════════════╝\n\n"
            )
            txt += "  A⁻¹ =\n"
            txt += matrix_to_str(inv) + "\n\n"

            # Verificar A·A⁻¹ = I
            n = 3
            producto = [
                [sum(Fraction(str(A[r][k])) * inv[k][c] for k in range(n))
                 for c in range(n)]
                for r in range(n)
            ]
            es_identidad = all(
                producto[r][c] == (1 if r == c else 0)
                for r in range(n) for c in range(n)
            )
            txt += f"  Verificación A·A⁻¹ = I:  {'✓ correcto' if es_identidad else '✗ revisar'}\n"
            txt += f"  det(A) = {format_frac(det)}\n"
            txt += f"  det(A⁻¹) = {format_frac(Fraction(1, 1) / det)}"

        self._write_result(txt)
        self._write_steps("\n".join(pasos))

    # ── Resolver: Determinante ────────────────────
    def _resolver_determinante(self, A):
        det = determinante_3x3(A)
        Af = fraction_matrix(A)

        # Expansión cofactores manual para mostrar
        a = Af
        c00 = a[1][1]*a[2][2] - a[1][2]*a[2][1]
        c01 = a[1][0]*a[2][2] - a[1][2]*a[2][0]
        c02 = a[1][0]*a[2][1] - a[1][1]*a[2][0]

        txt = (
            "  ╔══════════════════════════════════════╗\n"
            "  ║   DETERMINANTE                       ║\n"
            "  ╚══════════════════════════════════════╝\n\n"
            "  Expansión por la primera fila:\n\n"
            f"  det(A) = {format_frac(a[0][0])}·({format_frac(a[1][1])}·{format_frac(a[2][2])} - {format_frac(a[1][2])}·{format_frac(a[2][1])})\n"
            f"         - {format_frac(a[0][1])}·({format_frac(a[1][0])}·{format_frac(a[2][2])} - {format_frac(a[1][2])}·{format_frac(a[2][0])})\n"
            f"         + {format_frac(a[0][2])}·({format_frac(a[1][0])}·{format_frac(a[2][1])} - {format_frac(a[1][1])}·{format_frac(a[2][0])})\n\n"
            f"       = {format_frac(a[0][0])}·({format_frac(c00)})\n"
            f"         - {format_frac(a[0][1])}·({format_frac(c01)})\n"
            f"         + {format_frac(a[0][2])}·({format_frac(c02)})\n\n"
            f"       = {format_frac(a[0][0]*c00)} - {format_frac(a[0][1]*c01)} + {format_frac(a[0][2]*c02)}\n\n"
            f"  det(A) = {format_frac(det)}"
        )
        if det.denominator != 1:
            txt += f"   ≈  {float(det):.6f}"
        txt += "\n\n"

        if det == 0:
            txt += "  La matriz es SINGULAR (no invertible).\n"
            txt += "  Las filas son linealmente dependientes."
        elif det == 1 or det == -1:
            txt += "  La matriz es unimodular (|det| = 1).\n"
            txt += "  Es invertible y su inversa tiene enteros."
        else:
            txt += "  La matriz es INVERTIBLE (det ≠ 0)."

        pasos_txt = (
            "  Determinante calculado por expansión de cofactores\n"
            "  a lo largo de la primera fila.\n\n"
            f"  Menor M₁₁ = {format_frac(c00)}\n"
            f"  Menor M₁₂ = {format_frac(c01)}\n"
            f"  Menor M₁₃ = {format_frac(c02)}\n"
        )
        self._write_result(txt)
        self._write_steps(pasos_txt)

    # ── Helpers UI ────────────────────────────────
    def _write_result(self, text):
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", text)
        self.result_text.configure(state="disabled")

    def _write_steps(self, text):
        self.steps_text.configure(state="normal")
        self.steps_text.delete("1.0", "end")
        self.steps_text.insert("1.0", text)
        self.steps_text.configure(state="disabled")

    def _limpiar(self):
        for i in range(3):
            for j in range(3):
                self.entries_A[i][j].delete(0, "end")
                self.entries_A[i][j].insert(0, "0")
            self.entries_b[i].delete(0, "end")
            self.entries_b[i].insert(0, "0")
        self._mostrar_bienvenida()
        self._write_steps("")

    def _cargar_ejemplo(self, A, b):
        for i in range(3):
            for j in range(3):
                self.entries_A[i][j].delete(0, "end")
                self.entries_A[i][j].insert(0, str(A[i][j]))
            self.entries_b[i].delete(0, "end")
            self.entries_b[i].insert(0, str(b[i]))

    def _get_ejemplos(self):
        """Devuelve ejemplos según el modo actual."""
        mode = self.mode_var.get()
        if mode == "sistema":
            return [
                ("Solución única",
                 [[2, 1, 0], [1, 3, 1], [0, 1, 2]], [5, 10, 7]),
                ("Sin solución",
                 [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [1, 2, 4]),
                ("Inf. soluciones",
                 [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [6, 15, 24]),
                ("Con fracciones",
                 [["1/2", 1, 0], [1, "1/3", 1], [0, 1, 2]], [3, 4, 5]),
            ]
        elif mode == "inversa":
            return [
                ("Invertible",
                 [[2, 1, 0], [1, 3, 1], [0, 1, 2]], [0, 0, 0]),
                ("Singular",
                 [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [0, 0, 0]),
                ("Identidad",
                 [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]),
                ("Con negat.",
                 [[-1, 2, 0], [3, -4, 1], [0, 1, -2]], [0, 0, 0]),
            ]
        else:
            return [
                ("Det = 0",
                 [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [0, 0, 0]),
                ("Det ≠ 0",
                 [[2, 1, 0], [1, 3, 1], [0, 1, 2]], [0, 0, 0]),
                ("Identidad",
                 [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]),
                ("Negativos",
                 [[-2, 1, 3], [4, -1, 2], [1, 5, -3]], [0, 0, 0]),
            ]


# ─────────────────────────────────────────────
#  PUNTO DE ENTRADA
# ─────────────────────────────────────────────
if __name__ == "__main__":
    try:
        import customtkinter
    except ImportError:
        print("┌─────────────────────────────────────────────────┐")
        print("│  Falta instalar CustomTkinter.                  │")
        print("│  Ejecuta en tu terminal:                        │")
        print("│                                                  │")
        print("│     pip install customtkinter                   │")
        print("│                                                  │")
        print("│  Luego vuelve a correr este archivo.            │")
        print("└─────────────────────────────────────────────────┘")
        sys.exit(1)

    app = App()
    app.mainloop()