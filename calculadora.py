"""
calculadora.py
==============
Aplicacion de escritorio -- Calculadora Gauss-Jordan 3x3.

Ventana flotante con tema oscuro moderno usando customtkinter.
El calculo matematico se realiza con numpy y sympy a traves
del modulo gauss_jordan.py.

Librerias utilizadas:
    - customtkinter: interfaz grafica moderna con tema oscuro nativo
    - tkinter: base de la GUI (libreria estandar, requerida por customtkinter)
    - numpy: operaciones matriciales (via gauss_jordan.py)
    - sympy: matematica simbolica (via gauss_jordan.py)
    - fractions: fracciones racionales (via gauss_jordan.py)
    - os, sys: gestion del sistema
    - textwrap: formateo de texto largo

"""

# --- Importaciones ---

# customtkinter es una libreria que extiende tkinter con un aspecto
# visual moderno (bordes redondeados, tema oscuro, colores personalizables).
# Se usa como "ctk" por comodidad.
import customtkinter as ctk

# tkinter es la libreria estandar de Python para interfaces graficas.
# customtkinter la usa internamente, pero necesitamos importar tkinter
# directamente para usar el Canvas (que customtkinter no reemplaza).
import tkinter as tk
from tkinter import font as tkfont

# os y sys se usan para operaciones del sistema operativo (rutas, etc.)
import os
import sys

# textwrap permite formatear texto largo en lineas de ancho controlado
import textwrap

# Importamos las funciones y datos que necesitamos del modulo gauss_jordan.py:
#   - resolver_sistema: funcion principal que ejecuta Gauss-Jordan
#   - verificar_solucion_numpy: funcion para comprobar la solucion
#   - formato_numero: convierte numeros a texto legible (enteros, fracciones)
#   - EJEMPLOS: diccionario con los 3 sistemas de ejemplo predefinidos
from gauss_jordan import (
    resolver_sistema,
    verificar_solucion_numpy,
    formato_numero,
    EJEMPLOS
)


# ---------------------------------------------------------------------------
# Paleta de colores (tema oscuro, acentos naranjas)
# ---------------------------------------------------------------------------
# Todos los colores de la interfaz estan centralizados en este diccionario.
# Esto permite cambiar el aspecto visual completo modificando un solo lugar.
# Los colores siguen la convencion de temas oscuros: fondos con tonos muy
# oscuros, texto en tonos claros, y acentos en naranja para resaltar.

COLORS = {
    'bg':           '#0d1117',   # fondo principal (el mas oscuro)
    'card':         '#161b22',   # fondo de tarjetas (ligeramente mas claro)
    'card_border':  '#21262d',   # borde de tarjetas
    'surface':      '#0d1117',   # inputs y superficies hundidas
    'text':         '#c9d1d9',   # texto normal (gris claro)
    'text_bright':  '#e6edf3',   # texto destacado (casi blanco)
    'text_dim':     '#8b949e',   # texto secundario (gris medio)
    'text_muted':   '#484f58',   # texto muy sutil (para separadores, decoracion)
    'accent':       '#d4943a',   # naranja principal (color de acento)
    'accent_hover': '#e8a838',   # naranja mas claro (cuando el raton pasa encima)
    'green':        '#238636',   # verde para indicar exito
    'green_text':   '#3fb950',   # texto verde
    'red':          '#da3633',   # rojo para indicar error
    'red_text':     '#f85149',   # texto rojo
    'input_border': '#30363d',   # borde de campos de entrada
    'separator':    '#21262d',   # lineas divisorias horizontales
    'hl_bg':        '#2a2217',   # fondo de celdas resaltadas en la matriz
}


# ---------------------------------------------------------------------------
# Configuracion de customtkinter
# ---------------------------------------------------------------------------
# Estas dos lineas configuran el aspecto global de customtkinter.
# "dark" activa el tema oscuro, y "dark-blue" es el tema base de colores
# (que luego sobreescribimos con nuestra paleta COLORS).

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


# ---------------------------------------------------------------------------
# Clase principal: CalculadoraApp
# ---------------------------------------------------------------------------
# Esta clase es la ventana completa de la aplicacion. Hereda de ctk.CTk,
# que es el equivalente de tkinter.Tk pero con las mejoras visuales de
# customtkinter. Contiene toda la interfaz: inputs, botones, area de
# resultados, y la logica para conectar la interfaz con el modulo solver.
#
# La estructura de la interfaz es vertical (de arriba a abajo):
#   1. Header (titulo y descripcion)
#   2. Instrucciones (formato de entrada)
#   3. Ejemplos (botones para cargar sistemas predefinidos)
#   4. Ecuaciones (campos de entrada para coeficientes)
#   5. Resultados (se genera dinamicamente al resolver)
#   6. Footer (nota educativa)

class CalculadoraApp(ctk.CTk):
    """
    Ventana principal de la calculadora Gauss-Jordan 3x3.
    Interfaz de escritorio con tema oscuro y acentos naranjas.
    """

    def __init__(self):
        # Llamar al constructor de ctk.CTk (inicializa la ventana base)
        super().__init__()

        # --- Configurar propiedades de la ventana ---
        self.title("Calculadora Gauss-Jordan 3x3")
        # Tamano inicial de la ventana (ancho x alto en pixeles)
        self.geometry("920x740")
        # Tamano minimo permitido (para que no se encoja demasiado)
        self.minsize(780, 600)
        # Color de fondo de la ventana
        self.configure(fg_color=COLORS['bg'])

        # --- Centrar la ventana en la pantalla del usuario ---
        # update_idletasks() fuerza la actualizacion del layout para obtener
        # las dimensiones reales de la pantalla
        self.update_idletasks()
        w, h = 920, 740
        # Calculamos las coordenadas x, y para que la ventana quede centrada
        x = (self.winfo_screenwidth() // 2) - (w // 2)
        y = (self.winfo_screenheight() // 2) - (h // 2)
        self.geometry(f"{w}x{h}+{x}+{y}")

        # Inicializar las fuentes tipograficas
        self._init_fonts()

        # Diccionario donde se almacenan todos los campos de entrada (inputs).
        # Las claves son strings como "a11", "a12", "b1", etc.
        # Los valores son los widgets CTkEntry correspondientes.
        self.inputs = {}

        # Construir toda la interfaz grafica
        self._build_ui()

    # ===================================================================
    # INICIALIZACION DE FUENTES
    # ===================================================================

    def _init_fonts(self):
        """
        Define todas las fuentes usadas en la interfaz.

        Se crean como atributos de la instancia para reutilizarlas en
        los distintos widgets. CTkFont es el equivalente de tkinter.font
        pero adaptado a customtkinter.

        Se usan dos familias principales:
            - "Segoe UI": para textos normales (limpia y legible)
            - "Consolas": monoespaciada, para numeros y operaciones matematicas
              (todos los caracteres tienen el mismo ancho, alineando la matriz)
        """
        self.font_title    = ctk.CTkFont(family="Segoe UI", size=22, weight="bold")
        self.font_subtitle = ctk.CTkFont(family="Segoe UI", size=13)
        self.font_section  = ctk.CTkFont(family="Consolas", size=12, weight="bold")
        self.font_body     = ctk.CTkFont(family="Segoe UI", size=13)
        self.font_small    = ctk.CTkFont(family="Segoe UI", size=12)
        self.font_mono     = ctk.CTkFont(family="Consolas", size=13)
        self.font_mono_sm  = ctk.CTkFont(family="Consolas", size=12)
        self.font_var      = ctk.CTkFont(family="Segoe UI", size=14, weight="bold")
        self.font_btn      = ctk.CTkFont(family="Segoe UI", size=14, weight="bold")
        self.font_badge    = ctk.CTkFont(family="Consolas", size=11, weight="bold")
        self.font_paso_t   = ctk.CTkFont(family="Segoe UI", size=13, weight="bold")
        self.font_result_t = ctk.CTkFont(family="Segoe UI", size=15, weight="bold")
        self.font_cell     = ctk.CTkFont(family="Consolas", size=14)

    # ===================================================================
    # CONSTRUCCION DE LA INTERFAZ
    # ===================================================================
    # La interfaz se construye por partes: header, instrucciones, ejemplos,
    # ecuaciones, resultados y footer. Cada seccion tiene su propio metodo
    # _build_xxx() para mantener el codigo organizado.

    def _build_ui(self):
        """
        Construye toda la interfaz de la ventana.

        Crea un frame scrollable (con barra de desplazamiento) que contiene
        todos los componentes. El scroll es necesario porque los pasos del
        procedimiento pueden ser largos y ocupar mas espacio del visible.
        """
        # Frame scrollable: es el contenedor principal con barra de scroll.
        # Todo lo que se agrega dentro de este frame puede desplazarse
        # verticalmente si el contenido excede el tamano de la ventana.
        self.main_scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=COLORS['bg'],
            scrollbar_button_color=COLORS['card_border'],
            scrollbar_button_hover_color=COLORS['accent']
        )
        self.main_scroll.pack(fill="both", expand=True, padx=0, pady=0)

        # Contenedor interno: agrega margenes laterales al contenido.
        # "transparent" hace que herede el color del padre (main_scroll).
        self.content = ctk.CTkFrame(self.main_scroll, fg_color="transparent")
        self.content.pack(fill="x", expand=True, padx=32, pady=(32, 40))

        # Construir cada seccion de la interfaz en orden
        self._build_header()
        self._build_instrucciones()
        self._build_ejemplos()
        self._build_ecuaciones()

        # Area de resultados: inicialmente vacia, se llena al resolver.
        # Los widgets de resultado se crean dinamicamente y se colocan aqui.
        self.resultado_frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self.resultado_frame.pack(fill="x", pady=(0, 0))

        self._build_footer()

    def _build_header(self):
        """
        Construye el header de la ventana con barra naranja, titulo y descripcion.

        La barra vertical naranja a la izquierda del titulo es un elemento
        puramente decorativo que da identidad visual a la aplicacion.
        Incluye un boton de "Ayuda" en la esquina superior derecha.
        """
        header = ctk.CTkFrame(self.content, fg_color="transparent")
        header.pack(fill="x", pady=(0, 28))

        # Fila horizontal superior: barra + titulo + boton de ayuda
        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", pady=(0, 8))

        # Barra vertical naranja decorativa (4px de ancho, 32px de alto)
        bar = ctk.CTkFrame(row, fg_color=COLORS['accent'], width=4, height=32,
                           corner_radius=2)
        bar.pack(side="left", padx=(0, 12))
        bar.pack_propagate(False)  # Evitar que el frame se redimensione

        # Titulo principal (lado izquierdo)
        title = ctk.CTkLabel(row, text="Calculadora Gauss-Jordan 3x3",
                             font=self.font_title, text_color=COLORS['text_bright'])
        title.pack(side="left")

        # Boton de ayuda (lado derecho) - comando que abre el manual
        btn_ayuda = ctk.CTkButton(
            row, text="? Ayuda", font=self.font_small,
            fg_color=COLORS['accent'], hover_color=COLORS['accent_hover'],
            text_color=COLORS['bg'], corner_radius=6,
            height=32, width=100,
            command=self._mostrar_manual
        )
        btn_ayuda.pack(side="right", padx=(0, 0))

        # Descripcion breve debajo del titulo
        desc = ctk.CTkLabel(
            header,
            text="Resuelve sistemas de 3 ecuaciones lineales con 3 incognitas "
                 "mostrando el procedimiento completo paso a paso.",
            font=self.font_subtitle, text_color=COLORS['text_dim'],
            anchor="w", justify="left"
        )
        desc.pack(fill="x", pady=(0, 0), padx=(16, 0))

    def _build_instrucciones(self):
        """
        Tarjeta de instrucciones que muestra el formato de ecuacion esperado.

        Explica al usuario como debe ingresar los coeficientes y muestra
        un ejemplo del formato "a1*x + a2*y + a3*z = b" dentro de un
        recuadro con fuente monoespaciada.
        """
        # Crear una tarjeta (frame con fondo oscuro y borde)
        card = self._make_card(self.content)

        # Titulo de la tarjeta
        lbl_title = ctk.CTkLabel(card, text="Instrucciones",
                                 font=ctk.CTkFont(family="Segoe UI", size=16, weight="bold"),
                                 text_color=COLORS['text_bright'], anchor="w")
        lbl_title.pack(fill="x", pady=(0, 8))

        # Texto de instrucciones
        lbl_desc = ctk.CTkLabel(
            card, text="Ingrese los coeficientes de cada ecuacion en el formato:",
            font=self.font_small, text_color=COLORS['text_dim'], anchor="w"
        )
        lbl_desc.pack(fill="x")

        # Recuadro con el formato de ecuacion (fuente monoespaciada naranja)
        fmt_frame = ctk.CTkFrame(card, fg_color=COLORS['surface'],
                                 border_width=1, border_color=COLORS['card_border'],
                                 corner_radius=6)
        fmt_frame.pack(anchor="w", pady=(6, 8))

        fmt_lbl = ctk.CTkLabel(fmt_frame, text="a1*x + a2*y + a3*z = b",
                               font=self.font_mono, text_color=COLORS['accent'])
        fmt_lbl.pack(padx=14, pady=4)

        # Texto adicional explicando que son a1, a2, a3 y b
        lbl_extra = ctk.CTkLabel(
            card,
            text="Donde a1, a2, a3 son los coeficientes y b es el termino "
                 "independiente. Puede usar numeros enteros o decimales.",
            font=self.font_small, text_color=COLORS['text_dim'],
            anchor="w", justify="left", wraplength=700
        )
        lbl_extra.pack(fill="x")

    def _build_ejemplos(self):
        """
        Fila de botones para cargar ejemplos predefinidos.

        Cada boton carga un sistema de ejemplo diferente en los inputs:
            - Solucion unica (sistema con determinante != 0)
            - Sin solucion (sistema inconsistente)
            - Infinitas soluciones (sistema indeterminado)
        """
        row = ctk.CTkFrame(self.content, fg_color="transparent")
        row.pack(fill="x", pady=(0, 16))

        lbl = ctk.CTkLabel(row, text="Cargar ejemplo:",
                           font=self.font_small, text_color=COLORS['text_dim'])
        lbl.pack(side="left", padx=(0, 10))

        # Definir los botones: (texto visible, clave del ejemplo en EJEMPLOS)
        botones = [
            ("Solucion unica", "unica"),
            ("Sin solucion", "ninguna"),
            ("Infinitas soluciones", "infinitas")
        ]
        for nombre, key in botones:
            # Cada boton llama a _cargar_ejemplo con su clave correspondiente.
            # lambda k=key captura el valor actual de 'key' para cada iteracion
            # (sin esto, todos los botones usarian el ultimo valor de 'key').
            btn = ctk.CTkButton(
                row, text=nombre, font=self.font_small,
                fg_color="transparent",
                border_width=1, border_color=COLORS['input_border'],
                text_color=COLORS['text'],
                hover_color=COLORS['card'],
                corner_radius=6, height=32, width=150,
                command=lambda k=key: self._cargar_ejemplo(k)
            )
            btn.pack(side="left", padx=(0, 8))

    def _build_ecuaciones(self):
        """
        Construye la tarjeta principal con los campos de entrada del sistema.

        Crea 3 filas de inputs, una por ecuacion. Cada fila tiene:
            - 3 campos para los coeficientes (a_i1, a_i2, a_i3)
            - Etiquetas de las variables (x, y, z) y operadores (+, =)
            - 1 campo para el termino independiente (b_i)

        Los campos se almacenan en self.inputs con claves como "a11", "a23", "b2"
        para poder acceder a ellos al momento de leer los valores.

        Al final se agregan los botones "Resolver sistema" y "Limpiar".
        """
        card = self._make_card(self.content)

        # Titulo de la seccion
        header = ctk.CTkLabel(card, text="SISTEMA DE ECUACIONES",
                              font=self.font_section,
                              text_color=COLORS['text_bright'], anchor="w")
        header.pack(fill="x", pady=(0, 16))

        # Etiquetas descriptivas para cada ecuacion
        labels = ["Primera ecuacion", "Segunda ecuacion", "Tercera ecuacion"]

        # Crear los campos de entrada para las 3 ecuaciones
        for i, label_text in enumerate(labels):
            # Etiqueta "Primera ecuacion", "Segunda ecuacion", etc.
            lbl = ctk.CTkLabel(card, text=label_text, font=self.font_small,
                               text_color=COLORS['text_dim'], anchor="w")
            lbl.pack(fill="x", pady=(0 if i == 0 else 12, 6))

            # Fila horizontal que contiene los inputs y etiquetas
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x")

            variables = ['x', 'y', 'z']
            # Generar claves para los coeficientes: "a11", "a12", "a13", etc.
            coef_keys = [f"a{i+1}{j+1}" for j in range(3)]

            # Crear los 3 campos de coeficientes con sus etiquetas de variable
            for j in range(3):
                # Campo de entrada para el coeficiente
                inp = ctk.CTkEntry(
                    row, width=60, height=34, font=self.font_mono,
                    fg_color=COLORS['surface'],
                    border_color=COLORS['input_border'],
                    text_color=COLORS['text_bright'],
                    placeholder_text="0",  # texto guia cuando el campo esta vacio
                    placeholder_text_color=COLORS['text_muted'],
                    corner_radius=6, justify="center"
                )
                inp.pack(side="left", padx=(0, 4))
                # Guardar referencia al input en el diccionario
                self.inputs[coef_keys[j]] = inp

                # Etiqueta de la variable (x, y, z)
                var_lbl = ctk.CTkLabel(row, text=variables[j],
                                       font=self.font_var,
                                       text_color=COLORS['text_bright'])
                var_lbl.pack(side="left", padx=(0, 8))

                # Signo "+" entre coeficientes (no despues del ultimo)
                if j < 2:
                    op_lbl = ctk.CTkLabel(row, text="+", font=self.font_body,
                                          text_color=COLORS['text_muted'])
                    op_lbl.pack(side="left", padx=(0, 8))

            # Signo "=" antes del termino independiente
            eq_lbl = ctk.CTkLabel(row, text="=", font=self.font_body,
                                  text_color=COLORS['text_muted'])
            eq_lbl.pack(side="left", padx=(8, 8))

            # Campo de entrada para el termino independiente (b_i)
            inp_b = ctk.CTkEntry(
                row, width=60, height=34, font=self.font_mono,
                fg_color=COLORS['surface'],
                border_color=COLORS['input_border'],
                text_color=COLORS['text_bright'],
                placeholder_text="0",
                placeholder_text_color=COLORS['text_muted'],
                corner_radius=6, justify="center"
            )
            inp_b.pack(side="left")
            self.inputs[f"b{i+1}"] = inp_b

        # --- Botones de accion ---
        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", pady=(20, 0))

        # Boton "Resolver sistema": ejecuta el calculo al hacer clic.
        # command=self._resolver conecta el boton con el metodo _resolver.
        btn_resolver = ctk.CTkButton(
            btn_row, text="Resolver sistema", font=self.font_btn,
            fg_color=COLORS['accent'], hover_color=COLORS['accent_hover'],
            text_color=COLORS['bg'], corner_radius=6,
            height=38, width=170,
            command=self._resolver
        )
        btn_resolver.pack(side="left", padx=(0, 10))

        # Boton "Limpiar": vacia todos los campos y borra resultados.
        # Tiene borde visible pero fondo transparente (estilo secundario).
        btn_limpiar = ctk.CTkButton(
            btn_row, text="Limpiar", font=self.font_btn,
            fg_color="transparent",
            border_width=1, border_color=COLORS['input_border'],
            text_color=COLORS['text'], hover_color=COLORS['card'],
            corner_radius=6, height=38, width=100,
            command=self._limpiar
        )
        btn_limpiar.pack(side="left")

    def _build_footer(self):
        """
        Footer con descripcion educativa sobre el metodo de Gauss-Jordan.

        Aparece al final de la ventana, despues del area de resultados.
        Incluye una linea separadora horizontal y dos parrafos descriptivos
        con informacion sobre la herramienta y el metodo.
        """
        # Linea separadora horizontal (1px de alto)
        sep = ctk.CTkFrame(self.content, fg_color=COLORS['separator'], height=1)
        sep.pack(fill="x", pady=(24, 16))

        # Textos del footer
        for text in [
            "Calculadora Gauss-Jordan 3x3 -- Herramienta educativa "
            "para el estudio del algebra lineal.",
            "El metodo de Gauss-Jordan transforma la matriz aumentada "
            "del sistema en su forma escalonada reducida mediante "
            "operaciones elementales de fila, obteniendo directamente "
            "los valores de las incognitas."
        ]:
            lbl = ctk.CTkLabel(
                self.content, text=text,
                font=ctk.CTkFont(family="Segoe UI", size=11),
                text_color=COLORS['text_muted'], anchor="w", justify="left",
                wraplength=700
            )
            lbl.pack(fill="x", pady=(0, 4))

    # ===================================================================
    # UTILIDADES PARA CREAR TARJETAS
    # ===================================================================
    # Estos metodos crean los frames tipo "tarjeta" que se usan en toda
    # la interfaz. Son contenedores con fondo oscuro, borde sutil y
    # esquinas redondeadas, que agrupan el contenido visualmente.

    def _make_card(self, parent):
        """
        Crea un frame tipo tarjeta con fondo oscuro y borde sutil.

        Estructura:
            outer (visible: fondo, borde, esquinas redondeadas)
             -> inner (transparente: contiene el contenido real con padding)

        Se devuelve 'inner' para que el contenido se agregue ahi.
        La referencia a 'outer' se guarda en inner._outer_card por si
        se necesita modificar el frame exterior despues.
        """
        # Frame exterior: es el que se ve (fondo, borde, esquinas)
        outer = ctk.CTkFrame(
            parent, fg_color=COLORS['card'],
            border_width=1, border_color=COLORS['card_border'],
            corner_radius=8
        )
        outer.pack(fill="x", pady=(0, 16))

        # Frame interior: transparente, con padding para separar el
        # contenido de los bordes de la tarjeta
        inner = ctk.CTkFrame(outer, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=28, pady=24)
        inner._outer_card = outer  # Referencia al frame exterior
        return inner

    def _make_resultado_card(self, parent, border_left_color=None):
        """
        Crea una tarjeta para resultados con barra lateral de color.

        Similar a _make_card, pero con la opcion de agregar una barra
        vertical de color a la izquierda. El color de la barra indica
        el tipo de resultado:
            - Verde: solucion unica (exito)
            - Rojo: sin solucion (error/inconsistente)
            - Naranja: infinitas soluciones (indeterminado)

        La barra es un frame delgado (3px) que se empaqueta al lado izquierdo.
        """
        outer = ctk.CTkFrame(
            parent, fg_color=COLORS['surface'],
            border_width=1, border_color=COLORS['card_border'],
            corner_radius=8
        )
        outer.pack(fill="x", pady=(8, 0))

        # Fila que contiene la barra de color (opcional) + contenido
        row = ctk.CTkFrame(outer, fg_color="transparent")
        row.pack(fill="x")

        # Barra lateral de color (si se especifico un color)
        if border_left_color:
            bar = ctk.CTkFrame(row, fg_color=border_left_color, width=3,
                               corner_radius=0)
            bar.pack(side="left", fill="y")

        # Contenido de la tarjeta
        inner = ctk.CTkFrame(row, fg_color="transparent")
        inner.pack(side="left", fill="x", expand=True, padx=24, pady=20)
        inner._outer_card = outer
        return inner

    # ===================================================================
    # VENTANA DE AYUDA / MANUAL
    # ===================================================================
    # Metodo para mostrar un manual completo de instrucciones en una
    # ventana modal flotante.

    def _mostrar_manual(self):
        """
        Abre una ventana modal con el manual de instrucciones completo.
        
        La ventana es flotante, no bloqueante, y puede cerrarse en cualquier
        momento. Muestra instrucciones paso a paso sobre como usar la
        calculadora.
        """
        # Crear una ventana Toplevel (ventana secundaria)
        manual_window = ctk.CTkToplevel(self)
        manual_window.title("Manual de Instrucciones")
        manual_window.geometry("700x600")
        
        # Paleta de colores para la ventana del manual
        manual_window.configure(fg_color=COLORS['bg'])
        
        # --- Frame scrollable para el contenido ---
        scroll_frame = ctk.CTkScrollableFrame(
            manual_window,
            fg_color=COLORS['bg'],
            scrollbar_button_color=COLORS['card_border'],
            scrollbar_button_hover_color=COLORS['accent']
        )
        scroll_frame.pack(fill="both", expand=True, padx=0, pady=0)
        
        # --- Contenedor con padding ---
        content = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        content.pack(fill="x", expand=True, padx=24, pady=24)
        
        # Titulo del manual
        titulo = ctk.CTkLabel(
            content,
            text="Manual de Instrucciones",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=COLORS['text_bright'],
            anchor="w"
        )
        titulo.pack(fill="x", pady=(0, 16))
        
        # Lista de instrucciones detalladas
        instrucciones = [
            {
                "titulo": "1. Ingresar ecuaciones",
                "pasos": [
                    "• Ingrese los 9 coeficientes de las 3 ecuaciones (a1, a2, a3 para cada fila)",
                    "• Ingrese los 3 terminos independientes (b1, b2, b3)",
                    "• Format: a1*x + a2*y + a3*z = b",
                    "• Puede usar numeros enteros o decimales",
                    "• Puede dejar campos vacios (se asumen como 0)"
                ]
            },
            {
                "titulo": "2. Usar ejemplos predefinidos",
                "pasos": [
                    "• Presione uno de los botones de ejemplo para cargar sistemas de prueba",
                    "• 'Solucion unica': sistema con solucion determinada",
                    "• 'Sin solucion': sistema inconsistente",
                    "• 'Infinitas soluciones': sistema indeterminado"
                ]
            },
            {
                "titulo": "3. Resolver el sistema",
                "pasos": [
                    "• Una vez ingresados los coeficientes, presione 'Resolver sistema'",
                    "• El algoritmo de Gauss-Jordan transformara la matriz paso a paso",
                    "• Vera cada operacion realizada y su explicacion detallada"
                ]
            },
            {
                "titulo": "4. Interpretar los resultados",
                "pasos": [
                    "• Los resultados aparecen al final de la pantalla",
                    "• Barra VERDE: solucion unica encontrada",
                    "• Barra ROJA: sistema sin solucion (inconsistente)",
                    "• Barra NARANJA: infinitas soluciones (indeterminado)",
                    "• Se mostrara el determinante y los rangos de la matriz"
                ]
            },
            {
                "titulo": "5. Entender el procedimiento",
                "pasos": [
                    "• Cada paso muestra la operacion realizada en formato matematico",
                    "• La matriz se visualiza con colores para resaltar cambios",
                    "• Incluye explicacion educativa de por que se realiza cada operacion",
                    "• Es un metodo para resolver sistemas de ecuaciones lineales por eliminacion"
                ]
            },
            {
                "titulo": "6. Limpiar y comenzar de nuevo",
                "pasos": [
                    "• Presione 'Limpiar' para borrar todos los datos",
                    "• Se eliminaran todos los coeficientes y los resultados",
                    "• Los campos estaran listos para un nuevo sistema"
                ]
            },
            {
                "titulo": "Sobre el Metodo de Gauss-Jordan",
                "pasos": [
                    "• Transforma la matriz aumentada del sistema a forma escalonada reducida",
                    "• Utiliza operaciones elementales de fila: intercambios, multiplicaciones y sumas",
                    "• Con pivoteo parcial para mejorar la estabilidad numerica",
                    "• Obtiene directamente la solucion en la ultima columna de la matriz",
                    "• El determinante es distinto de cero solo si el sistema tiene solucion unica"
                ]
            }
        ]
        
        # Renderizar cada seccion de instrucciones
        for instruccion in instrucciones:
            # Tarjeta para cada seccion
            card = ctk.CTkFrame(
                content,
                fg_color=COLORS['card'],
                border_width=1,
                border_color=COLORS['card_border'],
                corner_radius=8
            )
            card.pack(fill="x", pady=(0, 12))
            
            # Contenido de la tarjeta
            inner = ctk.CTkFrame(card, fg_color="transparent")
            inner.pack(fill="both", expand=True, padx=20, pady=16)
            
            # Titulo de la seccion
            titulo_seccion = ctk.CTkLabel(
                inner,
                text=instruccion["titulo"],
                font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                text_color=COLORS['accent'],
                anchor="w"
            )
            titulo_seccion.pack(fill="x", pady=(0, 10))
            
            # Pasos/puntos
            for paso in instruccion["pasos"]:
                paso_label = ctk.CTkLabel(
                    inner,
                    text=paso,
                    font=self.font_small,
                    text_color=COLORS['text_dim'],
                    anchor="w",
                    justify="left",
                    wraplength=600
                )
                paso_label.pack(fill="x", pady=(0, 4))
        
        # --- Boton de cierre ---
        btn_cerrar = ctk.CTkButton(
            content,
            text="Cerrar", font=self.font_btn,
            fg_color=COLORS['accent'],
            hover_color=COLORS['accent_hover'],
            text_color=COLORS['bg'],
            corner_radius=6,
            height=38,
            command=manual_window.destroy
        )
        btn_cerrar.pack(pady=(16, 0))
        
        # Centrar la ventana respecto a la ventana principal
        manual_window.transient(self)
        manual_window.grab_set()
        manual_window.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() - 700) // 2
        y = self.winfo_y() + (self.winfo_height() - 600) // 2
        manual_window.geometry(f"700x600+{x}+{y}")

    # ===================================================================
    # ACCIONES: CARGAR EJEMPLO / LIMPIAR
    # ===================================================================
    # Estos metodos responden a los eventos de los botones de ejemplo
    # y del boton "Limpiar".

    def _cargar_ejemplo(self, tipo):
        """
        Carga los valores del ejemplo seleccionado en los campos de entrada.

        Recibe el tipo de ejemplo ('unica', 'ninguna', 'infinitas') y
        escribe los valores correspondientes de la matriz en cada input.

        Primero limpia el contenido actual de cada campo con delete(),
        y luego escribe el nuevo valor con insert().
        """
        ejemplo = EJEMPLOS[tipo]
        matriz = ejemplo['matriz']  # Lista 3x4 con los valores

        # Claves de los inputs de coeficientes, organizadas por ecuacion
        keys_c = [
            ['a11', 'a12', 'a13'],  # Primera ecuacion
            ['a21', 'a22', 'a23'],  # Segunda ecuacion
            ['a31', 'a32', 'a33']   # Tercera ecuacion
        ]
        keys_b = ['b1', 'b2', 'b3']  # Terminos independientes

        # Escribir cada valor en su campo correspondiente
        for i in range(3):
            for j in range(3):
                self.inputs[keys_c[i][j]].delete(0, "end")  # Limpiar campo
                self.inputs[keys_c[i][j]].insert(0, str(matriz[i][j]))  # Escribir valor
            self.inputs[keys_b[i]].delete(0, "end")
            self.inputs[keys_b[i]].insert(0, str(matriz[i][3]))

        # Limpiar el area de resultados (si habia un resultado anterior)
        self._clear_resultados()

    def _limpiar(self):
        """
        Limpia todos los inputs y resultados.

        Recorre todos los campos del diccionario self.inputs y borra
        su contenido. Tambien destruye los widgets de resultado.
        """
        for inp in self.inputs.values():
            inp.delete(0, "end")
        self._clear_resultados()

    def _clear_resultados(self):
        """
        Destruye todos los widgets del area de resultados.

        winfo_children() devuelve la lista de widgets hijos de
        resultado_frame. destroy() elimina cada widget completamente
        de la interfaz (libera memoria y espacio visual).
        """
        for w in self.resultado_frame.winfo_children():
            w.destroy()

    # ===================================================================
    # LECTURA DE DATOS DE LOS INPUTS
    # ===================================================================
    # Estos metodos leen los valores ingresados por el usuario en los
    # campos de texto y los convierten a numeros (floats) para construir
    # la matriz 3x4 que necesita el solver.

    def _obtener_matriz(self):
        """
        Lee los inputs y construye la matriz 3x4.

        Recorre los 12 campos de entrada (9 coeficientes + 3 terminos
        independientes) y convierte cada texto a un numero float.
        Si algun campo tiene un valor invalido, muestra un error y
        retorna None.

        Returns:
            lista 3x4 de floats, o None si hubo error de validacion
        """
        # Claves de los inputs de coeficientes, organizadas por ecuacion
        keys_c = [
            ['a11', 'a12', 'a13'],
            ['a21', 'a22', 'a23'],
            ['a31', 'a32', 'a33']
        ]
        keys_b = ['b1', 'b2', 'b3']
        matriz = []

        for i in range(3):
            fila = []
            # Leer los 3 coeficientes de esta ecuacion
            for j in range(3):
                val = self.inputs[keys_c[i][j]].get().strip()
                num = self._parse_valor(val, i + 1)
                if num is None:
                    return None  # Hubo error de validacion
                fila.append(num)
            # Leer el termino independiente
            num_b = self._parse_valor(self.inputs[keys_b[i]].get().strip(), i + 1)
            if num_b is None:
                return None
            fila.append(num_b)
            matriz.append(fila)

        return matriz

    def _parse_valor(self, val, ecuacion_num):
        """
        Convierte texto a float, soportando fracciones tipo '3/4'.

        Casos:
            - Texto vacio o None: se interpreta como 0.0
            - Fraccion con '/': se divide numerador entre denominador
            - Numero normal: se convierte directamente a float

        Si la conversion falla (texto no numerico, division por cero),
        muestra un error y retorna None.
        """
        # Campo vacio se interpreta como cero
        if val == '' or val is None:
            return 0.0
        try:
            # Si contiene '/', interpretarlo como fraccion
            if '/' in val:
                partes = val.split('/')
                return float(partes[0]) / float(partes[1])
            # Caso normal: convertir a float directamente
            return float(val)
        except (ValueError, ZeroDivisionError, IndexError):
            # Mostrar error indicando en cual ecuacion esta el problema
            self._mostrar_error(
                f"Valor invalido en la ecuacion {ecuacion_num}. "
                "Ingrese un numero o fraccion valida."
            )
            return None

    # ===================================================================
    # RESOLVER: LOGICA PRINCIPAL
    # ===================================================================
    # Este metodo se ejecuta cuando el usuario presiona "Resolver sistema".
    # Conecta la lectura de inputs con el solver y el renderizado de resultados.

    def _resolver(self):
        """
        Resuelve el sistema de ecuaciones usando gauss_jordan.py.

        Flujo:
            1. Lee los valores de los inputs y construye la matriz 3x4
            2. Valida que no todo sea cero (sistema trivial)
            3. Llama a resolver_sistema() del modulo gauss_jordan.py
            4. Limpia los resultados anteriores
            5. Muestra el resultado principal (tipo de solucion + valores)
            6. Muestra los pasos del procedimiento
            7. Muestra la interpretacion educativa
        """
        # Paso 1: Leer la matriz de los inputs
        matriz = self._obtener_matriz()
        if matriz is None:
            return  # Hubo un error de validacion, ya se mostro el mensaje

        # Paso 2: Verificar que no todo sea cero
        todo_cero = all(abs(matriz[i][j]) < 1e-10 for i in range(3) for j in range(4))
        if todo_cero:
            self._mostrar_error("Todos los valores son cero. Ingrese un sistema valido.")
            return

        # Paso 3: Resolver el sistema llamando al modulo gauss_jordan.py
        resultado = resolver_sistema(matriz)

        # Pasos 4-7: Mostrar los resultados en la interfaz
        self._clear_resultados()
        self._mostrar_resultado(resultado)
        self._mostrar_advertencias(resultado.get('advertencias', []))
        self._mostrar_pasos(resultado['pasos'])
        self._mostrar_interpretacion(resultado['tipo'], resultado.get('analisis'))

    # ===================================================================
    # RENDERIZADO: ERROR
    # ===================================================================

    def _mostrar_error(self, mensaje):
        """
        Muestra una tarjeta de error con barra lateral roja.

        Primero limpia cualquier resultado anterior, luego crea una
        tarjeta con borde rojo y el mensaje del error en texto rojo.
        """
        self._clear_resultados()
        inner = self._make_resultado_card(self.resultado_frame,
                                          border_left_color=COLORS['red'])
        lbl = ctk.CTkLabel(inner, text=mensaje, font=self.font_body,
                           text_color=COLORS['red_text'], anchor="w",
                           justify="left", wraplength=700)
        lbl.pack(fill="x")

    # ===================================================================
    # RENDERIZADO: RESULTADO PRINCIPAL
    # ===================================================================
    # Muestra la tarjeta principal con la solucion del sistema.
    # El aspecto visual cambia segun el tipo de solucion.

    def _mostrar_resultado(self, resultado):
        """
        Tarjeta principal con la solucion o diagnostico del sistema.

        Segun el tipo de solucion, muestra:
            - Solucion unica: los valores de x, y, z con barra verde
            - Sin solucion: mensaje de inconsistencia con barra roja
            - Infinitas soluciones: mensaje explicativo con barra naranja
        """
        tipo = resultado['tipo']

        # Configuracion visual por tipo: (color barra, color titulo, texto titulo)
        colors_map = {
            'unica':    (COLORS['green'],  COLORS['green_text'], "Solucion unica encontrada"),
            'ninguna':  (COLORS['red'],    COLORS['red_text'],   "Sistema sin solucion"),
            'infinitas':(COLORS['accent'], COLORS['accent'],     "Sistema con infinitas soluciones"),
        }
        bar_color, titulo_color, titulo = colors_map[tipo]

        # Crear la tarjeta con la barra de color correspondiente
        inner = self._make_resultado_card(self.resultado_frame, bar_color)

        # Titulo de la tarjeta (ej. "Solucion unica encontrada")
        lbl_titulo = ctk.CTkLabel(inner, text=titulo, font=self.font_result_t,
                                  text_color=titulo_color, anchor="w")
        lbl_titulo.pack(fill="x")

        # Contenido especifico segun el tipo de solucion
        if tipo == 'unica' and 'valores' in resultado:
            v = resultado['valores']

            # Linea resumen: "x = 2, y = 3, z = -1"
            lbl_desc = ctk.CTkLabel(
                inner, text=f"x = {v['x']},  y = {v['y']},  z = {v['z']}",
                font=self.font_small, text_color=COLORS['text_dim'], anchor="w"
            )
            lbl_desc.pack(fill="x", pady=(4, 10))

            # Fila con los valores individuales destacados
            vals_row = ctk.CTkFrame(inner, fg_color="transparent")
            vals_row.pack(fill="x")

            # Mostrar cada variable con su valor en formato: x = 2
            for vn, vv in [('x', v['x']), ('y', v['y']), ('z', v['z'])]:
                vf = ctk.CTkFrame(vals_row, fg_color="transparent")
                vf.pack(side="left", padx=(0, 20))

                # Nombre de la variable (naranja)
                ctk.CTkLabel(vf, text=vn, font=self.font_mono,
                             text_color=COLORS['accent']).pack(side="left")
                # Signo igual (gris)
                ctk.CTkLabel(vf, text=" = ", font=self.font_mono,
                             text_color=COLORS['text_muted']).pack(side="left")
                # Valor (blanco, negrita)
                ctk.CTkLabel(vf, text=vv,
                             font=ctk.CTkFont(family="Consolas", size=14, weight="bold"),
                             text_color=COLORS['text_bright']).pack(side="left")

        elif tipo == 'ninguna':
            # Explicacion de por que no hay solucion
            desc = (
                "El sistema es inconsistente. Las ecuaciones son contradictorias "
                "entre si, produciendo una fila de la forma [0 0 0 | c] con c "
                "distinto de cero."
            )
            ctk.CTkLabel(inner, text=desc, font=self.font_small,
                         text_color=COLORS['text_dim'], anchor="w",
                         justify="left", wraplength=680).pack(fill="x", pady=(4, 0))
        else:
            # Explicacion de infinitas soluciones
            desc = (
                "El sistema es indeterminado. Existen infinitos conjuntos de "
                "valores (x, y, z) que satisfacen el sistema. La solucion "
                "depende de uno o mas parametros libres."
            )
            ctk.CTkLabel(inner, text=desc, font=self.font_small,
                         text_color=COLORS['text_dim'], anchor="w",
                         justify="left", wraplength=680).pack(fill="x", pady=(4, 0))

    # ===================================================================
    # RENDERIZADO: ADVERTENCIAS
    # ===================================================================
    # Muestra las advertencias/alertas especiales (ej: division entre cero evitada)

    def _mostrar_advertencias(self, advertencias):
        """
        Muestra las advertencias generadas durante la resolucion.
        
        Las advertencias se muestran como tarjetas con barra lateral
        de color naranja (advertencia). Incluyen situaciones como:
            - Division entre cero evitada mediante intercambio de filas
        """
        if not advertencias:
            return  # No hay advertencias, no mostrar nada
        
        for adv in advertencias:
            # Crear tarjeta con borde naranja para las advertencias
            inner = self._make_resultado_card(self.resultado_frame,
                                            border_left_color=COLORS['accent'])
            
            # Icono + titulo de advertencia
            titulo_frame = ctk.CTkFrame(inner, fg_color="transparent")
            titulo_frame.pack(fill="x", pady=(0, 8))
            
            ctk.CTkLabel(titulo_frame, text="⚠️  ADVERTENCIA: División entre cero evitada",
                        font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
                        text_color=COLORS['accent']).pack(side="left")
            
            # Mensaje principal resumido
            ctk.CTkLabel(inner, text=adv['mensaje'],
                        font=self.font_body,
                        text_color=COLORS['text_bright'],
                        anchor="w",
                        justify="left",
                        wraplength=650).pack(fill="x", pady=(0, 6))
            
            # Detalles adicionales si existen
            if 'detalle' in adv:
                ctk.CTkLabel(inner, text="Detalle: " + adv['detalle'],
                            font=self.font_small,
                            text_color=COLORS['text_dim'],
                            anchor="w",
                            justify="left",
                            wraplength=650).pack(fill="x", pady=(2, 0))

    # ===================================================================
    # RENDERIZADO: PASOS DEL PROCEDIMIENTO
    # ===================================================================
    # Cada paso del metodo Gauss-Jordan se muestra como una tarjeta
    # individual con: numero de paso, titulo, operacion, explicacion
    # y la matriz en su estado actual.

    def _mostrar_pasos(self, pasos):
        """
        Renderiza la lista completa de pasos del procedimiento.

        Recorre la lista de pasos que genero el solver y crea una
        tarjeta visual para cada uno.
        """
        for paso in pasos:
            self._render_paso(paso)

    def _render_paso(self, paso):
        """
        Renderiza un paso individual del procedimiento.

        Cada tarjeta de paso contiene:
            - Badge con el numero de paso (ej. "PASO 1")
            - Titulo descriptivo (ej. "Intercambiamos F1 con F3")
            - Recuadro con la operacion matematica (ej. "F1 <-> F3")
            - Explicacion educativa detallada
            - Representacion visual de la matriz con celdas resaltadas
        """
        # Tarjeta exterior del paso
        outer = ctk.CTkFrame(
            self.resultado_frame, fg_color=COLORS['card'],
            border_width=1, border_color=COLORS['card_border'],
            corner_radius=8
        )
        outer.pack(fill="x", pady=(12, 0))

        # Contenido interior con padding
        inner = ctk.CTkFrame(outer, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=28, pady=24)

        # --- Header del paso: badge + titulo ---
        header_row = ctk.CTkFrame(inner, fg_color="transparent")
        header_row.pack(fill="x", pady=(0, 10))

        # Badge: recuadro pequeno con "PASO N" en naranja
        badge = ctk.CTkFrame(header_row, fg_color="transparent",
                             border_width=1, border_color=COLORS['accent'],
                             corner_radius=4)
        badge.pack(side="left", padx=(0, 10))

        ctk.CTkLabel(badge, text=f"PASO {paso['num'] + 1}",
                     font=self.font_badge,
                     text_color=COLORS['accent']).pack(padx=8, pady=2)

        # Titulo del paso (describe que operacion se hizo)
        ctk.CTkLabel(header_row, text=paso['titulo'],
                     font=self.font_paso_t,
                     text_color=COLORS['text_bright'],
                     anchor="w").pack(side="left", fill="x")

        # --- Operacion en recuadro monoespaciado (ej. "F1 = F1 * 1/3") ---
        if paso.get('operacion'):
            op_frame = ctk.CTkFrame(inner, fg_color=COLORS['surface'],
                                    border_width=1, border_color=COLORS['input_border'],
                                    corner_radius=6)
            op_frame.pack(anchor="w", pady=(0, 8))

            ctk.CTkLabel(op_frame, text=paso['operacion'],
                         font=self.font_mono,
                         text_color=COLORS['accent']).pack(padx=12, pady=4)

        # --- Explicacion detallada ---
        if paso.get('explicacion'):
            ctk.CTkLabel(inner, text=paso['explicacion'],
                         font=self.font_small, text_color=COLORS['text_dim'],
                         anchor="w", justify="left",
                         wraplength=700).pack(fill="x", pady=(0, 12))

        # --- Representacion visual de la matriz ---
        if paso.get('matriz'):
            self._render_matriz(inner, paso['matriz'], paso.get('highlights', []))

    def _render_matriz(self, parent, matriz, highlights):
        """
        Renderiza la matriz 3x4 con corchetes, separador naranja y
        celdas resaltadas.

        La matriz se dibuja como una grilla de celdas con:
            - Corchetes izquierdo y derecho dibujados con Canvas de tkinter
              (customtkinter no tiene un widget de Canvas propio)
            - Separador vertical naranja entre coeficientes e independientes
            - Celdas resaltadas en naranja para las filas modificadas

        Estructura visual:
            [ a11  a12  a13 | b1 ]
            [ a21  a22  a23 | b2 ]
            [ a31  a32  a33 | b3 ]

        Args:
            parent: widget padre donde colocar la matriz
            matriz: lista 3x4 con los valores numericos
            highlights: lista de diccionarios indicando celdas a resaltar
        """
        # Convertir la lista de highlights a un diccionario por coordenada
        # para busqueda rapida: {"0,1": "highlighted", "0,2": "highlighted", ...}
        hl = {}
        for h in highlights:
            hl[f"{h['row']},{h['col']}"] = h.get('type', 'highlighted')

        # Frame contenedor de toda la matriz
        mframe = ctk.CTkFrame(parent, fg_color="transparent")
        mframe.pack(anchor="w", pady=(0, 4))

        # Frame que agrupa corchetes + celdas + separador
        grid_outer = ctk.CTkFrame(mframe, fg_color="transparent")
        grid_outer.pack(side="left")

        # --- Corchete izquierdo ---
        # Se dibuja con Canvas de tkinter: una linea en forma de "["
        # Canvas no existe en customtkinter, por eso usamos tk.Canvas
        bl = tk.Canvas(grid_outer, width=8, height=96,
                       bg=COLORS['card'], highlightthickness=0)
        bl.pack(side="left", padx=(0, 2))
        # Dibuja 3 segmentos: trazo superior horizontal, vertical, inferior horizontal
        bl.create_line(7, 2, 2, 2, 2, 94, 7, 94,
                       fill=COLORS['text_muted'], width=2)

        # --- Columnas de coeficientes (3 columnas: x, y, z) ---
        coef_f = ctk.CTkFrame(grid_outer, fg_color="transparent")
        coef_f.pack(side="left")

        for i in range(3):      # Filas (ecuaciones)
            for j in range(3):  # Columnas (coeficientes)
                key = f"{i},{j}"
                val = formato_numero(matriz[i][j])  # Formato legible
                is_hl = key in hl  # Esta celda esta resaltada?

                # Celda individual con tamano fijo
                cell = ctk.CTkFrame(coef_f, corner_radius=3, width=56, height=30,
                                    fg_color=COLORS['hl_bg'] if is_hl else "transparent")
                cell.grid(row=i, column=j, padx=1, pady=1)
                cell.grid_propagate(False)  # No cambiar tamano por el contenido

                # Valor centrado dentro de la celda
                ctk.CTkLabel(cell, text=val, font=self.font_cell,
                             text_color=COLORS['accent'] if is_hl else COLORS['text'],
                             anchor="center").place(relx=0.5, rely=0.5, anchor="center")

        # --- Separador vertical naranja ---
        # Linea vertical que separa visualmente los coeficientes
        # de los terminos independientes (la "|" de [A | b])
        sep = tk.Canvas(grid_outer, width=6, height=96,
                        bg=COLORS['card'], highlightthickness=0)
        sep.pack(side="left", padx=(4, 4))
        sep.create_line(3, 4, 3, 92, fill=COLORS['accent'], width=1)

        # --- Columna de terminos independientes (1 columna) ---
        term_f = ctk.CTkFrame(grid_outer, fg_color="transparent")
        term_f.pack(side="left")

        for i in range(3):
            key = f"{i},3"
            val = formato_numero(matriz[i][3])
            is_hl = key in hl

            cell = ctk.CTkFrame(term_f, corner_radius=3, width=56, height=30,
                                fg_color=COLORS['hl_bg'] if is_hl else "transparent")
            cell.grid(row=i, column=0, padx=1, pady=1)
            cell.grid_propagate(False)

            ctk.CTkLabel(cell, text=val, font=self.font_cell,
                         text_color=COLORS['accent'] if is_hl else COLORS['text'],
                         anchor="center").place(relx=0.5, rely=0.5, anchor="center")

        # --- Corchete derecho ---
        # Dibujado con Canvas: una linea en forma de "]"
        br = tk.Canvas(grid_outer, width=8, height=96,
                       bg=COLORS['card'], highlightthickness=0)
        br.pack(side="left", padx=(2, 0))
        br.create_line(1, 2, 6, 2, 6, 94, 1, 94,
                       fill=COLORS['text_muted'], width=2)

    # ===================================================================
    # RENDERIZADO: INTERPRETACION EDUCATIVA
    # ===================================================================
    # Al final de los pasos, se muestra una tarjeta con la interpretacion
    # del resultado: que significa geometricamente, por que ocurre, y los
    # datos algebraicos del sistema (determinante, rangos).

    def _mostrar_interpretacion(self, tipo, analisis):
        """
        Tarjeta de interpretacion educativa con datos algebraicos del sistema.

        Muestra parrafos explicativos adaptados al tipo de solucion,
        seguidos de los datos numericos (determinante, rangos) calculados
        por sympy en gauss_jordan.py.
        """
        outer = ctk.CTkFrame(
            self.resultado_frame, fg_color=COLORS['card'],
            border_width=1, border_color=COLORS['card_border'],
            corner_radius=8
        )
        outer.pack(fill="x", pady=(16, 0))

        inner = ctk.CTkFrame(outer, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=28, pady=24)

        # Titulo de la seccion
        ctk.CTkLabel(inner, text="Interpretacion del resultado",
                     font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                     text_color=COLORS['text_bright'], anchor="w").pack(fill="x", pady=(0, 10))

        # Textos explicativos segun el tipo de solucion.
        # Cada tipo tiene 3 parrafos: algebraico, geometrico, y pratico.
        textos = {
            'unica': [
                "El sistema tiene una solucion unica. La matriz fue reducida "
                "exitosamente a la forma escalonada reducida (identidad en la "
                "parte de coeficientes).",
                "Geometricamente, los tres planos se intersectan en exactamente "
                "un punto del espacio tridimensional.",
                "Sustituya los valores en las ecuaciones originales para verificar."
            ],
            'ninguna': [
                "El sistema no tiene solucion. Aparecio una fila [0 0 0 | c] con "
                "c distinto de cero, equivalente a 0 = c (imposible).",
                "Geometricamente, los tres planos no tienen punto en comun.",
                "Las ecuaciones del sistema son contradictorias."
            ],
            'infinitas': [
                "El sistema tiene infinitas soluciones. La matriz reducida contiene "
                "filas de ceros, indicando ecuaciones dependientes.",
                "Geometricamente, los planos se intersectan en una linea o coinciden.",
                "La solucion depende de parametros libres."
            ]
        }

        # Renderizar cada parrafo
        for parrafo in textos.get(tipo, []):
            ctk.CTkLabel(inner, text=parrafo, font=self.font_small,
                         text_color=COLORS['text_dim'], anchor="w",
                         justify="left", wraplength=700).pack(fill="x", pady=(0, 6))

        # --- Datos algebraicos (determinante y rangos) ---
        # Se muestran solo si el analisis esta disponible (siempre deberia estarlo)
        if analisis:
            # Linea separadora
            ctk.CTkFrame(inner, fg_color=COLORS['separator'],
                         height=1).pack(fill="x", pady=(8, 10))

            # Linea con determinante y rangos en fuente monoespaciada
            info = (
                f"Determinante: {analisis['determinante']}   |   "
                f"Rango coeficientes: {analisis['rango_coeficientes']}   |   "
                f"Rango aumentada: {analisis['rango_aumentada']}"
            )
            ctk.CTkLabel(inner, text=info, font=self.font_mono_sm,
                         text_color=COLORS['text_muted'],
                         anchor="w").pack(fill="x")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------
# Cuando ejecutamos este archivo (python3 calculadora.py), se crea la
# ventana de la aplicacion y se inicia el bucle principal de tkinter.
# mainloop() mantiene la ventana abierta y escuchando eventos (clics,
# teclas, etc.) hasta que el usuario la cierre.

def main():
    """Inicia la aplicacion de escritorio."""
    app = CalculadoraApp()
    app.mainloop()


# __name__ == '__main__' se cumple solo cuando ejecutamos el archivo
# directamente (no cuando se importa como modulo desde otro archivo).
if __name__ == '__main__':
    main()
