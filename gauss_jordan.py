"""
gauss_jordan.py
===============
Modulo de resolucion de sistemas de ecuaciones lineales 3x3
mediante el metodo de eliminacion de Gauss-Jordan.

Librerias utilizadas:
    - numpy: operaciones matriciales eficientes y pivoteo parcial
    - sympy: representacion simbolica, fracciones exactas y analisis algebraico
    - fractions: manejo de fracciones racionales (libreria estandar)
    - copy: copia profunda de estructuras de datos (libreria estandar)
    - math: funciones matematicas auxiliares (libreria estandar)

"""

# -- Importaciones ---
# numpy permite trabajar con arrays y hacer operaciones matriciales de forma
# rapida y vectorizada, sin necesidad de recorrer elemento por elemento.
import numpy as np

# matrix_rank calcula el rango de una matriz, que indica cuantas ecuaciones
# son realmente independientes en el sistema.
from numpy.linalg import matrix_rank

# Rational y nsimplify de sympy permiten representar numeros como fracciones
# exactas (por ejemplo 1/3 en vez de 0.33333...), lo que es util para
# mostrar resultados limpios. SympyMatrix se usa para calcular el
# determinante de forma simbolica (sin errores de punto flotante).
from sympy import Rational, nsimplify, Matrix as SympyMatrix

# Fraction es la alternativa de la libreria estandar de Python para manejar
# fracciones racionales. Se usa como respaldo cuando sympy no encuentra una
# representacion simple.
from fractions import Fraction

# deepcopy permite crear una copia completamente independiente de una
# estructura de datos, sin que modificar la copia afecte al original.
from copy import deepcopy

# math contiene funciones matematicas basicas (se importa como herramienta
# auxiliar general).
import math

# json se usa para la serializacion de datos (por ejemplo, convertir la
# matriz a un formato que se pueda enviar o almacenar).
import json


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# EPSILON es la tolerancia numerica. Cuando un numero es menor que este
# valor en valor absoluto, lo consideramos como cero. Esto es necesario
# porque las operaciones con numeros de punto flotante (decimales) acumulan
# pequenos errores de redondeo (por ejemplo, 0.0000000001 en lugar de 0).
EPSILON = 1e-10


# ---------------------------------------------------------------------------
# Funciones auxiliares de formato
# ---------------------------------------------------------------------------
# Estas funciones convierten los numeros resultantes de las operaciones
# matriciales a representaciones legibles para el usuario: enteros, fracciones
# o decimales cortos, segun lo que quede mas claro.

def es_cero(val):
    """
    Determina si un valor de punto flotante es aproximadamente cero.

    En aritmetica de punto flotante, una resta como 1/3 * 3 puede dar
    0.9999999999 en vez de 1, o una eliminacion puede dejar 0.0000000001
    en vez de 0. Por eso no comparamos con == 0, sino que verificamos
    si el valor absoluto esta por debajo de EPSILON.
    """
    return abs(float(val)) < EPSILON


def formato_numero(val):
    """
    Formatea un numero para visualizacion limpia.
    Intenta mostrar como entero o fraccion simple cuando es posible.
    Usa sympy.nsimplify para encontrar representaciones racionales.

    El orden de intentos es:
        1. Si es cero, devuelve '0'
        2. Si es cercano a un entero (ej. 2.99999999), lo redondea
        3. Intenta expresarlo como fraccion exacta con sympy
        4. Como respaldo, usa Fraction de la libreria estandar
        5. Si nada funciona, devuelve el decimal truncado
    """
    val = float(val)

    # Caso trivial: el valor es practicamente cero
    if es_cero(val):
        return '0'

    # Intentar como entero: si la diferencia entre el valor y su redondeo
    # es despreciable, entonces era un entero (ej. 3.0000000001 -> 3)
    if es_cero(val - round(val)):
        return str(int(round(val)))

    # Intentar como fraccion con sympy: nsimplify busca una expresion
    # racional simple que represente el decimal. Por ejemplo,
    # 0.333333 se convierte en 1/3. tolerance indica la precision.
    try:
        racional = nsimplify(val, tolerance=EPSILON, rational=True)
        return str(racional)
    except Exception:
        pass

    # Respaldo con Fraction (libreria estandar de Python):
    # limit_denominator(100) evita fracciones con denominadores enormes
    # que serian dificiles de leer (ej. 33333/100000 se simplifica a 1/3)
    try:
        frac = Fraction(val).limit_denominator(100)
        if frac.denominator == 1:
            return str(frac.numerator)
        return f"{frac.numerator}/{frac.denominator}"
    except Exception:
        # Ultimo recurso: decimal con 4 cifras, quitando ceros de sobra
        return f"{val:.4f}".rstrip('0').rstrip('.')


def formato_fraccion_operacion(val):
    """
    Formatea un valor para usar en la descripcion de operaciones elementales.

    Similar a formato_numero, pero orientado a los textos que describen
    las operaciones de fila (ej. "F1 = F1 * 1/3"). Usa Fraction para
    obtener fracciones simples y legibles.
    """
    val = float(val)

    # Si es cero, devolvemos '0' directamente
    if es_cero(val):
        return '0'

    # Si es entero (o muy cercano), lo mostramos sin decimales
    if es_cero(val - round(val)):
        return str(int(round(val)))

    # Intentar representar como fraccion racional legible
    try:
        frac = Fraction(val).limit_denominator(100)
        # Si el denominador es 1, es un entero
        if frac.denominator == 1:
            return str(frac.numerator)
        num, den = frac.numerator, frac.denominator
        # Normalizar el signo: el signo negativo va siempre arriba
        if den < 0:
            num, den = -num, -den
        return f"{num}/{den}"
    except Exception:
        return f"{val:.4f}".rstrip('0').rstrip('.')


# ---------------------------------------------------------------------------
# Analisis algebraico con sympy
# ---------------------------------------------------------------------------
# Antes de iniciar el metodo de Gauss-Jordan, analizamos las propiedades
# algebraicas del sistema usando sympy. Esto nos da informacion extra como
# el determinante y los rangos, que sirven para confirmar el tipo de solucion
# y enriquecer la respuesta educativa.

def analizar_sistema_sympy(matriz):
    """
    Usa sympy para analizar propiedades algebraicas del sistema:
    determinante, rango de coeficientes y rango de la aumentada.

    El determinante indica si el sistema tiene solucion unica (det != 0).
    Los rangos se usan para clasificar el sistema segun el teorema de
    Rouche-Frobenius:
        - rango(A) == rango(A|b) == 3  =>  solucion unica
        - rango(A) == rango(A|b) < 3   =>  infinitas soluciones
        - rango(A) < rango(A|b)        =>  sin solucion

    Args:
        matriz: lista 3x4 (coeficientes + terminos independientes)

    Returns:
        dict con determinante, rangos y clasificacion previa
    """
    # Construir la matriz de coeficientes como una Matrix de sympy.
    # Usamos Rational(str(...)) para convertir cada numero a una fraccion
    # exacta de sympy, evitando los errores de punto flotante.
    # round(..., 10) limpia residuos de precision antes de la conversion.
    coefs = SympyMatrix([
        [Rational(str(round(matriz[i][j], 10))) for j in range(3)]
        for i in range(3)
    ])

    # La matriz aumentada incluye tambien la columna de terminos independientes
    aumentada = SympyMatrix([
        [Rational(str(round(matriz[i][j], 10))) for j in range(4)]
        for i in range(3)
    ])

    # Calcular el determinante de la submatriz de coeficientes (3x3).
    # Si es distinto de cero, el sistema tiene solucion unica.
    det_val = coefs.det()

    # Rango: numero de filas linealmente independientes.
    # El rango de la matriz de coeficientes y el de la aumentada nos
    # permiten clasificar el sistema.
    rango_coefs = coefs.rank()
    rango_aumentada = aumentada.rank()

    return {
        'determinante': str(det_val),       # como string para mostrar en la interfaz
        'det_float': float(det_val),        # como float para comparaciones numericas
        'rango_coeficientes': rango_coefs,
        'rango_aumentada': rango_aumentada
    }


# ---------------------------------------------------------------------------
# Clase principal: GaussJordanSolver
# ---------------------------------------------------------------------------
# Esta clase encapsula todo el proceso de resolucion por Gauss-Jordan.
# Recibe la matriz aumentada del sistema, ejecuta las operaciones elementales
# de fila y registra cada paso con su explicacion correspondiente.
#
# El metodo de Gauss-Jordan se divide en dos fases:
#   1. Eliminacion hacia adelante: se crean ceros debajo de cada pivote
#      (se obtiene la forma escalonada)
#   2. Sustitucion hacia atras: se crean ceros arriba de cada pivote
#      (se obtiene la forma escalonada reducida / matriz identidad)
#
# La clase registra cada operacion para que la interfaz pueda mostrar
# el procedimiento completo paso a paso.

class GaussJordanSolver:
    """
    Implementa el metodo de Gauss-Jordan para resolver sistemas de
    ecuaciones lineales 3x3.

    Registra cada paso del proceso con:
        - Titulo descriptivo de la operacion
        - Notacion matematica de la operacion elemental
        - Explicacion educativa detallada
        - Estado completo de la matriz despues de la operacion
        - Celdas resaltadas para visualizacion interactiva
    """

    def __init__(self, matriz_aumentada):
        """
        Inicializa el solver con la matriz aumentada del sistema.

        Args:
            matriz_aumentada: lista de 3 listas con 4 elementos cada una
                [[a11, a12, a13, b1],
                 [a21, a22, a23, b2],
                 [a31, a32, a33, b3]]

        La matriz aumentada combina los coeficientes y los terminos
        independientes en una sola estructura. Las columnas 0-2 son
        los coeficientes (x, y, z) y la columna 3 es el termino
        independiente (b).
        """
        # Convertimos la lista a un array de numpy con tipo float64.
        # float64 da 15-16 digitos de precision, suficiente para nuestros
        # calculos. numpy nos permite operar sobre filas enteras a la vez
        # de forma vectorizada (mas rapido que recorrer elemento a elemento).
        self.m = np.array(matriz_aumentada, dtype=np.float64)

        # Guardamos una copia del estado original por si se necesita despues
        self.original = np.copy(self.m)

        # Lista donde se almacenan todos los pasos del procedimiento.
        # Cada paso es un diccionario con titulo, operacion, explicacion,
        # matriz resultante y celdas resaltadas.
        self.pasos = []

        # Contador de pasos (se incrementa con cada operacion registrada)
        self.num_paso = 0
        
        # Lista de advertencias para notificar al usuario sobre situaciones especiales
        # (como cuando se evita una division entre cero)
        self.advertencias = []

        # Ejecutar el analisis algebraico previo con sympy para obtener
        # determinante y rangos antes de empezar las operaciones de fila
        self.analisis = analizar_sistema_sympy(matriz_aumentada)

    # -------------------------------------------------------------------
    # Metodos auxiliares internos
    # -------------------------------------------------------------------

    def _resaltar_fila(self, fila):
        """
        Genera la lista de celdas a resaltar para una fila completa.

        Devuelve una lista de diccionarios, uno por cada celda de la fila
        (4 columnas: 3 coeficientes + 1 termino independiente).
        La interfaz usa esta informacion para pintar las celdas modificadas
        con un color diferente, facilitando la lectura del paso.
        """
        return [
            {'row': int(fila), 'col': int(j), 'type': 'highlighted'}
            for j in range(4)
        ]

    def _registrar_paso(self, titulo, operacion, explicacion, highlights=None):
        """
        Registra un paso del proceso con el estado actual de la matriz.

        Cada paso queda como un diccionario con:
            - num: numero secuencial del paso
            - titulo: texto breve que resume la operacion
            - operacion: notacion matematica (ej. "F1 = F1 * 1/3")
            - explicacion: texto educativo detallado
            - matriz: copia de la matriz en su estado actual (como lista,
              no como numpy array, para que sea serializable a JSON)
            - highlights: lista de celdas que deben resaltarse visualmente
        """
        self.pasos.append({
            'num': self.num_paso,
            'titulo': titulo,
            'operacion': operacion,
            'explicacion': explicacion,
            'matriz': self.m.tolist(),  # numpy array -> lista nativa Python
            'highlights': highlights or []
        })
        self.num_paso += 1

    # -------------------------------------------------------------------
    # Operaciones elementales de fila
    # -------------------------------------------------------------------
    # Existen 3 tipos de operaciones elementales de fila:
    #   Tipo I:   Intercambiar dos filas (F_i <-> F_j)
    #   Tipo II:  Multiplicar una fila por un escalar no nulo (F_i = k * F_i)
    #   Tipo III: Sumar un multiplo de una fila a otra (F_i = F_i + k * F_j)
    # Estas son las unicas operaciones permitidas porque no alteran la
    # solucion del sistema (producen sistemas equivalentes).

    def _buscar_pivote_alternativo(self, fila_actual, col):
        """
        Busca una fila alternativa con valor no nulo en la columna especificada.
        
        Se usa cuando el pivote en la diagonal es cero. Busca en las filas
        inferiores un valor no nulo que pueda usarse como pivote.
        
        Args:
            fila_actual: indice de la fila donde esperariamos el pivote
            col: indice de la columna donde buscamos el pivote
            
        Returns:
            indice de la fila alternativa, o -1 si no encuentra ninguna
        """
        for fila_alt in range(fila_actual + 1, 3):
            if not es_cero(self.m[fila_alt, col]):
                return fila_alt
        return -1

    def _intercambiar_filas(self, f1, f2, razon='pivoteo'):
        """
        Operacion elemental tipo I: intercambio de filas.

        Se usa durante el pivoteo parcial para colocar el mayor valor
        absoluto como pivote, mejorando la estabilidad numerica.
        numpy permite intercambiar filas con indexacion avanzada
        en una sola linea: self.m[[f1, f2]] = self.m[[f2, f1]]
        
        Args:
            f1: primera fila a intercambiar
            f2: segunda fila a intercambiar
            razon: razon del intercambio ('pivoteo' o 'cero_evitar')
        """
        # Intercambio vectorizado con numpy (opera sobre filas completas)
        self.m[[f1, f2]] = self.m[[f2, f1]]

        # Registrar el paso para mostrarlo en la interfaz
        if razon == 'cero_evitar':
            explicacion = (
                f'Intercambiamos la fila {f1+1} (que tiene un cero en la diagonal) '
                f'con la fila {f2+1} (que tiene un valor no nulo en esta columna). '
                f'Esto nos permite evitar la division entre cero y continuar con '
                f'el metodo de Gauss-Jordan.'
            )
        else:
            explicacion = (
                f'Intercambiamos la fila {f1+1} con la fila {f2+1} para colocar '
                f'el mayor valor absoluto como pivote en la posicion '
                f'[{f1+1}][{f1+1}]. Esto mejora la estabilidad numerica del calculo.'
            )
        
        self._registrar_paso(
            titulo=f'Intercambiamos F{f1+1} con F{f2+1}',
            operacion=f'F{f1+1} <-> F{f2+1}',
            explicacion=explicacion,
            highlights=self._resaltar_fila(f1)
        )

    def _normalizar_fila(self, fila, pivote):
        """
        Operacion elemental tipo II: multiplicacion de fila por escalar.

        Divide toda la fila entre el pivote para que el elemento diagonal
        (el pivote) se convierta en 1. Tener un 1 en la diagonal es
        necesario para poder eliminar los demas elementos de la columna.

        La division se hace de forma vectorizada con numpy: se aplica
        a todos los elementos de la fila a la vez.
        """
        # Calculamos el factor como 1/pivote para mostrarlo en la operacion
        factor_str = formato_fraccion_operacion(1.0 / pivote)
        pivote_str = formato_fraccion_operacion(pivote)

        # Division vectorizada: numpy divide cada elemento de la fila
        # entre el pivote de una sola vez
        self.m[fila] = self.m[fila] / pivote

        self._registrar_paso(
            titulo=f'Normalizamos la fila {fila+1} (pivote = 1)',
            operacion=f'F{fila+1} = F{fila+1} * {factor_str}',
            explicacion=(
                f'Dividimos toda la fila {fila+1} entre {pivote_str} para que '
                f'el pivote en la posicion [{fila+1}][{fila+1}] sea igual a 1. '
                f'Esta operacion es fundamental para poder eliminar los demas '
                f'elementos de la columna.'
            ),
            highlights=self._resaltar_fila(fila)
        )

    def _eliminar_elemento(self, fila_destino, fila_pivote, col, fase='adelante'):
        """
        Operacion elemental tipo III: suma de multiplo de una fila a otra.

        Elimina (hace cero) un elemento de la matrix sumando un multiplo
        adecuado de la fila pivote a la fila destino.

        El factor se calcula como el negativo del elemento a eliminar:
            factor = -m[fila_destino][col]
        Luego se hace: fila_destino = fila_destino + factor * fila_pivote

        El parametro 'fase' indica si estamos en la eliminacion hacia
        adelante (creando ceros abajo) o hacia atras (creando ceros arriba),
        lo que cambia ligeramente el texto de la explicacion.
        """
        # El factor necesario para que el elemento en [fila_destino][col]
        # se convierta en cero
        factor = -self.m[fila_destino, col]

        # Si ya es cero, no hay nada que hacer
        if es_cero(factor):
            return

        # Preparar texto legible del factor para la explicacion
        factor_abs_str = formato_fraccion_operacion(abs(factor))
        var_names = ['x', 'y', 'z']

        # Operacion vectorizada con numpy: se modifica toda la fila a la vez.
        # Equivale a hacer: para cada columna j,
        #   m[fila_destino][j] = m[fila_destino][j] + factor * m[fila_pivote][j]
        self.m[fila_destino] = self.m[fila_destino] + factor * self.m[fila_pivote]

        # Construir la cadena de texto de la operacion dependiendo del signo
        # del factor (para que se lea "F2 = F2 - 3*F1" en vez de "F2 = F2 + (-3)*F1")
        if factor >= 0:
            op_str = (
                f'F{fila_destino+1} = F{fila_destino+1} + '
                f'{formato_fraccion_operacion(factor)} * F{fila_pivote+1}'
            )
        else:
            op_str = (
                f'F{fila_destino+1} = F{fila_destino+1} - '
                f'{factor_abs_str} * F{fila_pivote+1}'
            )

        # Explicacion adaptada a la fase del algoritmo:
        # En la fase de adelante, estamos creando la forma escalonada.
        # En la fase de atras, estamos completando la forma escalonada reducida.
        if fase == 'adelante':
            expl = (
                f'Hacemos cero el elemento en la posicion '
                f'[{fila_destino+1}][{col+1}] restando {factor_abs_str} veces '
                f'la fila {fila_pivote+1} a la fila {fila_destino+1}. Con esto '
                f'eliminamos la variable {var_names[col]} de la ecuacion '
                f'{fila_destino+1}, acercandonos a la forma escalonada.'
            )
        else:
            expl = (
                f'Hacemos cero el elemento en la posicion '
                f'[{fila_destino+1}][{col+1}] restando {factor_abs_str} veces '
                f'la fila {fila_pivote+1} de la fila {fila_destino+1}. Con esto '
                f'eliminamos la variable {var_names[col]} de la ecuacion '
                f'{fila_destino+1}, acercandonos a la forma escalonada reducida.'
            )

        self._registrar_paso(
            titulo=f'Eliminamos la variable {var_names[col]} de la fila {fila_destino+1}',
            operacion=op_str,
            explicacion=expl,
            highlights=self._resaltar_fila(fila_destino)
        )

    # -------------------------------------------------------------------
    # Algoritmo principal
    # -------------------------------------------------------------------
    # El metodo resolver() ejecuta el algoritmo completo de Gauss-Jordan
    # en tres fases:
    #   Fase 1 - Eliminacion hacia adelante: recorre cada columna de
    #            izquierda a derecha, colocando un 1 en la diagonal y
    #            creando ceros debajo (forma escalonada).
    #   Fase 2 - Sustitucion hacia atras: recorre las columnas de derecha
    #            a izquierda, creando ceros arriba de cada pivote (forma
    #            escalonada reducida / identidad).
    # Si todo sale bien, la parte izquierda de la matriz se convierte en
    # la identidad y los valores se leen directamente de la columna derecha.

    def resolver(self):
        """
        Ejecuta el algoritmo de Gauss-Jordan completo.

        Fases:
            1. Eliminacion hacia adelante con pivoteo parcial
               (forma escalonada)
            2. Normalizacion de pivotes restantes
            3. Sustitucion hacia atras
               (forma escalonada reducida / identidad)

        Returns:
            dict con:
                - tipo: 'unica', 'ninguna' o 'infinitas'
                - valores: dict {x, y, z} formateados (solo si tipo == 'unica')
                - pasos: lista completa de pasos detallados
                - analisis: propiedades algebraicas (determinante, rangos)
                - advertencias: lista de alertas para el usuario (ej. divisiones por cero evitadas)
        """
        # Caso especial: si toda la matriz es ceros, no hay nada que resolver.
        # np.allclose compara cada elemento contra 0 con tolerancia EPSILON.
        if np.allclose(self.m, 0, atol=EPSILON):
            return {
                'tipo': 'infinitas',
                'pasos': [],
                'analisis': self.analisis,
                'advertencias': self.advertencias,
                'error': 'Todos los valores son cero'
            }

        # -- Paso 0: Registrar la matriz aumentada inicial --
        # Mostramos la matriz tal como la ingreso el usuario, antes de
        # cualquier operacion. Este es el punto de partida del procedimiento.
        self._registrar_paso(
            titulo='Matriz aumentada inicial',
            operacion='[A | b]',
            explicacion=(
                'Construimos la matriz aumentada del sistema de ecuaciones. '
                'Las primeras 3 columnas corresponden a los coeficientes de las '
                'variables x, y, z. La ultima columna (despues del separador) '
                'corresponde a los terminos independientes.'
            )
        )

        # -- FASE 1: Eliminacion hacia adelante --
        # Recorremos cada columna (0, 1, 2) que corresponde a las
        # variables x, y, z respectivamente.
        for col in range(3):
            # --- Verificar si el pivote en la diagonal es cero ---
            # Si el elemento diagonal es cero, buscamos una fila alternativa
            # antes de hacer pivoteo parcial
            if es_cero(self.m[col, col]):
                fila_alt = self._buscar_pivote_alternativo(col, col)
                if fila_alt != -1:
                    # Encontramos una fila alternativa, intercambiamos
                    pivote_valor = formato_numero(self.m[fila_alt, col])
                    var_name = ['x', 'y', 'z'][col]
                    self._intercambiar_filas(col, fila_alt, razon='cero_evitar')
                    self.advertencias.append({
                        'tipo': 'cero_evitado',
                        'columna': col,
                        'variable': var_name,
                        'fila_original': col,
                        'fila_intercambio': fila_alt,
                        'pivote_encontrado': pivote_valor,
                        'mensaje': f'Se evita división entre cero en la columna {col+1} (variable {var_name}). Se intercambió F{col+1} con F{fila_alt+1} (pivot = {pivote_valor}).',
                        'detalle': f'El pivote [{col+1},{col+1}] era cero. Se cambió de posición con F{fila_alt+1} que tiene un valor no nulo en esa columna.'
                    })
                else:
                    # No hay alternativa, continuamos con la siguiente columna
                    continue
            
            # --- Pivoteo parcial con manejo de ceros ---
            # Buscamos en la columna actual (desde la diagonal hacia abajo)
            # el elemento con mayor valor absoluto. Lo usamos como pivote
            # porque dividir entre un numero grande produce menos error
            # numerico que dividir entre uno muy pequeno.
            subcolumn = np.abs(self.m[col:, col])
            max_idx = col + int(np.argmax(subcolumn))
            max_val = abs(self.m[max_idx, col])

            # Si el mayor valor es cero, no hay nada que hacer en esta columna
            if es_cero(max_val):
                continue

            # Si el mejor pivote no está en la diagonal, intercambiamos
            if max_idx != col:
                self._intercambiar_filas(col, max_idx, razon='pivoteo')

            # Normalizar: dividir la fila del pivote entre el pivote
            # para que el elemento diagonal se convierta en 1.
            # Ahora garantizamos que el pivote no es cero
            pivote = self.m[col, col]
            if not es_cero(pivote) and not es_cero(pivote - 1):
                self._normalizar_fila(col, pivote)

            # Eliminar todos los elementos debajo del pivote.
            # Recorremos las filas que estan debajo de la diagonal
            # y hacemos cero el elemento que esta en la misma columna.
            for fila in range(col + 1, 3):
                if not es_cero(self.m[fila, col]):
                    self._eliminar_elemento(fila, col, col, fase='adelante')

        # -- Normalizar pivotes que aun no sean 1 --
        # Despues de la eliminacion hacia adelante, puede haber pivotes
        # que no se normalizaron (porque aparecieron en columnas
        # posteriores). Los normalizamos aqui, pero solo si no son cero
        # para evitar divisiones por cero.
        for col in range(3):
            p = self.m[col, col]
            if not es_cero(p) and not es_cero(p - 1):
                self._normalizar_fila(col, p)

        # -- FASE 2: Sustitucion hacia atras --
        # Ahora recorremos las columnas de derecha a izquierda (2, 1, 0)
        # y eliminamos los elementos que estan arriba de cada pivote.
        # Esto convierte la forma escalonada en forma escalonada reducida
        # (idealmente, la matriz identidad en las primeras 3 columnas).
        for col in range(2, -1, -1):
            # Si no hay pivote en esta columna, saltamos
            if es_cero(self.m[col, col]):
                continue
            # Recorremos las filas por encima de la diagonal
            for fila in range(col - 1, -1, -1):
                if not es_cero(self.m[fila, col]):
                    self._eliminar_elemento(fila, col, col, fase='atras')

        # -- Determinar tipo de solucion --
        # Analizamos la matriz reducida para clasificar el resultado
        tipo = self._determinar_tipo()

        # Construir el diccionario de resultado
        resultado = {
            'tipo': tipo,
            'pasos': self.pasos,
            'analisis': self.analisis,
            'advertencias': self.advertencias
        }

        # Si la solucion es unica, extraemos los valores de x, y, z
        # directamente de la ultima columna de la matriz reducida.
        # En la forma escalonada reducida (identidad), la fila i tiene
        # un 1 en la columna i y ceros en las demas, asi que el valor
        # de la variable i esta en la columna 3 (termino independiente).
        if tipo == 'unica':
            # es_cero() convierte valores residuales a 0 limpio
            x = 0.0 if es_cero(self.m[0, 3]) else float(self.m[0, 3])
            y = 0.0 if es_cero(self.m[1, 3]) else float(self.m[1, 3])
            z = 0.0 if es_cero(self.m[2, 3]) else float(self.m[2, 3])

            # Formatear los valores para mostrar en la interfaz
            resultado['valores'] = {
                'x': formato_numero(x),
                'y': formato_numero(y),
                'z': formato_numero(z)
            }

            # Registrar el paso final indicando que se obtuvo la identidad
            self._registrar_paso(
                titulo='Matriz identidad obtenida - Solucion encontrada',
                operacion='I | Solucion',
                explicacion=(
                    'La matriz ha sido reducida a la forma escalonada reducida '
                    'por filas (forma de Gauss-Jordan). La parte izquierda es '
                    'ahora la matriz identidad, lo que significa que cada fila '
                    'nos da directamente el valor de una variable. La solucion '
                    'se lee de la ultima columna.'
                )
            )
            # Actualizar pasos en el resultado (incluye el paso final)
            resultado['pasos'] = self.pasos

        return resultado

    def _determinar_tipo(self):
        """
        Determina el tipo de solucion del sistema una vez reducido.

        Despues de aplicar Gauss-Jordan, la matriz puede quedar en uno
        de estos estados:
            - Identidad en las 3 columnas => solucion unica
            - Fila [0 0 0 | c] con c != 0 => sin solucion (inconsistente)
            - Filas de ceros [0 0 0 | 0] => infinitas soluciones

        Estrategia:
            1. Buscar filas inconsistentes: si los 3 coeficientes son cero
               pero el termino independiente no, es una contradiccion (0 = c).
            2. Contar cuantos unos hay en la diagonal (pivotes).
            3. Confirmar con matrix_rank de numpy como verificacion extra.
        """
        # Paso 1: buscar filas inconsistentes (sin solucion)
        for i in range(3):
            # Verificar si los 3 coeficientes de esta fila son cero
            coefs_cero = all(es_cero(self.m[i, j]) for j in range(3))
            # Si los coeficientes son cero pero el termino independiente no,
            # tenemos una ecuacion del tipo 0x + 0y + 0z = c, que es imposible
            if coefs_cero and not es_cero(self.m[i, 3]):
                return 'ninguna'

        # Paso 2: contar pivotes (unos en la diagonal)
        pivotes = sum(1 for i in range(3) if not es_cero(self.m[i, i]))

        # Paso 3: confirmar con numpy calculando el rango de la submatriz
        # de coeficientes. El rango nos dice cuantas ecuaciones son
        # realmente independientes.
        rango = int(matrix_rank(self.m[:, :3], tol=EPSILON))

        # Si hay 3 pivotes y rango 3, el sistema tiene solucion unica.
        # En cualquier otro caso, tiene infinitas soluciones.
        if pivotes == 3 and rango == 3:
            return 'unica'
        return 'infinitas'


# ---------------------------------------------------------------------------
# Funcion de acceso rapido
# ---------------------------------------------------------------------------
# Esta funcion es la que usa la interfaz grafica para resolver un sistema.
# Simplifica el uso del solver: recibe la matriz, crea la instancia y
# devuelve el resultado completo en un solo paso.

def resolver_sistema(matriz_3x4):
    """
    Resuelve un sistema de ecuaciones lineales 3x3 por Gauss-Jordan.

    Es la funcion principal que llama la interfaz grafica. Internamente
    crea un GaussJordanSolver, ejecuta el algoritmo y devuelve el resultado.

    Args:
        matriz_3x4: lista de 3 listas con 4 elementos cada una
                    [[a11, a12, a13, b1], ...]

    Returns:
        dict con tipo de solucion, valores, pasos detallados y analisis
    """
    solver = GaussJordanSolver(matriz_3x4)
    return solver.resolver()


# ---------------------------------------------------------------------------
# Verificacion con numpy (funcion complementaria)
# ---------------------------------------------------------------------------
# Esta funcion permite comprobar que la solucion obtenida es correcta,
# sustituyendo los valores encontrados en las ecuaciones originales.
# Si el residuo (diferencia) es muy pequeno, la solucion es correcta.

def verificar_solucion_numpy(matriz_3x4, solucion):
    """
    Verifica una solucion sustituyendo en el sistema original usando numpy.

    Hace la multiplicacion matricial A * x y compara con b.
    Si la norma del vector residuo (A*x - b) es menor que EPSILON,
    la solucion se considera verificada.

    Args:
        matriz_3x4: sistema original (lista 3x4)
        solucion: dict con x, y, z (como strings numericos)

    Returns:
        dict con resultado de la verificacion
    """
    # Extraer la submatriz de coeficientes (3x3) y el vector b (3x1)
    A = np.array([[matriz_3x4[i][j] for j in range(3)] for i in range(3)])
    b = np.array([matriz_3x4[i][3] for i in range(3)])

    # Convertir la solucion de strings a floats
    x = np.array([
        float(solucion['x']),
        float(solucion['y']),
        float(solucion['z'])
    ])

    # Multiplicacion matricial: A @ x calcula el producto matricial.
    # El resultado deberia ser igual al vector b si la solucion es correcta.
    resultado = A @ x

    # El residuo es la norma euclidiana de la diferencia (A*x - b).
    # Si es menor que EPSILON, la solucion es correcta.
    residuo = np.linalg.norm(resultado - b)

    return {
        'Ax': resultado.tolist(),    # resultado de A*x como lista
        'b': b.tolist(),             # vector b original como lista
        'residuo': float(residuo),   # magnitud del error
        'verificado': residuo < EPSILON  # True si la solucion es correcta
    }


# ---------------------------------------------------------------------------
# Ejemplos predefinidos
# ---------------------------------------------------------------------------
# Estos son los tres sistemas de ejemplo que aparecen como botones en la
# interfaz grafica. Cada uno representa uno de los tres casos posibles
# de un sistema de ecuaciones lineales 3x3.

EJEMPLOS = {
    # Solucion unica: el determinante es distinto de cero, los tres planos
    # se cruzan en un solo punto. La respuesta es x=2, y=3, z=-1.
    'unica': {
        'nombre': 'Solucion unica',
        'matriz': [[2, 1, -1, 8], [-3, -1, 2, -11], [-2, 1, 2, -3]],
        'descripcion': 'Sistema con determinante distinto de cero'
    },
    # Sin solucion: las ecuaciones se contradicen entre si. Al reducir
    # la matriz aparece una fila [0 0 0 | c] con c distinto de cero,
    # lo que equivale a decir 0 = c (imposible).
    'ninguna': {
        'nombre': 'Sin solucion',
        'matriz': [[1, 1, 1, 1], [2, 2, 2, 3], [3, 3, 3, 4]],
        'descripcion': 'Sistema inconsistente (ecuaciones contradictorias)'
    },
    # Infinitas soluciones: las ecuaciones son dependientes (una es
    # combinacion lineal de las otras). Al reducir quedan filas de ceros.
    'infinitas': {
        'nombre': 'Infinitas soluciones',
        'matriz': [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]],
        'descripcion': 'Sistema indeterminado (ecuaciones dependientes)'
    }
}


# ---------------------------------------------------------------------------
# Ejecucion directa (prueba del modulo)
# ---------------------------------------------------------------------------
# Si ejecutamos este archivo directamente (no como modulo importado),
# se corren los tres ejemplos como prueba automatica para verificar
# que todo funciona correctamente.

if __name__ == '__main__':
    print("=== Prueba del modulo gauss_jordan.py ===\n")

    for nombre, ejemplo in EJEMPLOS.items():
        print(f"--- {ejemplo['nombre']} ---")
        resultado = resolver_sistema(ejemplo['matriz'])
        print(f"  Tipo: {resultado['tipo']}")
        print(f"  Pasos: {len(resultado['pasos'])}")
        print(f"  Determinante: {resultado['analisis']['determinante']}")

        # Si hay solucion unica, mostrar los valores y verificar con numpy
        if 'valores' in resultado:
            v = resultado['valores']
            print(f"  x = {v['x']}, y = {v['y']}, z = {v['z']}")

            # Verificacion usando multiplicacion matricial A*x = b
            verif = verificar_solucion_numpy(ejemplo['matriz'], v)
            print(f"  Verificacion numpy: {'OK' if verif['verificado'] else 'FALLO'}")
        print()
