# Calculadora Gauss-Jordan 3x3

Aplicacion de escritorio en Python para resolver sistemas de ecuaciones lineales 3x3 mediante el metodo de Gauss-Jordan, mostrando el procedimiento completo paso a paso.

## Inicio rapido

```bash
# Opcion 1: Script automatico (instala dependencias y ejecuta)
./iniciar.sh

# Opcion 2: Manual
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 calculadora.py
```

Se abrira una ventana flotante de escritorio con la calculadora.

## Estructura del proyecto

| Archivo | Descripcion |
|---|---|
| `calculadora.py` | Aplicacion de escritorio (customtkinter, ventana flotante) |
| `gauss_jordan.py` | Modulo de resolucion (numpy + sympy) |
| `calculadora_gauss_jordan_gui.py` | Interfaz grafica tkinter (version anterior) |
| `index.html` | Interfaz web alternativa (standalone) |
| `requirements.txt` | Dependencias Python |
| `iniciar.sh` | Script de inicio automatico |

## Librerias utilizadas

- **customtkinter** - Interfaz grafica moderna con tema oscuro nativo
- **numpy** - Operaciones matriciales vectorizadas y pivoteo parcial
- **sympy** - Representacion simbolica, fracciones exactas y analisis algebraico
- **tkinter** - Base de la GUI (libreria estandar)
- **fractions** - Fracciones racionales (libreria estandar)
- **os, sys, math, copy, textwrap** - Utilidades del sistema (libreria estandar)

## Tipos de solucion

- **Solucion unica** - Determinante distinto de cero, los 3 planos se intersectan en un punto
- **Sin solucion** - Sistema inconsistente, ecuaciones contradictorias
- **Infinitas soluciones** - Sistema indeterminado, ecuaciones linealmente dependientes

## Requisitos

- Python 3.8 o superior
- tkinter (incluido con Python en la mayoria de distribuciones)

Uso educativo libre para estudiantes y profesores.

---

**Versión 2.0** | Desarrollado para estudiantes de álgebra lineal

