#!/bin/bash

echo ""
echo "  Calculadora Gauss-Jordan 3x3"
echo "  =============================="
echo ""

# Directorio del script
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Verificar Python3
if ! command -v python3 &> /dev/null; then
    echo "  Error: Python3 no esta instalado."
    echo "  Instale con: sudo apt-get install python3"
    exit 1
fi

# Crear entorno virtual si no existe
if [ ! -d "venv" ]; then
    echo "  Creando entorno virtual..."
    python3 -m venv venv 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "  python3-venv no disponible. Instalando..."
        sudo apt-get install -y python3-venv python3.12-venv 2>/dev/null
        python3 -m venv venv
    fi
fi

# Activar entorno virtual
source venv/bin/activate

# Instalar dependencias si faltan
DEPS_OK=true
python3 -c "import customtkinter" 2>/dev/null || DEPS_OK=false
python3 -c "import numpy" 2>/dev/null || DEPS_OK=false
python3 -c "import sympy" 2>/dev/null || DEPS_OK=false

if [ "$DEPS_OK" = false ]; then
    echo "  Instalando dependencias (customtkinter, numpy, sympy)..."
    pip install -r requirements.txt --quiet
    echo "  Dependencias instaladas."
    echo ""
fi

echo "  Iniciando servidor..."
echo "  Se abrira la ventana de la calculadora."
echo ""

python3 calculadora.py