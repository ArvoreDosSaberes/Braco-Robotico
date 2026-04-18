#!/usr/bin/env python3
"""
🤖 Simulador de Braço Robótico com 7 Graus de Liberdade (7-DOF)
================================================================

Aplicação didática para estudo de algoritmos de manipulação
de braços robóticos.

Funcionalidades:
  - Visualização interativa do braço com 7 juntas
  - Linhas pontilhadas mostrando eixos de referência
  - Arcos indicando ângulos de rotação
  - Interação via mouse (arrastar juntas)
  - Gravação de movimentos em CSV
  - Painel lateral com informações em tempo real

Uso:
  python main.py

  Ou com ambiente virtual:
  ./venv/bin/python main.py
"""

import sys
import os

# Adiciona diretório raiz ao path para imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.aplicacao import main

if __name__ == "__main__":
    main()
