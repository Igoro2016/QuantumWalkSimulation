"""Gravação e impressão das tabelas dos experimentos."""

import csv
import platform
from pathlib import Path

import numpy as np

import quantumwalksimulation

RESULTADOS = Path(__file__).resolve().parent / "resultados"


def ciclo(N):
    return [(i, (i + 1) % N) for i in range(N)]


def ambiente():
    return (f"QuantumWalkSimulation {quantumwalksimulation.__version__}, "
            f"Python {platform.python_version()}, NumPy {np.__version__}, {platform.machine()}")


def gravar(nome, colunas, linhas):
    RESULTADOS.mkdir(exist_ok=True)
    caminho = RESULTADOS / f"{nome}.csv"
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(colunas)
        escritor.writerows(linhas)
    larguras = [max(len(str(c)), *(len(str(l[i])) for l in linhas)) for i, c in enumerate(colunas)]
    print(" | ".join(str(c).ljust(w) for c, w in zip(colunas, larguras)))
    print("-+-".join("-" * w for w in larguras))
    for linha in linhas:
        print(" | ".join(str(v).ljust(w) for v, w in zip(linha, larguras)))
    (RESULTADOS / f"{nome}_ambiente.txt").write_text(ambiente() + "\n", encoding="utf-8")
    print(f"\n{ambiente()}\ngravado em resultados/{caminho.name}")
