"""Tabela 1: desvio máximo de |soma das probabilidades - 1| em 300 passos.

A evolução não renormaliza o estado, então o desvio mede a unitariedade de U
somada ao arredondamento acumulado em dupla precisão.
"""

import numpy as np

from quantumwalksimulation import walk
from _comum import ciclo, gravar

PASSOS = 300
CASOS = [
    ("Toroidal T(3,2)", dict(topology="torus", L=3, n=2)),
    ("Grade 4x4", dict(topology="grid", dims=[4, 4])),
    ("Grafo (ciclo C6)", dict(topology="graph", N=6, edges=ciclo(6))),
    ("Hipercubo Q4, sem self-loop", dict(topology="hypercube", n=4, num_selfloop=0)),
    ("Hipercubo Q4, MSLQW-PPI", dict(topology="hypercube", n=4)),
]

linhas = []
for nome, kw in CASOS:
    res = walk(steps=PASSOS, **kw)
    desvio = np.abs(res.probs.sum(axis=1) - 1.0).max()
    linhas.append([nome, res.num_vertices, PASSOS, f"{desvio:.3e}"])

gravar("tabela1_conservacao", ["topologia", "N", "passos", "desvio_maximo"], linhas)
