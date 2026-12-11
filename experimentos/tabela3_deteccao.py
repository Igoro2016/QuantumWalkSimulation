"""Tabela 3: detecção com um vértice marcado, janela de 500 passos.

Além do máximo da janela, registra o primeiro pico (primeiro máximo local que
alcança metade do máximo), que é a medida usual de tempo de busca. O passo 0
é o estado inicial.
"""

from quantumwalksimulation import walk
from _comum import ciclo, gravar

PASSOS = 500
CASOS = [
    ("Toroidal T(3,2)", dict(topology="torus", L=3, n=2)),
    ("Toroidal T(4,2)", dict(topology="torus", L=4, n=2)),
    ("Grade 4x4", dict(topology="grid", dims=[4, 4])),
    ("Grafo (ciclo C6)", dict(topology="graph", N=6, edges=ciclo(6))),
    ("Hipercubo Q4 (Grover)", dict(topology="hypercube", n=4, num_selfloop=0)),
]


def pct(x):
    return "-" if x is None else f"{100 * x:.2f}%"


linhas = []
for nome, kw in CASOS:
    r = walk(steps=PASSOS, marked=[0], **kw)
    linhas.append([
        nome, r.num_vertices,
        pct(r.first_peak_detection), "-" if r.first_peak_step is None else r.first_peak_step,
        pct(r.peak_detection), r.peak_step,
        pct(r.uniform_detection), f"{r.amplification:.2f}x",
    ])

gravar("tabela3_deteccao",
       ["topologia", "N", "primeiro_pico", "passo", "maximo_janela", "passo_maximo",
        "uniforme", "razao_maximo_uniforme"],
       linhas)
