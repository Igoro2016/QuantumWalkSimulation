"""Tabela 2: implementação vetorizada contra a referência em laços Python.

As duas aplicam exatamente o mesmo U ao mesmo estado inicial; a diferença é
só a vetorização. Tempo é a mediana de várias execuções.
"""

import statistics
import time

import numpy as np

from quantumwalksimulation import HypercubeWalkSimulation, QuantumWalkSimulation
from quantumwalksimulation.reference import run_reference
from _comum import gravar

PASSOS = 50
CASOS = [
    ("Toroidal T(3,2)", lambda: QuantumWalkSimulation(L=3, n=2, steps=PASSOS)),
    ("Toroidal T(4,2)", lambda: QuantumWalkSimulation(L=4, n=2, steps=PASSOS)),
    ("Toroidal T(5,2)", lambda: QuantumWalkSimulation(L=5, n=2, steps=PASSOS)),
    ("Toroidal T(3,3)", lambda: QuantumWalkSimulation(L=3, n=3, steps=PASSOS)),
    ("Toroidal T(4,3)", lambda: QuantumWalkSimulation(L=4, n=3, steps=PASSOS)),
    ("Hipercubo Q3", lambda: HypercubeWalkSimulation(n=3, steps=PASSOS, num_selfloop=0)),
    ("Hipercubo Q4", lambda: HypercubeWalkSimulation(n=4, steps=PASSOS, num_selfloop=0)),
    ("Hipercubo Q5", lambda: HypercubeWalkSimulation(n=5, steps=PASSOS, num_selfloop=0)),
    ("Hipercubo Q6", lambda: HypercubeWalkSimulation(n=6, steps=PASSOS, num_selfloop=0)),
    ("Hipercubo Q7", lambda: HypercubeWalkSimulation(n=7, steps=PASSOS, num_selfloop=0)),
]


def mediana_de_tempo(funcao, repeticoes):
    tempos = []
    for _ in range(repeticoes):
        inicio = time.perf_counter()
        saida = funcao()
        tempos.append(time.perf_counter() - inicio)
    return statistics.median(tempos), saida


linhas = []
for nome, criar in CASOS:
    sim = criar()
    t_vet, (probs, det) = mediana_de_tempo(lambda: tuple(sim.run()), 15)
    t_ref, (probs_ref, det_ref) = mediana_de_tempo(lambda: run_reference(sim), 3)
    diferenca = max(np.abs(probs - probs_ref).max(), np.abs(det - det_ref).max())
    linhas.append([nome, sim.hilbert_dim, f"{t_vet * 1e3:.2f}", f"{t_ref * 1e3:.1f}",
                   f"{t_ref / t_vet:.1f}", f"{diferenca:.1e}"])

gravar("tabela2_desempenho",
       ["caso", "dimensao_do_espaco", "vetorizado_ms", "referencia_ms", "speedup", "diferenca_maxima"],
       linhas)
