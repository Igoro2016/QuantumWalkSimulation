"""
reference.py
============
Implementação de referência, sem vetorização, e a matriz densa de ``U``.

``run_reference`` faz exatamente as mesmas operações de ``engine.evolve``,
com laços Python explícitos sobre vértices e posições de moeda. Serve para
medir o ganho da vetorização e para conferir a identidade numérica das duas
implementações. ``evolution_matrix`` monta ``U`` explicitamente, para
verificar unitariedade em sistemas pequenos.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from quantumwalksimulation.engine import apply_step, initial_state
from quantumwalksimulation.simulation import WalkSimulation


def _step_reference(sim: WalkSimulation, state: List[complex]) -> List[complex]:
    g = sim.graph
    weights = sim._coin.weights.tolist()
    factor = sim._coin.factor.tolist()
    oracle = sim._oracle.tolist()
    starts = g.starts.tolist() + [g.dim]
    after_coin = [0j] * g.dim
    for v in range(g.num_vertices):
        a, b = starts[v], starts[v + 1]
        projection = 0j
        for i in range(a, b):
            projection += weights[i] * oracle[i] * state[i]
        projection *= factor[v]
        for i in range(a, b):
            after_coin[i] = weights[i] * projection - oracle[i] * state[i]
    destination = g.shift_destination.tolist()
    new_state = [0j] * g.dim
    for i in range(g.dim):
        new_state[destination[i]] = after_coin[i]
    return new_state


def _vertex_probabilities_reference(sim: WalkSimulation, state: List[complex]) -> List[float]:
    g = sim.graph
    starts = g.starts.tolist() + [g.dim]
    probs = []
    for v in range(g.num_vertices):
        total = 0.0
        for i in range(starts[v], starts[v + 1]):
            total += state[i].real ** 2 + state[i].imag ** 2
        probs.append(total)
    return probs


def run_reference(sim: WalkSimulation) -> Tuple[np.ndarray, np.ndarray]:
    """Mesma evolução de ``sim.run()``, com laços explícitos."""
    state = initial_state(sim.graph, sim._coin).tolist()
    probs = [_vertex_probabilities_reference(sim, state)]
    for _ in range(sim.t_f):
        state = _step_reference(sim, state)
        probs.append(_vertex_probabilities_reference(sim, state))
    marked = sim.marked_vertices
    det = [sum(row[v] for v in marked) for row in probs]
    return np.array(probs), np.array(det)


def evolution_matrix(sim: WalkSimulation) -> np.ndarray:
    """``U`` denso, coluna a coluna, aplicando um passo a cada vetor da base."""
    g = sim.graph
    U = np.empty((g.dim, g.dim), dtype=complex)
    for j in range(g.dim):
        basis = np.zeros(g.dim, dtype=complex)
        basis[j] = 1.0
        U[:, j] = apply_step(g, basis, sim._coin, sim._oracle)
    return U


__all__ = ["run_reference", "evolution_matrix"]
