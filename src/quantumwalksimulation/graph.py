"""
graph.py
========
Utilitários do grafo toroidal ``T(L, n)``: adjacência, grau, laplaciano,
gap espectral e lista de vértices.
"""

from __future__ import annotations

import itertools
from typing import List, Tuple

import numpy as np

from quantumwalksimulation.simulation import torus_neighbors


def adjacency_matrix(L: int, n: int, num_selfloop: int = 0) -> np.ndarray:
    """Matriz de adjacência de ``T(L, n)``; com ``L = 2`` as arestas são duplas."""
    N = L ** n
    neighbors, _ = torus_neighbors(L, n)
    A = np.zeros((N, N), dtype=float)
    for v, row in enumerate(neighbors):
        for u in row:
            A[v, u] += 1.0
    A[np.diag_indices(N)] += float(num_selfloop)
    return A


def degree(L: int, n: int, num_selfloop: int = 0) -> int:
    return 2 * n + num_selfloop


def laplacian_matrix(L: int, n: int, num_selfloop: int = 0) -> np.ndarray:
    """Laplaciano ``D - A``; os self-loops se cancelam."""
    A = adjacency_matrix(L, n, num_selfloop)
    return np.diag(A.sum(axis=1)) - A


def spectral_gap(L: int, n: int, num_selfloop: int = 0) -> float:
    """Diferença entre os dois menores autovalores do laplaciano."""
    eigs = np.sort(np.linalg.eigvalsh(laplacian_matrix(L, n, num_selfloop)))
    return float(eigs[1] - eigs[0])


def vertex_list(L: int, n: int) -> List[Tuple[int, ...]]:
    """Coordenadas dos vértices, na mesma ordem dos índices da simulação."""
    return list(itertools.product(range(L), repeat=n))
