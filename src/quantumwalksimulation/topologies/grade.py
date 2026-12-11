"""
topologies/grade.py
===================
Grade finita n-dimensional, sem periodicidade.

Os vértices da borda têm grau menor: a moeda de Grover de cada vértice atua
só sobre as direções que existem nele, e o estado inicial distribui a
amplitude do vértice igualmente entre essas direções.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from quantumwalksimulation.engine import CoinedGraph, as_int
from quantumwalksimulation.simulation import WalkSimulation


def grid_neighbors(dims: Sequence[int]) -> Tuple[List[List[int]], List[List[int]]]:
    dims = list(dims)
    N = int(np.prod(dims))
    strides = [int(np.prod(dims[i + 1:])) for i in range(len(dims))]
    neighbors: List[List[int]] = []
    for v in range(N):
        coords = [(v // strides[i]) % dims[i] for i in range(len(dims))]
        row = []
        for dim in range(len(dims)):
            for delta in (+1, -1):
                c = coords[dim] + delta
                if 0 <= c < dims[dim]:
                    row.append(v + delta * strides[dim])
        neighbors.append(row)
    partner = [[neighbors[u].index(v) for u in row] for v, row in enumerate(neighbors)]
    return neighbors, partner


class GridWalkSimulation(WalkSimulation):
    """Caminhada na grade finita ``dims[0] x dims[1] x ...``.

    Examples
    --------
    >>> sim = GridWalkSimulation(dims=[4, 4], steps=20)
    >>> probs, det = sim.run()
    >>> probs.shape
    (21, 16)
    """

    topology = "grid"

    def __init__(self, dims: Sequence[int], t_f: Optional[int] = None, **kwargs: Any) -> None:
        dims = [as_int(d, "dimensão da grade") for d in dims]
        if not dims:
            raise ValueError("informe ao menos uma dimensão.")
        if any(d < 2 for d in dims):
            raise ValueError("todas as dimensões devem ser >= 2.")
        self.dims = dims
        super().__init__(t_f, **kwargs)

    def _build_graph(self) -> CoinedGraph:
        neighbors, partner = grid_neighbors(self.dims)
        return CoinedGraph(neighbors, partner, self.num_selfloop)

    def params(self) -> Dict[str, Any]:
        return {"dims": list(self.dims), **super().params()}


GridWalk = GridWalkSimulation
