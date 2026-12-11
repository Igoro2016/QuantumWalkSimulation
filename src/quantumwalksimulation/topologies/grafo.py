"""
topologies/grafo.py
===================
Grafo arbitrário não direcionado, na formulação de Szegedy sobre arestas
orientadas: o estado vive nos arcos ``(u, v)``, a reflexão em torno do
estado uniforme dos arcos que saem de cada vértice faz o papel da moeda e a
troca ``(u, v) -> (v, u)`` é o deslocamento. Essa formulação coincide com a
moeda de Grover seguida do deslocamento flip-flop (Portugal, 2016), que é o
núcleo comum da biblioteca.

Em grafos de grau 2 (ciclos) sem self-loop, a moeda de Grover é a troca das
duas direções e a evolução inteira é uma permutação com sinais: a partir do
estado uniforme, a probabilidade por vértice fica igual a ``1/N`` em todos os
passos. Um self-loop com peso positivo remove essa simetria.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from quantumwalksimulation.engine import CoinedGraph, as_int
from quantumwalksimulation.simulation import WalkSimulation


def graph_neighbors(N: int, edges: Iterable[Tuple[int, int]]) -> Tuple[List[List[int]], List[List[int]]]:
    adjacency: List[set] = [set() for _ in range(N)]
    for u, v in edges:
        if not (0 <= u < N and 0 <= v < N):
            raise ValueError(f"aresta ({u}, {v}) fora de [0, {N}).")
        if u == v:
            raise ValueError(
                f"aresta ({u}, {v}) liga o vértice a ele mesmo; use num_selfloop."
            )
        adjacency[u].add(v)
        adjacency[v].add(u)
    neighbors = [sorted(nb) for nb in adjacency]
    partner = [[neighbors[u].index(v) for u in row] for v, row in enumerate(neighbors)]
    return neighbors, partner


class GraphWalkSimulation(WalkSimulation):
    """Caminhada num grafo arbitrário não direcionado.

    Examples
    --------
    >>> sim = GraphWalkSimulation(N=5, edges=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], steps=20)
    >>> probs, det = sim.run()
    >>> probs.shape
    (21, 5)
    """

    topology = "graph"

    def __init__(
        self,
        N: int,
        edges: Sequence[Tuple[int, int]],
        t_f: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        N = as_int(N, "N")
        if N < 2:
            raise ValueError("N deve ser >= 2.")
        self.N = N
        pares = [(as_int(u, "vértice da aresta"), as_int(v, "vértice da aresta")) for u, v in edges]
        self.edges = sorted({(min(u, v), max(u, v)) for u, v in pares})
        super().__init__(t_f, **kwargs)

    @classmethod
    def from_adjacency(
        cls, adjacency: Any, t_f: Optional[int] = None, **kwargs: Any
    ) -> "GraphWalkSimulation":
        """Cria a simulação a partir de uma matriz de adjacência simétrica."""
        A = np.asarray(adjacency)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("a matriz de adjacência deve ser quadrada.")
        if not np.array_equal(A != 0, (A != 0).T):
            raise ValueError("a matriz de adjacência deve ser simétrica.")
        if np.any(np.diag(A) != 0):
            raise ValueError("a diagonal deve ser nula; use num_selfloop.")
        edges = [(int(u), int(v)) for u, v in zip(*np.nonzero(np.triu(A)))]
        return cls(A.shape[0], edges, t_f, **kwargs)

    def _build_graph(self) -> CoinedGraph:
        neighbors, partner = graph_neighbors(self.N, self.edges)
        return CoinedGraph(neighbors, partner, self.num_selfloop)

    def params(self) -> Dict[str, Any]:
        return {"N": self.N, "edges": [list(e) for e in self.edges], **super().params()}


GraphWalk = GraphWalkSimulation
