"""
topologies/hipercubo.py
=======================
Hipercubo ``Q_n``: ``N = 2^n`` vértices, grau ``n``; a aresta ``d`` de ``v``
leva a ``v XOR 2^d``.

O padrão é o MSLQW-PPI de Souza et al. (2024): um self-loop, peso
``(n^2 / N) * k`` e oráculo de inversão parcial. Com ``num_selfloop=0`` a
simulação é a busca de Shenvi, Kempe e Whaley (2003).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from quantumwalksimulation.engine import CoinedGraph
from quantumwalksimulation.simulation import WalkSimulation


def hypercube_neighbors(n: int) -> Tuple[List[List[int]], List[List[int]]]:
    vertices = np.arange(2 ** n, dtype=np.int64)
    table = np.stack([vertices ^ (1 << d) for d in range(n)], axis=1)
    partner = list(range(n))
    return table.tolist(), [partner] * (2 ** n)


class HypercubeWalkSimulation(WalkSimulation):
    """Caminhada no hipercubo ``Q_n``.

    Examples
    --------
    >>> sim = HypercubeWalkSimulation(n=4, steps=30)
    >>> res = sim.run()
    >>> res.probs.shape
    (31, 16)
    """

    topology = "hypercube"
    default_num_selfloop = 1
    default_weight_name = "n2_over_N_k"
    default_oracle_mode = "partial"

    def __init__(self, n: int, t_f: Optional[int] = None, **kwargs: Any) -> None:
        if n < 1:
            raise ValueError("n deve ser >= 1.")
        self.n = int(n)
        super().__init__(t_f, **kwargs)

    def _build_graph(self) -> CoinedGraph:
        neighbors, partner = hypercube_neighbors(self.n)
        return CoinedGraph(neighbors, partner, self.num_selfloop)

    def params(self) -> Dict[str, Any]:
        return {"n": self.n, "weight_name": self.weight_name, **super().params()}


HypercubeWalk = HypercubeWalkSimulation
