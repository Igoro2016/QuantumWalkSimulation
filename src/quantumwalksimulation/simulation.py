"""
simulation.py
=============
Base comum das simulações e a topologia toroidal ``T(L, n)``.

Todas as topologias compartilham a mesma evolução (``engine.evolve``); cada
classe só descreve como os vértices se ligam.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from quantumwalksimulation.engine import (
    WEIGHT_NAMES,
    CoinedGraph,
    as_int,
    check_marked,
    check_steps,
    evolve,
    normalize_oracle_mode,
    self_loop_weight,
)
from quantumwalksimulation.results import WalkResult


class WalkSimulation:
    """Base das quatro topologias.

    Parameters
    ----------
    t_f : int
        Número de passos (>= 1). Apelido: ``steps``.
    marked_vertices : list[int], optional
        Vértices marcados. Padrão: ``[0]``. Apelido: ``marked``.
    num_selfloop : int
        Self-loops por vértice (``m``). Com 0 a moeda é a de Grover pura.
    weight_value : float, optional
        Peso ``l`` do conjunto de self-loops. Tem precedência sobre
        ``weight_name``.
    weight_name : str, optional
        Fórmula do peso: ``rhodes_wong``, ``souza``, ``n2_over_N`` ou
        ``n2_over_N_k``. Só vale para grafos regulares. Sem peso nem nome,
        o toro usa ``rhodes_wong`` (``l = grau / N``, ótimo de Wong para a
        grade periódica) e o hipercubo ``n2_over_N_k``; grade finita e grafo
        exigem peso explícito.
    oracle_mode : {"total", "partial"}
        ``total`` inverte todas as posições do vértice marcado; ``partial``
        inverte as arestas e ``inverted_self_loops`` dos self-loops.
    inverted_self_loops : int
        ``s`` do oráculo parcial, ``1 <= s <= num_selfloop``.
    """

    topology = ""
    default_num_selfloop = 0
    default_weight_name: Optional[str] = None
    default_oracle_mode = "total"

    def __init__(
        self,
        t_f: Optional[int] = None,
        *,
        marked_vertices: Optional[Sequence[int]] = None,
        num_selfloop: Optional[int] = None,
        weight_value: Optional[float] = None,
        weight_name: Optional[str] = None,
        oracle_mode: Optional[str] = None,
        inverted_self_loops: int = 1,
        steps: Optional[int] = None,
        marked: Optional[Sequence[int]] = None,
    ) -> None:
        self.t_f = check_steps(t_f, steps)
        if marked_vertices is not None and marked is not None:
            raise TypeError("informe marked_vertices ou marked, não os dois.")
        chosen = marked_vertices if marked_vertices is not None else marked
        self.num_selfloop = (self.default_num_selfloop if num_selfloop is None
                             else as_int(num_selfloop, "num_selfloop"))
        if self.num_selfloop < 0:
            raise ValueError("num_selfloop deve ser >= 0.")
        self.oracle_mode = normalize_oracle_mode(
            self.default_oracle_mode if oracle_mode is None else oracle_mode
        )
        self.inverted_self_loops = as_int(inverted_self_loops, "inverted_self_loops")

        self.graph = self._build_graph()
        self.N = self.graph.num_vertices
        self.marked_vertices = check_marked([0] if chosen is None else chosen, self.N)

        if weight_name is not None and weight_name not in WEIGHT_NAMES:
            raise ValueError(f"weight_name={weight_name!r} inválido. Use um de {list(WEIGHT_NAMES)}.")
        self.weight_name, self.weight_value = self._resolve_weight(weight_value, weight_name)
        self._coin = self.graph.coin(self.weight_value)
        self._oracle = self.graph.oracle_sign(
            self.marked_vertices, self.oracle_mode, self.inverted_self_loops
        )

    def _build_graph(self) -> CoinedGraph:
        raise NotImplementedError

    def _resolve_weight(
        self, weight_value: Optional[float], weight_name: Optional[str]
    ) -> Tuple[Optional[str], float]:
        """Devolve o nome da fórmula efetivamente usada (ou ``None``) e o peso."""
        if self.num_selfloop == 0:
            return None, 0.0
        if weight_value is not None:
            return None, float(weight_value)
        name = weight_name or self.default_weight_name
        if name is None:
            raise ValueError(
                f"informe weight_value (peso dos self-loops) para a topologia {self.topology!r}."
            )
        if not self.graph.is_regular:
            raise ValueError(
                "weight_name só vale para grafos regulares; informe weight_value."
            )
        return name, self_loop_weight(
            name, int(self.graph.degrees[0]), self.N, len(self.marked_vertices)
        )

    def params(self) -> Dict[str, Any]:
        return {
            "t_f": self.t_f,
            "marked_vertices": list(self.marked_vertices),
            "num_selfloop": self.num_selfloop,
            "weight_name": self.weight_name,
            "weight_value": self.weight_value,
            "oracle_mode": self.oracle_mode,
            "inverted_self_loops": self.inverted_self_loops,
        }

    def run(self) -> WalkResult:
        """Executa ``t_f`` passos.

        O resultado se desempacota como ``probs, det_times = sim.run()``.
        """
        probs, det_times = evolve(
            self.graph, self.t_f, self.marked_vertices, self._coin, self._oracle
        )
        return WalkResult(
            probs=probs,
            det_times=det_times,
            topology=self.topology,
            params=self.params(),
        )

    @property
    def num_vertices(self) -> int:
        return self.N

    @property
    def hilbert_dim(self) -> int:
        return self.graph.dim

    def __repr__(self) -> str:
        extras = ", ".join(f"{k}={v!r}" for k, v in self.params().items())
        return f"{type(self).__name__}(N={self.N}, {extras})"


def torus_coordinates(L: int, n: int) -> np.ndarray:
    """Coordenadas ``(N, n)`` dos vértices; a primeira é a mais significativa."""
    N = L ** n
    coords = np.empty((N, n), dtype=np.int64)
    rest = np.arange(N, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        coords[:, i] = rest % L
        rest //= L
    return coords


def _coordinates_to_index(coords: np.ndarray, L: int) -> np.ndarray:
    index = np.zeros(coords.shape[0], dtype=np.int64)
    for i in range(coords.shape[1]):
        index = index * L + coords[:, i]
    return index


def torus_neighbors(L: int, n: int) -> Tuple[List[List[int]], List[List[int]]]:
    """Vizinhos de ``T(L, n)``; a direção ``2d`` é ``+1`` e ``2d + 1`` é ``-1``."""
    coords = torus_coordinates(L, n)
    targets = []
    for dim in range(n):
        for delta in (+1, -1):
            moved = coords.copy()
            moved[:, dim] = (moved[:, dim] + delta) % L
            targets.append(_coordinates_to_index(moved, L))
    table = np.stack(targets, axis=1)
    partner = [d ^ 1 for d in range(2 * n)]
    return table.tolist(), [partner] * (L ** n)


class QuantumWalkSimulation(WalkSimulation):
    """Caminhada no grafo toroidal ``T(L, n)``: grade ``L^n`` periódica, grau ``2n``.

    Examples
    --------
    >>> sim = QuantumWalkSimulation(L=3, n=2, t_f=20)
    >>> probs, det_times = sim.run()
    >>> probs.shape
    (21, 9)
    """

    topology = "torus"
    default_weight_name = "rhodes_wong"

    def __init__(self, L: int, n: int, t_f: Optional[int] = None, **kwargs: Any) -> None:
        L, n = as_int(L, "L"), as_int(n, "n")
        if L < 2:
            raise ValueError("L deve ser >= 2.")
        if n < 1:
            raise ValueError("n deve ser >= 1.")
        self.L = L
        self.n = n
        super().__init__(t_f, **kwargs)

    def _build_graph(self) -> CoinedGraph:
        neighbors, partner = torus_neighbors(self.L, self.n)
        return CoinedGraph(neighbors, partner, self.num_selfloop)

    def params(self) -> Dict[str, Any]:
        return {"L": self.L, "n": self.n, **super().params()}


ToroidalWalk = QuantumWalkSimulation
TorusWalk = QuantumWalkSimulation
