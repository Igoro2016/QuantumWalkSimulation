"""
engine.py
=========
Núcleo vetorizado da caminhada quântica discreta com moeda, comum a todas as
topologias.

O estado vive no espaço das posições de moeda: cada vértice ``v`` tem uma
posição para cada aresta incidente (o arco ``v -> u``) e uma para cada
self-loop. Um passo da evolução é

    U = S . C . O

- ``O``: oráculo; troca o sinal das posições dos vértices marcados (todas as
  arestas e, conforme o modo, todos ou só ``s`` dos self-loops);
- ``C``: moeda de Grover com self-loops ponderados, ``C_v = 2|s_v><s_v| - I``
  em cada vértice, com ``|s_v>`` proporcional a ``(1, ..., 1, sqrt(l/m), ...)``;
- ``S``: deslocamento flip-flop; o arco ``v -> u`` passa a ser o arco
  ``u -> v`` e os self-loops ficam onde estão.

O oráculo vem antes da moeda, então o vértice marcado recebe ``-C_v``
(formulação de Wong, 2015). Com ``m = 0`` e um vértice marcado ela coincide
com a busca de Shenvi, Kempe e Whaley (2003) e com a de Ambainis, Kempe e
Rivosh (2005), que usam ``-I``; com vários marcados as duas diferem. Com
``m > 0`` e inversão parcial é o MSLQW-PPI de Souza et al. (2024).
"""

from __future__ import annotations

import math
import operator
from typing import Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

ORACLE_MODES = ("partial", "total")
_ORACLE_ALIASES = {"partial": "partial", "parcial": "partial",
                   "total": "total", "full": "total"}

WEIGHT_NAMES = ("rhodes_wong", "souza", "n2_over_N", "n2_over_N_k")


class Coin(NamedTuple):
    weights: np.ndarray
    factor: np.ndarray
    norm: np.ndarray


class CoinedGraph:
    """Grafo pronto para a caminhada: posições de moeda e o deslocamento.

    Parameters
    ----------
    neighbors : list of sequences
        ``neighbors[v][i]`` é o vértice alcançado pela ``i``-ésima aresta de ``v``.
    partner : list of sequences
        ``partner[v][i]`` é o índice, na lista de ``neighbors[u]``, da aresta
        que volta de ``u`` para ``v``. O par define o deslocamento flip-flop e
        resolve arestas múltiplas (toro com ``L = 2``).
    num_selfloop : int
        Self-loops por vértice.
    """

    def __init__(
        self,
        neighbors: Sequence[Sequence[int]],
        partner: Sequence[Sequence[int]],
        num_selfloop: int = 0,
    ) -> None:
        if num_selfloop < 0:
            raise ValueError("num_selfloop deve ser >= 0.")
        N = len(neighbors)
        if N < 1:
            raise ValueError("o grafo precisa de ao menos um vértice.")
        degrees = np.array([len(nb) for nb in neighbors], dtype=np.int64)
        if np.any(degrees == 0):
            isolado = int(np.flatnonzero(degrees == 0)[0])
            raise ValueError(f"o vértice {isolado} não tem arestas.")

        self.num_vertices = N
        self.num_selfloop = int(num_selfloop)
        self.degrees = degrees
        sizes = degrees + self.num_selfloop
        self.starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
        self.dim = int(sizes.sum())
        self.slot_vertex = np.repeat(np.arange(N, dtype=np.int64), sizes)

        # Posição dentro do vértice: arestas em 0..deg-1, self-loops depois.
        local = np.arange(self.dim, dtype=np.int64) - self.starts[self.slot_vertex]
        self.is_edge = local < degrees[self.slot_vertex]
        self.selfloop_rank = np.where(self.is_edge, -1, local - degrees[self.slot_vertex])

        destination = np.arange(self.dim, dtype=np.int64)
        for v in range(N):
            if len(partner[v]) != degrees[v]:
                raise ValueError(f"partner[{v}] tem tamanho diferente de neighbors[{v}].")
            for i, u in enumerate(neighbors[v]):
                j = partner[v][i]
                if not 0 <= j < len(neighbors[u]) or neighbors[u][j] != v:
                    raise ValueError(f"a aresta {i} de {v} não volta por partner[{v}][{i}] = {j}.")
                destination[self.starts[v] + i] = self.starts[u] + j
        if not np.array_equal(destination[destination], np.arange(self.dim)):
            raise ValueError("o pareamento das arestas deve ser uma involução (ida e volta).")
        self.shift_destination = destination
        # x_novo[destino[i]] = x[i]  equivale a  x_novo = x[origem]
        self.shift_source = np.empty_like(destination)
        self.shift_source[destination] = np.arange(self.dim, dtype=np.int64)

    @property
    def is_regular(self) -> bool:
        return bool(np.all(self.degrees == self.degrees[0]))

    def coin(self, weight: float) -> "Coin":
        """Moeda de Grover com self-loops de peso total ``weight``.

        ``C_v = 2|s_v><s_v| - I`` é aplicada como ``f_v w (w . x) - x``, com
        ``w = (1, ..., 1, sqrt(l/m), ...)`` sem normalizar e
        ``f_v = 2 / (grau(v) + l)``. Sem self-loops os pesos são exatamente 1 e
        o arredondamento fica restrito ao fator ``f_v``.
        """
        m = self.num_selfloop
        if m > 0 and not (math.isfinite(weight) and weight >= 0):
            raise ValueError(f"o peso do self-loop deve ser finito e >= 0; recebido {weight}.")
        w = np.ones(self.dim, dtype=float)
        if m > 0:
            w[~self.is_edge] = np.sqrt(weight / m)
            total = self.degrees + weight
        else:
            total = self.degrees.astype(float)
        return Coin(weights=w, factor=2.0 / total, norm=np.sqrt(total))

    def oracle_sign(
        self,
        marked: Iterable[int],
        oracle_mode: str = "total",
        inverted_self_loops: int = 1,
    ) -> np.ndarray:
        """Diagonal do oráculo: -1 nas posições invertidas, +1 nas demais."""
        mode = normalize_oracle_mode(oracle_mode)
        m = self.num_selfloop
        if mode == "partial" and m > 0 and not 1 <= inverted_self_loops <= m:
            raise ValueError(
                f"inverted_self_loops deve estar em [1, {m}]; recebido {inverted_self_loops}."
            )
        is_marked = np.zeros(self.num_vertices, dtype=bool)
        is_marked[list(marked)] = True
        if mode == "total" or m == 0:
            inverted = np.ones(self.dim, dtype=bool)
        else:
            inverted = self.is_edge | (self.selfloop_rank < inverted_self_loops)
        sign = np.ones(self.dim, dtype=float)
        sign[is_marked[self.slot_vertex] & inverted] = -1.0
        return sign

    def vertex_probabilities(self, state: np.ndarray) -> np.ndarray:
        return np.add.reduceat(np.abs(state) ** 2, self.starts)


def normalize_oracle_mode(oracle_mode: str) -> str:
    try:
        return _ORACLE_ALIASES[oracle_mode]
    except KeyError:
        raise ValueError(
            f"oracle_mode={oracle_mode!r} inválido. Use 'partial' ou 'total'."
        ) from None


def self_loop_weight(name: str, degree: int, N: int, k: int) -> float:
    """Peso ``l`` do self-loop pelas fórmulas da literatura.

    ``degree`` faz o papel de ``n`` nas fórmulas escritas para o hipercubo
    ``Q_n``, cujo grau é ``n``.

    - ``rhodes_wong``: ``n / N`` (Rhodes e Wong, 2020)
    - ``souza``: ``(n / N) * k`` (Souza et al., 2021)
    - ``n2_over_N``: ``n**2 / N`` (Souza et al., 2024)
    - ``n2_over_N_k``: ``(n**2 / N) * k`` (Souza et al., 2024)
    """
    if name == "rhodes_wong":
        return degree / N
    if name == "souza":
        return degree / N * k
    if name == "n2_over_N":
        return degree ** 2 / N
    if name == "n2_over_N_k":
        return degree ** 2 / N * k
    raise ValueError(f"weight_name={name!r} inválido. Use um de {list(WEIGHT_NAMES)}.")


def apply_step(
    graph: CoinedGraph, state: np.ndarray, coin: Coin, oracle: np.ndarray
) -> np.ndarray:
    """Um passo ``S . C . O`` aplicado ao vetor de estado."""
    state = state * oracle
    projection = coin.factor * np.add.reduceat(coin.weights * state, graph.starts)
    state = coin.weights * projection[graph.slot_vertex] - state
    return state[graph.shift_source]


def initial_state(graph: CoinedGraph, coin: Coin) -> np.ndarray:
    """``(1 / sqrt(N)) sum_v |v>|s_v>``."""
    scale = coin.norm[graph.slot_vertex] * np.sqrt(graph.num_vertices)
    return coin.weights.astype(complex) / scale


def evolve(
    graph: CoinedGraph,
    steps: int,
    marked: Sequence[int],
    coin: Coin,
    oracle: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aplica ``U`` ``steps`` vezes a partir do estado inicial uniforme.

    O estado inicial é ``(1 / sqrt(N)) sum_v |v>|s_v>``. Nada é renormalizado
    durante a evolução, para que a conservação de probabilidade meça de fato
    a unitariedade de ``U``.

    Returns
    -------
    probs : ndarray, shape (steps + 1, N)
        ``probs[t, v]`` é a probabilidade no vértice ``v`` depois de ``t``
        passos; a linha 0 é o estado inicial.
    det_times : ndarray, shape (steps + 1,)
        Probabilidade somada dos vértices marcados em cada passo.
    """
    N = graph.num_vertices
    state = initial_state(graph, coin)
    probs = np.empty((steps + 1, N), dtype=float)
    probs[0] = graph.vertex_probabilities(state)
    for t in range(1, steps + 1):
        state = apply_step(graph, state, coin, oracle)
        probs[t] = graph.vertex_probabilities(state)
    det_times = probs[:, list(marked)].sum(axis=1)
    return probs, det_times


def check_marked(marked: Iterable[int], N: int) -> List[int]:
    values = [as_int(v, "vértice marcado") for v in marked]
    if not values:
        raise ValueError("informe ao menos um vértice marcado.")
    if len(set(values)) != len(values):
        raise ValueError(f"vértices marcados repetidos: {values}.")
    fora = [v for v in values if not 0 <= v < N]
    if fora:
        raise ValueError(f"vértices marcados fora de [0, {N}): {fora}.")
    return values


def check_steps(t_f: Optional[int], steps: Optional[int]) -> int:
    if t_f is not None and steps is not None and t_f != steps:
        raise TypeError("informe t_f ou steps, não os dois com valores diferentes.")
    value = t_f if t_f is not None else steps
    if value is None:
        raise TypeError("informe o número de passos (t_f ou steps).")
    value = as_int(value, "número de passos")
    if value < 1:
        raise ValueError("o número de passos deve ser >= 1.")
    return value


def as_int(value: object, nome: str) -> int:
    """Inteiro exato; recusa 2.7 em vez de truncar para 2."""
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{nome} deve ser inteiro; recebido {value!r}.") from None
