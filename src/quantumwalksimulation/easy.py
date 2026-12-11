"""
easy.py
=======
``walk()``: uma chamada só para as quatro topologias, com apelidos em
português.

>>> from quantumwalksimulation import walk
>>> res = walk("toro", L=3, n=2, steps=50)
>>> res.probs.shape
(51, 9)
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from quantumwalksimulation.results import WalkResult
from quantumwalksimulation.simulation import QuantumWalkSimulation, WalkSimulation
from quantumwalksimulation.topologies import (
    GraphWalkSimulation,
    GridWalkSimulation,
    HypercubeWalkSimulation,
)

AVAILABLE_TOPOLOGIES = ("torus", "grid", "graph", "hypercube")

_ALIASES = {
    "torus": "torus", "toroidal": "torus", "toro": "torus",
    "grid": "grid", "grade": "grid",
    "graph": "graph", "grafo": "graph",
    "hypercube": "hypercube", "hipercubo": "hypercube",
}


def normalize_topology(topology: str) -> str:
    try:
        return _ALIASES[topology.strip().lower()]
    except KeyError:
        raise ValueError(
            f"topologia {topology!r} desconhecida. Use uma de {sorted(_ALIASES)}."
        ) from None


def walk(
    topology: str,
    *,
    steps: Optional[int] = None,
    t_f: Optional[int] = None,
    marked: Optional[Iterable[int]] = None,
    marked_vertices: Optional[Iterable[int]] = None,
    num_selfloop: Optional[int] = None,
    weight_value: Optional[float] = None,
    weight_name: Optional[str] = None,
    oracle_mode: Optional[str] = None,
    inverted_self_loops: int = 1,
    L: Optional[int] = None,
    n: Optional[int] = None,
    dims: Optional[Sequence[int]] = None,
    N: Optional[int] = None,
    edges: Optional[Sequence[Tuple[int, int]]] = None,
    adjacency: Optional[Any] = None,
    run: bool = True,
) -> Union[WalkResult, WalkSimulation]:
    """Cria e executa a simulação na topologia pedida.

    Parameters
    ----------
    topology : str
        ``torus``/``toroidal``/``toro``, ``grid``/``grade``,
        ``graph``/``grafo`` ou ``hypercube``/``hipercubo``.
    steps : int
        Número de passos. Apelido: ``t_f``.
    marked : list[int], optional
        Vértices marcados; padrão ``[0]``. Apelido: ``marked_vertices``.
    L, n :
        Toro ``T(L, n)``; no hipercubo, só ``n``.
    dims :
        Tamanhos da grade finita.
    N, edges, adjacency :
        Grafo arbitrário, por lista de arestas ou matriz de adjacência.
    run : bool
        Com ``False`` devolve a simulação sem executar.

    Os demais parâmetros seguem ``WalkSimulation``. O que não for informado
    fica com o padrão da topologia (no hipercubo, o MSLQW-PPI).
    """
    kind = normalize_topology(topology)
    if marked is not None and marked_vertices is not None:
        raise TypeError("informe marked ou marked_vertices, não os dois.")
    chosen = marked if marked is not None else marked_vertices
    common = {
        "steps": steps,
        "t_f": t_f,
        "marked": None if chosen is None else list(chosen),
        "num_selfloop": num_selfloop,
        "weight_value": weight_value,
        "weight_name": weight_name,
        "oracle_mode": oracle_mode,
        "inverted_self_loops": inverted_self_loops,
    }
    common = {k: v for k, v in common.items() if v is not None}

    sim: WalkSimulation
    if kind == "torus":
        _require(kind, L=L, n=n)
        sim = QuantumWalkSimulation(L=L, n=n, **common)
    elif kind == "grid":
        _require(kind, dims=dims)
        sim = GridWalkSimulation(dims=dims, **common)
    elif kind == "hypercube":
        _require(kind, n=n)
        sim = HypercubeWalkSimulation(n=n, **common)
    elif adjacency is not None:
        sim = GraphWalkSimulation.from_adjacency(np.asarray(adjacency), **common)
    else:
        _require(kind, N=N, edges=edges)
        sim = GraphWalkSimulation(N=N, edges=edges, **common)

    return sim.run() if run else sim


def simulate(*args: Any, **kwargs: Any) -> Union[WalkResult, WalkSimulation]:
    """Apelido de :func:`walk`."""
    return walk(*args, **kwargs)


def _require(kind: str, **values: Any) -> None:
    faltando: List[str] = [nome for nome, valor in values.items() if valor is None]
    if faltando:
        raise TypeError(f"a topologia {kind!r} precisa de: {', '.join(faltando)}.")
