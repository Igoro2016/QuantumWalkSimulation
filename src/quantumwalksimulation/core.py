"""
core.py
=======
``qw()``: a interface das versões 0.1.x, mantida por compatibilidade.

``structure="hypercube"`` exige ``base=2`` e usa ``degree`` como dimensão;
``structure="grid"`` (ou ``"torus"``) é a grade periódica ``base^(degree/2)``.
O oráculo é o de inversão parcial do MSLQW-PPI. Diferenças em relação à
0.1.x estão no CHANGELOG.
"""

from __future__ import annotations

from typing import List

from quantumwalksimulation.results import WalkResult
from quantumwalksimulation.simulation import QuantumWalkSimulation
from quantumwalksimulation.topologies import HypercubeWalkSimulation

QWResult = WalkResult


def qw(
    *,
    base: int,
    degree: int,
    num_selfloop: int,
    t_f: int,
    weight_value: float,
    marked_vertices: List[int],
    inverted_self_loops: int = 1,
    structure: str,
) -> WalkResult:
    """Executa o MSLQW-PPI na estrutura indicada.

    Parameters
    ----------
    base : int
        ``N = base ** n_dims``. No hipercubo deve ser 2.
    degree : int
        Grau do vértice: ``n`` no hipercubo ``Q_n``; ``2 * n_dims`` na grade.
    num_selfloop, weight_value, inverted_self_loops :
        ``m``, ``l`` e ``s`` do MSLQW-PPI.
    t_f : int
        Número de passos.
    marked_vertices : list[int]
        Vértices marcados.
    structure : {"hypercube", "grid", "torus"}
    """
    options = dict(
        t_f=t_f,
        marked_vertices=marked_vertices,
        num_selfloop=num_selfloop,
        weight_value=weight_value,
        oracle_mode="partial",
        inverted_self_loops=inverted_self_loops,
    )
    if structure == "hypercube":
        if base != 2:
            raise ValueError("structure='hypercube' exige base=2.")
        return HypercubeWalkSimulation(n=degree, **options).run()
    if structure in ("grid", "torus"):
        if degree % 2 != 0:
            raise ValueError("na grade periódica degree deve ser par (2 * n_dims).")
        return QuantumWalkSimulation(L=base, n=degree // 2, **options).run()
    raise ValueError(
        f"structure={structure!r} não suportada. Use 'hypercube', 'grid' ou 'torus'."
    )
