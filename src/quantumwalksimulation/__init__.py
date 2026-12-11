"""
QuantumWalkSimulation
=====================
Simulação de caminhadas quânticas discretas com moeda em quatro topologias:
toroidal ``T(L, n)``, grade finita, grafo arbitrário e hipercubo ``Q_n``,
com self-loops ponderados (lackadaisical) e oráculo de inversão total ou
parcial (MSLQW-PPI).

>>> from quantumwalksimulation import walk
>>> res = walk("hipercubo", n=4, steps=40)
>>> res.probs.shape
(41, 16)
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("QuantumWalkSimulation")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__author__ = "Igor Gomes de Oliveira"
__license__ = "MIT"

from quantumwalksimulation.analysis import (
    first_peak,
    load_csv,
    load_json,
    peak_step,
    print_summary,
    summary,
    time_to_threshold,
    to_csv,
    to_json,
)
from quantumwalksimulation.core import QWResult, qw
from quantumwalksimulation.easy import AVAILABLE_TOPOLOGIES, simulate, walk
from quantumwalksimulation.engine import ORACLE_MODES, WEIGHT_NAMES, self_loop_weight
from quantumwalksimulation.graph import (
    adjacency_matrix,
    degree,
    laplacian_matrix,
    spectral_gap,
    vertex_list,
)
from quantumwalksimulation.results import WalkResult
from quantumwalksimulation.simulation import (
    QuantumWalkSimulation,
    ToroidalWalk,
    TorusWalk,
    WalkSimulation,
)
from quantumwalksimulation.topologies import (
    GraphWalk,
    GraphWalkSimulation,
    GridWalk,
    GridWalkSimulation,
    HypercubeWalk,
    HypercubeWalkSimulation,
)

__all__ = [
    "walk",
    "simulate",
    "qw",
    "AVAILABLE_TOPOLOGIES",
    "ORACLE_MODES",
    "WEIGHT_NAMES",
    "self_loop_weight",
    "WalkSimulation",
    "QuantumWalkSimulation",
    "ToroidalWalk",
    "TorusWalk",
    "GridWalkSimulation",
    "GridWalk",
    "GraphWalkSimulation",
    "GraphWalk",
    "HypercubeWalkSimulation",
    "HypercubeWalk",
    "WalkResult",
    "QWResult",
    "summary",
    "print_summary",
    "first_peak",
    "peak_step",
    "time_to_threshold",
    "to_csv",
    "to_json",
    "load_csv",
    "load_json",
    "adjacency_matrix",
    "degree",
    "laplacian_matrix",
    "spectral_gap",
    "vertex_list",
    "__version__",
]
