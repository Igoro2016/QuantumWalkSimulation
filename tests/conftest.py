import pytest

from quantumwalksimulation import (
    GraphWalkSimulation,
    GridWalkSimulation,
    HypercubeWalkSimulation,
    QuantumWalkSimulation,
)


def ciclo(N):
    return [(i, (i + 1) % N) for i in range(N)]


CASOS = {
    "toro": lambda **kw: QuantumWalkSimulation(L=3, n=2, **kw),
    "toro_L2": lambda **kw: QuantumWalkSimulation(L=2, n=2, **kw),
    "grade": lambda **kw: GridWalkSimulation(dims=[3, 4], **kw),
    "grafo": lambda **kw: GraphWalkSimulation(N=6, edges=ciclo(6) + [(0, 3)], **kw),
    "hipercubo": lambda **kw: HypercubeWalkSimulation(n=4, **kw),
}

MOEDAS = {
    "grover": dict(num_selfloop=0),
    "lackadaisical_total": dict(num_selfloop=2, weight_value=0.4, oracle_mode="total"),
    "lackadaisical_parcial": dict(num_selfloop=3, weight_value=0.7, oracle_mode="partial",
                                  inverted_self_loops=2),
}


@pytest.fixture(params=sorted(CASOS))
def topologia(request):
    return CASOS[request.param]


@pytest.fixture(params=sorted(MOEDAS))
def moeda(request):
    return MOEDAS[request.param]
