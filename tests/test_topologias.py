import numpy as np
import pytest

import quantumwalksimulation as qws

from quantumwalksimulation import (
    GraphWalkSimulation,
    GridWalkSimulation,
    HypercubeWalkSimulation,
    QuantumWalkSimulation,
    walk,
)

from conftest import ciclo


def test_toro_4x4_e_hipercubo_q4_tem_a_mesma_curva():
    # C4 x C4 é isomorfo a Q4, e o vértice 0 corresponde ao 0.
    toro = walk("torus", L=4, n=2, steps=400, num_selfloop=0).det_times
    cubo = walk("hypercube", n=4, steps=400, num_selfloop=0).det_times
    assert np.abs(toro - cubo).max() < 1e-12
    assert qws.peak_step(toro) == qws.peak_step(cubo)


def test_grade_2x2_ciclo_c4_e_q2_coincidem():
    # Sem self-loop a curva de grau 2 é constante e o teste não diria nada.
    laco = dict(steps=60, num_selfloop=1, weight_value=0.5, oracle_mode="total")
    grade = walk("grid", dims=[2, 2], **laco).det_times
    # Grade 2x2 em ordem linha: 0-1, 0-2, 1-3, 2-3.
    c4 = walk("graph", N=4, edges=[(0, 1), (0, 2), (1, 3), (2, 3)], **laco).det_times
    q2 = walk("hypercube", n=2, **laco).det_times
    assert np.ptp(grade) > 0.5
    assert np.abs(grade - c4).max() < 1e-13
    assert np.abs(grade - q2).max() < 1e-13


def test_ciclo_sem_self_loop_fica_uniforme_para_sempre():
    # Em grau 2 a moeda de Grover troca as duas direções: U vira uma
    # permutação com sinais e o módulo das amplitudes não muda.
    probs, det = walk("graph", N=6, edges=ciclo(6), steps=500)
    assert np.abs(probs - 1 / 6).max() < 1e-12
    assert np.abs(det - 1 / 6).max() < 1e-12


def test_ciclo_com_self_loop_amplifica():
    res = walk("graph", N=6, edges=ciclo(6), steps=200, num_selfloop=1, weight_value=0.5)
    assert res.peak_detection > 0.9


def test_toro_L2_tem_arestas_duplas_e_conserva():
    sim = QuantumWalkSimulation(L=2, n=2, steps=100)
    assert sim.graph.degrees.tolist() == [4, 4, 4, 4]
    probs, _ = sim.run()
    assert np.abs(probs.sum(axis=1) - 1).max() < 1e-13


def test_vizinhos_do_toro_3x3():
    sim = QuantumWalkSimulation(L=3, n=2, steps=1)
    g = sim.graph
    vizinhos = {int(g.slot_vertex[g.shift_destination[i]]) for i in range(g.starts[0], g.starts[1])}
    assert vizinhos == {1, 2, 3, 6}


def test_grau_da_grade_finita_na_borda():
    sim = GridWalkSimulation(dims=[3, 3], steps=1)
    assert sim.graph.degrees.reshape(3, 3).tolist() == [[2, 3, 2], [3, 4, 3], [2, 3, 2]]


def test_grafo_por_adjacencia_igual_por_arestas():
    arestas = ciclo(5) + [(0, 2)]
    A = np.zeros((5, 5))
    for u, v in arestas:
        A[u, v] = A[v, u] = 1
    a = GraphWalkSimulation(N=5, edges=arestas, steps=40).run().det_times
    b = GraphWalkSimulation.from_adjacency(A, steps=40).run().det_times
    assert np.array_equal(a, b)


@pytest.mark.parametrize("arestas, msg", [
    ([(0, 0), (0, 1)], "ele mesmo"),
    ([(0, 7)], "fora de"),
    ([(0, 1)], "não tem arestas"),
])
def test_grafo_com_aresta_invalida(arestas, msg):
    with pytest.raises(ValueError, match=msg):
        GraphWalkSimulation(N=3, edges=arestas, steps=5)


def test_adjacencia_invalida():
    with pytest.raises(ValueError, match="simétrica"):
        GraphWalkSimulation.from_adjacency([[0, 1], [0, 0]], steps=5)
    with pytest.raises(ValueError, match="diagonal"):
        GraphWalkSimulation.from_adjacency([[1, 1], [1, 0]], steps=5)


@pytest.mark.parametrize("kwargs", [dict(L=1, n=2), dict(L=3, n=0)])
def test_toro_com_dimensao_invalida(kwargs):
    with pytest.raises(ValueError):
        QuantumWalkSimulation(steps=5, **kwargs)


def test_grade_com_dimensao_invalida():
    with pytest.raises(ValueError):
        GridWalkSimulation(dims=[1, 4], steps=5)
    with pytest.raises(ValueError):
        GridWalkSimulation(dims=[], steps=5)


def test_hipercubo_com_dimensao_invalida():
    with pytest.raises(ValueError):
        HypercubeWalkSimulation(n=0, steps=5)
