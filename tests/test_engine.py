import numpy as np
import pytest

from quantumwalksimulation import HypercubeWalkSimulation, QuantumWalkSimulation
from quantumwalksimulation.engine import CoinedGraph
from quantumwalksimulation.reference import evolution_matrix, run_reference


def test_operador_de_evolucao_e_unitario(topologia, moeda):
    sim = topologia(steps=1, marked=[0, 2], **moeda)
    U = evolution_matrix(sim)
    assert np.abs(U.conj().T @ U - np.eye(U.shape[0])).max() < 1e-13


def test_probabilidade_se_conserva_em_300_passos(topologia, moeda):
    probs, _ = topologia(steps=300, marked=[1], **moeda).run()
    assert np.abs(probs.sum(axis=1) - 1.0).max() < 1e-12


def test_estado_inicial_e_uniforme_nos_vertices(topologia, moeda):
    probs, _ = topologia(steps=1, **moeda).run()
    N = probs.shape[1]
    assert np.allclose(probs[0], 1.0 / N, atol=1e-15)


def test_vetorizado_coincide_com_a_referencia_em_lacos(topologia, moeda):
    sim = topologia(steps=25, marked=[0, 3], **moeda)
    probs, det = sim.run()
    probs_ref, det_ref = run_reference(sim)
    assert np.abs(probs - probs_ref).max() < 1e-13
    assert np.abs(det - det_ref).max() < 1e-13


def _hipercubo_por_definicao(n, m, l, marcados, s):
    """U = S (I x C) O montado direto das definições, posição v*c + d."""
    N, c = 2 ** n, n + m
    sc = np.concatenate([np.ones(n), np.full(m, np.sqrt(l / m)) if m else []])
    sc /= np.linalg.norm(sc)
    C = np.kron(np.eye(N), 2 * np.outer(sc, sc) - np.eye(c))
    S = np.zeros((N * c, N * c))
    for v in range(N):
        for d in range(n):
            S[(v ^ (1 << d)) * c + d, v * c + d] = 1
        for j in range(n, c):
            S[v * c + j, v * c + j] = 1
    o = np.ones(N * c)
    for v in marcados:
        o[v * c:v * c + n] = -1
        o[v * c + n:v * c + n + s] = -1
    return S @ C @ np.diag(o)


def test_hipercubo_bate_com_o_operador_montado_pelas_definicoes():
    sim = HypercubeWalkSimulation(n=3, steps=1, num_selfloop=2, weight_value=0.375,
                                  oracle_mode="partial", inverted_self_loops=1, marked=[0, 5])
    esperado = _hipercubo_por_definicao(3, 2, 0.375, [0, 5], 1)
    assert np.abs(evolution_matrix(sim) - esperado).max() < 1e-14


def test_toro_bate_com_o_deslocamento_flip_flop_por_definicao():
    L, n = 3, 2
    sim = QuantumWalkSimulation(L=L, n=n, steps=1, num_selfloop=0, marked=[4])
    N, c = L ** n, 2 * n
    coords = [(v // L, v % L) for v in range(N)]
    S = np.zeros((N * c, N * c))
    for v, (x, y) in enumerate(coords):
        for d, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
            u = ((x + dx) % L) * L + (y + dy) % L
            S[u * c + (d ^ 1), v * c + d] = 1
    C = np.kron(np.eye(N), np.full((c, c), 2 / c) - np.eye(c))
    o = np.ones(N * c)
    o[4 * c:5 * c] = -1
    assert np.abs(evolution_matrix(sim) - S @ C @ np.diag(o)).max() < 1e-14


def test_pareamento_que_nao_volta_e_rejeitado():
    with pytest.raises(ValueError, match="não volta"):
        CoinedGraph([[1], [0, 2], [1]], [[0], [0, 0], [0]])


def test_pareamento_que_nao_e_involucao_e_rejeitado():
    # Duas arestas entre 0 e 1: as duas de 0 voltam pela mesma de 1.
    with pytest.raises(ValueError, match="involução"):
        CoinedGraph([[1, 1], [0, 0]], [[0, 1], [1, 1]])


def test_vertice_sem_aresta_e_rejeitado():
    with pytest.raises(ValueError, match="não tem arestas"):
        CoinedGraph([[1], [0], []], [[0], [0], []])
