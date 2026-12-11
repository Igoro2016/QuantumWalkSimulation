"""U montado direto das definições, sem passar pelo núcleo da biblioteca.

Cada estado é um rótulo (vértice, direção) ou (vértice, self-loop j); os
vizinhos vêm das coordenadas, a moeda é 2|s_v><s_v| - I com |s_v>
normalizado, o deslocamento leva cada arco ao arco de volta e o oráculo troca
o sinal pela definição. As probabilidades por vértice têm de coincidir com as
da biblioteca em todos os passos.
"""

import itertools

import numpy as np
import pytest

from quantumwalksimulation import walk


def arcos_toro(L, n):
    vertices = list(itertools.product(range(L), repeat=n))
    indice = {c: i for i, c in enumerate(vertices)}
    arcos = []
    for c in vertices:
        for d in range(n):
            for sinal in (+1, -1):
                u = list(c)
                u[d] = (u[d] + sinal) % L
                arcos.append((indice[c], (d, sinal), indice[tuple(u)], (d, -sinal)))
    return len(vertices), arcos


def arcos_grade(dims):
    vertices = list(itertools.product(*(range(t) for t in dims)))
    indice = {c: i for i, c in enumerate(vertices)}
    arcos = []
    for c in vertices:
        for d in range(len(dims)):
            for sinal in (+1, -1):
                u = list(c)
                u[d] += sinal
                if 0 <= u[d] < dims[d]:
                    arcos.append((indice[c], (d, sinal), indice[tuple(u)], (d, -sinal)))
    return len(vertices), arcos


def arcos_hipercubo(n):
    return 2 ** n, [(v, d, v ^ (1 << d), d) for v in range(2 ** n) for d in range(n)]


def arcos_grafo(N, arestas):
    arcos = []
    for u, v in arestas:
        arcos.append((u, v, v, u))
        arcos.append((v, u, u, v))
    return N, arcos


def probabilidades_por_definicao(N, arcos, m, l, marcados, modo, s, passos):
    estados = [(v, "aresta", r) for v, r, _, _ in arcos]
    estados += [(v, "laco", j) for v in range(N) for j in range(m)]
    posicao = {e: i for i, e in enumerate(estados)}
    D = len(estados)
    do_vertice = [[i for i, e in enumerate(estados) if e[0] == v] for v in range(N)]

    S = np.zeros((D, D))
    for v, r, u, volta in arcos:
        S[posicao[(u, "aresta", volta)], posicao[(v, "aresta", r)]] = 1
    for v in range(N):
        for j in range(m):
            i = posicao[(v, "laco", j)]
            S[i, i] = 1

    C = np.zeros((D, D))
    psi = np.zeros(D, dtype=complex)
    for v in range(N):
        idx = do_vertice[v]
        sv = np.array([1.0 if estados[i][1] == "aresta" else np.sqrt(l / m) for i in idx])
        sv /= np.linalg.norm(sv)
        C[np.ix_(idx, idx)] = 2 * np.outer(sv, sv) - np.eye(len(idx))
        psi[idx] = sv / np.sqrt(N)

    O = np.ones(D)
    for i, (v, tipo, j) in enumerate(estados):
        if v in marcados and (tipo == "aresta" or modo == "total" or j < s):
            O[i] = -1
    U = S @ C @ np.diag(O)
    assert np.abs(U.T @ U - np.eye(D)).max() < 1e-13

    probs = []
    for _ in range(passos + 1):
        probs.append([np.sum(np.abs(psi[idx]) ** 2) for idx in do_vertice])
        psi = U @ psi
    return np.array(probs)


TOPOLOGIAS = {
    "toro_3x3": (dict(topology="torus", L=3, n=2), lambda: arcos_toro(3, 2)),
    "toro_L2": (dict(topology="torus", L=2, n=2), lambda: arcos_toro(2, 2)),
    "toro_3d": (dict(topology="torus", L=2, n=3), lambda: arcos_toro(2, 3)),
    "grade_3x4": (dict(topology="grid", dims=[3, 4]), lambda: arcos_grade([3, 4])),
    "grade_3d": (dict(topology="grid", dims=[2, 3, 2]), lambda: arcos_grade([2, 3, 2])),
    "grafo": (dict(topology="graph", N=6, edges=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]),
              lambda: arcos_grafo(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)])),
    "hipercubo_q3": (dict(topology="hypercube", n=3), lambda: arcos_hipercubo(3)),
    "hipercubo_q4": (dict(topology="hypercube", n=4), lambda: arcos_hipercubo(4)),
}

MOEDAS = {
    "grover": (0, 0.0, "total", 1),
    "m1_parcial": (1, 0.3, "partial", 1),
    "m3_parcial_s2": (3, 0.7, "partial", 2),
    "m3_total": (3, 0.7, "total", 1),
    "m2_peso_zero": (2, 0.0, "partial", 1),
}


@pytest.mark.parametrize("dois_marcados", [False, True], ids=["um_marcado", "dois_marcados"])
@pytest.mark.parametrize("moeda", sorted(MOEDAS))
@pytest.mark.parametrize("topologia", sorted(TOPOLOGIAS))
def test_biblioteca_coincide_com_a_definicao(topologia, moeda, dois_marcados):
    kwargs, montar = TOPOLOGIAS[topologia]
    m, l, modo, s = MOEDAS[moeda]
    N, arcos = montar()
    marcados = [1, N - 1] if dois_marcados else [0]
    passos = 30

    opcoes = dict(steps=passos, marked=marcados, num_selfloop=m, oracle_mode=modo,
                  inverted_self_loops=s)
    if m:
        opcoes["weight_value"] = l
    res = walk(**kwargs, **opcoes)
    esperado = probabilidades_por_definicao(N, arcos, m, l, set(marcados), modo, s, passos)
    assert np.abs(res.probs - esperado).max() < 1e-12
