import numpy as np
import pytest

from quantumwalksimulation import HypercubeWalkSimulation, self_loop_weight, walk


@pytest.mark.parametrize("n", range(1, 7))
def test_forma_e_conservacao_por_dimensao(n):
    probs, det = HypercubeWalkSimulation(n=n, steps=50).run()
    assert probs.shape == (51, 2 ** n)
    assert det.shape == (51,)
    assert np.abs(probs.sum(axis=1) - 1).max() < 1e-12


def test_hypercube_det_times_is_per_step_probability():
    res = HypercubeWalkSimulation(n=4, steps=30, marked=[0, 15]).run()
    assert res.det_times.shape == (31,)
    assert np.allclose(res.det_times, res.probs[:, [0, 15]].sum(axis=1))
    assert res.summary()["num_steps"] == 30


def test_sem_self_loop_e_a_busca_de_grover_no_hipercubo():
    res = HypercubeWalkSimulation(n=4, steps=500, num_selfloop=0).run()
    assert res.peak_detection == pytest.approx(0.40, abs=1e-4)
    assert res.first_peak_step == 5


def test_padrao_e_o_mslqw_ppi():
    sim = HypercubeWalkSimulation(n=4, steps=500)
    assert (sim.num_selfloop, sim.oracle_mode) == (1, "partial")
    assert sim.weight_value == pytest.approx(4 ** 2 / 16 * 1)
    res = sim.run()
    assert res.peak_detection == pytest.approx(0.6820, abs=1e-4)
    assert res.peak_step == 25


@pytest.mark.parametrize("nome, esperado", [
    ("rhodes_wong", 12 / 4096),
    ("souza", 12 / 4096 * 3),
    ("n2_over_N", 144 / 4096),
    ("n2_over_N_k", 144 / 4096 * 3),
])
def test_formulas_de_peso(nome, esperado):
    assert self_loop_weight(nome, 12, 4096, 3) == pytest.approx(esperado)
    sim = HypercubeWalkSimulation(n=12, steps=1, weight_name=nome, marked=[0, 3, 5])
    assert sim.weight_value == pytest.approx(esperado)


def test_peso_explicito_tem_precedencia_sobre_o_nome():
    sim = HypercubeWalkSimulation(n=4, steps=1, weight_value=0.123, weight_name="souza")
    assert sim.weight_value == 0.123


def test_nome_de_peso_desconhecido():
    with pytest.raises(ValueError, match="weight_name"):
        HypercubeWalkSimulation(n=4, steps=1, weight_name="outro")


def test_modos_de_oraculo():
    base = dict(n=4, steps=80, num_selfloop=3, weight_value=0.5)
    parcial = HypercubeWalkSimulation(oracle_mode="partial", **base).run().det_times
    total = HypercubeWalkSimulation(oracle_mode="total", **base).run().det_times
    assert np.abs(parcial - total).max() > 1e-3
    sem_loop = dict(n=4, steps=80, num_selfloop=0)
    a = HypercubeWalkSimulation(oracle_mode="partial", **sem_loop).run().det_times
    b = HypercubeWalkSimulation(oracle_mode="full", **sem_loop).run().det_times
    assert np.array_equal(a, b)


@pytest.mark.parametrize("s", [0, 4])
def test_inverted_self_loops_fora_do_intervalo(s):
    with pytest.raises(ValueError, match="inverted_self_loops"):
        HypercubeWalkSimulation(n=4, steps=1, num_selfloop=3, inverted_self_loops=s)


def test_oraculo_desconhecido():
    with pytest.raises(ValueError, match="oracle_mode"):
        HypercubeWalkSimulation(n=4, steps=1, oracle_mode="meio")


def test_marcados_antipodais():
    res = HypercubeWalkSimulation(n=5, steps=60, num_selfloop=0, marked=[0, 31]).run()
    assert res.peak_detection > 2 / 32


def test_peso_por_nome_exige_grafo_regular():
    with pytest.raises(ValueError, match="regulares"):
        walk("grid", dims=[3, 3], steps=5, num_selfloop=1, weight_name="souza")
    with pytest.raises(ValueError, match="weight_value"):
        walk("grid", dims=[3, 3], steps=5, num_selfloop=1)
    res = walk("grid", dims=[3, 3], steps=5, num_selfloop=1, weight_value=0.2)
    assert res.params["weight_value"] == 0.2
    assert res.params["weight_name"] is None


def test_peso_padrao_por_topologia_e_registrado():
    cubo = HypercubeWalkSimulation(n=4, steps=1)
    assert cubo.params()["weight_name"] == "n2_over_N_k"
    toro = walk("toro", L=4, n=2, steps=1, num_selfloop=1)
    assert toro.params["weight_name"] == "rhodes_wong"
    assert toro.params["weight_value"] == pytest.approx(4 / 16)
    explicito = HypercubeWalkSimulation(n=4, steps=1, weight_value=0.1, weight_name="souza")
    assert explicito.params()["weight_name"] is None


@pytest.mark.parametrize("kwargs", [
    dict(weight_value=0.1, weight_name="outro"),
    dict(num_selfloop=0, weight_name="outro"),
])
def test_nome_de_peso_invalido_sempre_recusado(kwargs):
    with pytest.raises(ValueError, match="weight_name"):
        HypercubeWalkSimulation(n=4, steps=1, **kwargs)


@pytest.mark.parametrize("peso", [float("nan"), float("inf")])
def test_peso_nao_finito(peso):
    with pytest.raises(ValueError, match="finito"):
        HypercubeWalkSimulation(n=4, steps=1, weight_value=peso)


# Souza et al. (2024), Tabela 3: n = 12, marcados não adjacentes. Posições fixas para o
# teste ser rápido e determinístico; a reprodução com a média de 100 posições sorteadas,
# como no artigo, está em experimentos/tabela5_souza2024.py.
MARCADOS = {2: [0, 3], 3: [0, 3, 5], 4: [0, 3, 5, 6]}


@pytest.mark.parametrize("k, nome, m, publicado", [
    (2, "rhodes_wong", 1, 0.887),
    (2, "n2_over_N", 6, 0.999),
    (3, "souza", 1, 0.999),
    (3, "n2_over_N", 4, 0.999),
    (4, "n2_over_N", 3, 0.998),
])
def test_reproduz_souza_2024(k, nome, m, publicado):
    res = HypercubeWalkSimulation(n=12, steps=400, num_selfloop=m, weight_name=nome,
                                  marked=MARCADOS[k]).run()
    assert res.peak_detection == pytest.approx(publicado, abs=2e-3)


def test_numero_otimo_de_self_loops_de_souza_2024():
    picos = [
        HypercubeWalkSimulation(n=12, steps=400, num_selfloop=m, weight_name="n2_over_N",
                                marked=MARCADOS[3]).run().peak_detection
        for m in range(1, 13)
    ]
    assert int(np.argmax(picos)) + 1 == 4
