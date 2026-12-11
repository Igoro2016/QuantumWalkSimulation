import json

import numpy as np
import pytest

import quantumwalksimulation as qws
from quantumwalksimulation import WalkResult, first_peak, qw, walk

from conftest import ciclo


@pytest.mark.parametrize("pt, en, kwargs", [
    ("toro", "torus", dict(L=3, n=2)),
    ("toroidal", "torus", dict(L=3, n=2)),
    ("grade", "grid", dict(dims=[3, 3])),
    ("grafo", "graph", dict(N=5, edges=ciclo(5))),
    ("hipercubo", "hypercube", dict(n=3)),
])
def test_apelidos_em_portugues(pt, en, kwargs):
    a = walk(pt, steps=20, **kwargs)
    b = walk(en, steps=20, **kwargs)
    assert a.topology == en
    assert np.array_equal(a.det_times, b.det_times)


def test_topologia_desconhecida():
    with pytest.raises(ValueError, match="desconhecida"):
        walk("esfera", steps=5)


def test_parametro_obrigatorio_da_topologia():
    with pytest.raises(TypeError, match="dims"):
        walk("grade", steps=5)


def test_simulate_e_run_false():
    sim = qws.simulate("hipercubo", n=3, steps=10, run=False)
    assert isinstance(sim, qws.HypercubeWalkSimulation)
    assert isinstance(sim.run(), WalkResult)


def test_walk_por_matriz_de_adjacencia():
    A = np.ones((4, 4)) - np.eye(4)
    res = walk("grafo", adjacency=A, steps=10)
    assert res.num_vertices == 4


def test_resultado_desempacota_como_tupla():
    res = walk("toro", L=3, n=2, steps=15)
    probs, det = res
    assert len(res) == 2
    assert res[0] is probs and res[1] is det
    assert (res.steps, res.num_vertices) == (15, 9)


def test_resumo_coerente_com_os_dados():
    res = walk("hipercubo", n=4, steps=60, num_selfloop=0)
    s = res.summary()
    assert s["num_steps"] == res.steps
    assert s["num_vertices"] == 16
    assert s["peak_step"] == res.peak_step
    assert s["max_detection"] == pytest.approx(res.peak_detection)
    assert s["max_probability_deviation"] < 1e-12
    assert res.uniform_detection == pytest.approx(1 / 16)
    assert res.amplification == pytest.approx(res.peak_detection * 16)


def test_print_summary(capsys):
    walk("toro", L=3, n=2, steps=10).print_summary()
    saida = capsys.readouterr().out
    assert "Passos" in saida and "Primeiro pico" in saida


def test_primeiro_pico():
    assert first_peak(np.full(10, 0.2)) is None
    assert first_peak(np.array([0.1, 0.3, 0.2, 0.9, 0.1])) == 3
    assert first_peak(np.array([0.1, 0.6, 0.2, 0.9, 0.1])) == 1
    assert qws.time_to_threshold(np.array([0.1, 0.3, 0.6]), 0.5) == 2
    assert qws.time_to_threshold(np.array([0.1, 0.3]), 0.5) is None


def test_csv_ida_e_volta_preserva_os_valores(tmp_path):
    res = walk("grade", dims=[3, 4], steps=12)
    p, d = tmp_path / "probs.csv", tmp_path / "det.csv"
    res.to_csv(p, d)
    probs, det = qws.load_csv(p, d)
    assert np.array_equal(probs, res.probs)
    assert np.array_equal(det, res.det_times)


def test_json(tmp_path):
    res = walk("toro", L=3, n=1, steps=5)
    p, d = tmp_path / "p.json", tmp_path / "d.json"
    res.to_json(p, d)
    assert np.allclose(json.loads(p.read_text(encoding="utf-8")), res.probs)
    probs, det = qws.load_json(p, d)
    assert np.array_equal(probs, res.probs)
    assert np.array_equal(det, res.det_times)


@pytest.mark.parametrize("kwargs, erro", [
    (dict(steps=0), ValueError),
    (dict(), TypeError),
    (dict(steps=5, t_f=6), TypeError),
    (dict(steps=5, marked=[9]), ValueError),
    (dict(steps=5, marked=[1, 1]), ValueError),
    (dict(steps=5, marked=[]), ValueError),
    (dict(steps=5, marked=[0], marked_vertices=[1]), TypeError),
    (dict(steps=5, num_selfloop=-1), ValueError),
    (dict(steps=5, num_selfloop=1, weight_value=-0.1), ValueError),
    (dict(steps=2.7), TypeError),
    (dict(steps=5, marked=[1.7]), TypeError),
    (dict(steps=5, num_selfloop=1.5), TypeError),
])
def test_parametros_invalidos(kwargs, erro):
    with pytest.raises(erro):
        walk("toro", L=3, n=2, **kwargs)


def test_qw_compatibilidade_com_0_1():
    r = qw(base=2, degree=4, num_selfloop=2, t_f=40, weight_value=0.5,
           marked_vertices=[0], inverted_self_loops=1, structure="hypercube")
    esperado = qws.HypercubeWalkSimulation(n=4, steps=40, num_selfloop=2, weight_value=0.5,
                                           oracle_mode="partial").run()
    assert np.array_equal(r.det_times, esperado.det_times)
    probs, det = r
    assert probs.shape == (41, 16)
    assert isinstance(r, qws.QWResult) and isinstance(r, WalkResult)
    assert (r.structure, r.N, r.n_dims, r.coin_dim) == ("hypercube", 16, 4, 6)


def test_qw_grade_periodica_e_o_toro():
    r = qw(base=4, degree=4, num_selfloop=0, t_f=30, weight_value=0,
           marked_vertices=[0], structure="grid")
    toro = walk("toro", L=4, n=2, steps=30, oracle_mode="partial")
    assert np.array_equal(r.det_times, toro.det_times)


@pytest.mark.parametrize("kwargs", [
    dict(base=3, degree=4, structure="hypercube"),
    dict(base=4, degree=3, structure="grid"),
    dict(base=4, degree=4, structure="esfera"),
])
def test_qw_parametros_invalidos(kwargs):
    with pytest.raises(ValueError):
        qw(num_selfloop=0, t_f=5, weight_value=0, marked_vertices=[0], **kwargs)


def test_inteiros_do_numpy_sao_aceitos():
    res = walk("toro", L=np.int64(3), n=np.int64(2), steps=np.int32(5), marked=np.array([0, 4]))
    assert res.probs.shape == (6, 9)


def test_utilitarios_do_grafo_toroidal():
    A = qws.adjacency_matrix(3, 2)
    assert A.sum(axis=1).tolist() == [4.0] * 9
    assert qws.degree(3, 2, num_selfloop=1) == 5
    assert np.allclose(qws.laplacian_matrix(3, 2, num_selfloop=2).sum(axis=1), 0)
    assert qws.spectral_gap(3, 1) == pytest.approx(3.0)
    assert qws.vertex_list(3, 2)[5] == (1, 2)


def test_versao_vem_dos_metadados():
    assert qws.__version__ != "0.0.0"


def test_graficos():
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib
    matplotlib.use("Agg")
    res = walk("toro", L=3, n=2, steps=20)
    assert res.plot_detection(show=False) is not None
    assert res.plot_heatmap(show=False) is not None
    plt.close("all")
