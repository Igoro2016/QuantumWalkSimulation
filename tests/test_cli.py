import numpy as np
import pytest

from quantumwalksimulation import walk
from quantumwalksimulation.__main__ import main


def test_resumo_no_terminal(capsys):
    assert main(["toro", "--L", "3", "--n", "2", "--steps", "20"]) == 0
    assert "Detecção máxima" in capsys.readouterr().out


def test_exporta_csv_igual_a_api(tmp_path):
    p, d = tmp_path / "p.csv", tmp_path / "d.csv"
    main(["hipercubo", "--n", "4", "--steps", "30", "--num-selfloop", "0",
          "--probs", str(p), "--det", str(d)])
    esperado = walk("hipercubo", n=4, steps=30, num_selfloop=0)
    assert np.allclose(np.loadtxt(d, delimiter=","), esperado.det_times, atol=0, rtol=0)


@pytest.mark.parametrize("args", [
    ["grade", "--dims", "3", "3", "--steps", "10", "--marked", "4"],
    ["grafo", "--N", "4", "--edges", "0", "1", "1", "2", "2", "3", "3", "0", "--steps", "10"],
    ["hypercube", "--n", "3", "--steps", "10", "--oracle", "total", "--weight-name", "souza"],
])
def test_subcomandos(args, capsys):
    assert main(args) == 0
    assert "Passos" in capsys.readouterr().out


def test_arestas_impares():
    with pytest.raises(SystemExit):
        main(["grafo", "--N", "3", "--edges", "0", "1", "2", "--steps", "5"])


def test_probs_sem_det(tmp_path):
    with pytest.raises(SystemExit):
        main(["toro", "--L", "3", "--n", "1", "--steps", "5", "--probs", str(tmp_path / "p.csv")])
