"""
analysis.py
===========
Análise e exportação de resultados (``probs`` e ``det_times``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

Caminho = Union[str, Path]


PEAK_TOLERANCE = 1e-12


def peak_step(det_times: np.ndarray, tolerance: float = PEAK_TOLERANCE) -> int:
    """Primeiro passo em que a curva chega ao máximo da janela.

    A tolerância evita que arredondamento na última casa decida entre máximos
    quase periódicos de mesma altura: grafos isomorfos dão o mesmo passo.
    """
    det = np.asarray(det_times, dtype=float)
    return int(np.flatnonzero(det >= det.max() - tolerance)[0])


def first_peak(det_times: np.ndarray, fraction: float = 0.5) -> Optional[int]:
    """Passo do primeiro máximo local que alcança ``fraction`` do máximo da janela.

    Em evolução unitária a curva de detecção é quase periódica, e o máximo de
    uma janela longa depende do tamanho da janela. O primeiro pico é a medida
    usual de tempo de busca. Devolve ``None`` se a curva não tem máximo local
    acima do valor inicial.
    """
    det = np.asarray(det_times, dtype=float)
    if det.size < 3:
        return None
    limiar = fraction * det.max()
    tol = 1e-12
    for t in range(1, det.size - 1):
        if det[t] > det[0] + tol and det[t] >= limiar and det[t] >= det[t - 1] and det[t] > det[t + 1]:
            return t
    return None


def time_to_threshold(det_times: np.ndarray, threshold: float) -> Optional[int]:
    """Primeiro passo com ``det_times[t] >= threshold``; ``None`` se não houver."""
    hits = np.flatnonzero(np.asarray(det_times) >= threshold)
    return int(hits[0]) if hits.size else None


def summary(probs: np.ndarray, det_times: np.ndarray) -> Dict[str, Any]:
    """Estatísticas da simulação. O passo 0 é o estado inicial."""
    probs = np.asarray(probs)
    det = np.asarray(det_times)
    peak = peak_step(det)
    primeiro = first_peak(det)
    return {
        "num_steps": int(det.size - 1),
        "num_vertices": int(probs.shape[1]),
        "initial_detection": float(det[0]),
        "max_detection": float(det.max()),
        "peak_step": peak,
        "first_peak_step": primeiro,
        "first_peak_detection": None if primeiro is None else float(det[primeiro]),
        "mean_detection": float(det.mean()),
        "final_detection": float(det[-1]),
        "max_probability_deviation": float(np.abs(probs.sum(axis=1) - 1.0).max()),
        "argmax_vertex_at_peak": int(np.argmax(probs[peak])),
    }


def print_summary(probs: np.ndarray, det_times: np.ndarray) -> None:
    s = summary(probs, det_times)
    linhas = [
        ("Passos", s["num_steps"]),
        ("Vértices", s["num_vertices"]),
        ("Detecção inicial", f"{s['initial_detection']:.6f}"),
        ("Detecção máxima", f"{s['max_detection']:.6f} (passo {s['peak_step']})"),
        ("Primeiro pico",
         "não há" if s["first_peak_step"] is None
         else f"{s['first_peak_detection']:.6f} (passo {s['first_peak_step']})"),
        ("Detecção final", f"{s['final_detection']:.6f}"),
        ("Desvio de |soma - 1|", f"{s['max_probability_deviation']:.3e}"),
    ]
    largura = max(len(nome) for nome, _ in linhas)
    for nome, valor in linhas:
        print(f"{nome.ljust(largura)} : {valor}")


def to_csv(
    probs: np.ndarray,
    det_times: np.ndarray,
    probs_path: Caminho = "probs.csv",
    det_times_path: Caminho = "det_times.csv",
    fmt: str = "%.17g",
) -> None:
    """Exporta para CSV. O formato padrão preserva o valor em dupla precisão."""
    np.savetxt(str(probs_path), np.asarray(probs), delimiter=",", fmt=fmt)
    np.savetxt(str(det_times_path), np.asarray(det_times), delimiter=",", fmt=fmt)


def load_csv(
    probs_path: Caminho = "probs.csv",
    det_times_path: Caminho = "det_times.csv",
) -> Tuple[np.ndarray, np.ndarray]:
    probs = np.loadtxt(str(probs_path), delimiter=",", ndmin=2)
    det_times = np.loadtxt(str(det_times_path), delimiter=",", ndmin=1)
    return probs, det_times


def load_json(
    probs_path: Caminho = "probs.json",
    det_times_path: Caminho = "det_times.json",
) -> Tuple[np.ndarray, np.ndarray]:
    with open(str(probs_path), encoding="utf-8") as f:
        probs = np.array(json.load(f), dtype=float)
    with open(str(det_times_path), encoding="utf-8") as f:
        det_times = np.array(json.load(f), dtype=float)
    return probs, det_times


def to_json(
    probs: np.ndarray,
    det_times: np.ndarray,
    probs_path: Caminho = "probs.json",
    det_times_path: Caminho = "det_times.json",
) -> None:
    with open(str(probs_path), "w", encoding="utf-8") as f:
        json.dump(np.asarray(probs).tolist(), f)
    with open(str(det_times_path), "w", encoding="utf-8") as f:
        json.dump(np.asarray(det_times).tolist(), f)
