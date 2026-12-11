"""
results.py
==========
``WalkResult``: o par ``(probs, det_times)`` com análise e gráficos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union

import numpy as np

from quantumwalksimulation import analysis


@dataclass
class WalkResult:
    """Resultado de uma simulação.

    ``probs`` tem forma ``(steps + 1, N)`` e ``det_times`` forma ``(steps + 1,)``;
    a linha 0 é o estado inicial. Desempacota como tupla:
    ``probs, det_times = resultado``.
    """

    probs: np.ndarray
    det_times: np.ndarray
    topology: str = ""
    params: Dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[np.ndarray]:
        yield self.probs
        yield self.det_times

    def __len__(self) -> int:
        return 2

    def __getitem__(self, i: int) -> np.ndarray:
        return (self.probs, self.det_times)[i]

    @property
    def steps(self) -> int:
        return int(self.det_times.shape[0] - 1)

    @property
    def num_vertices(self) -> int:
        return int(self.probs.shape[1])

    @property
    def num_marked(self) -> int:
        return len(self.params.get("marked_vertices", [])) or 1

    @property
    def peak_step(self) -> int:
        """Primeiro passo que atinge o máximo de detecção da janela."""
        return analysis.peak_step(self.det_times)

    @property
    def peak_detection(self) -> float:
        return float(self.det_times.max())

    @property
    def first_peak_step(self) -> Optional[int]:
        return analysis.first_peak(self.det_times)

    @property
    def first_peak_detection(self) -> Optional[float]:
        t = self.first_peak_step
        return None if t is None else float(self.det_times[t])

    @property
    def uniform_detection(self) -> float:
        """Probabilidade de achar um marcado sorteando um vértice: ``k / N``."""
        return self.num_marked / self.num_vertices

    @property
    def amplification(self) -> float:
        return self.peak_detection / self.uniform_detection

    def summary(self) -> Dict[str, Any]:
        return analysis.summary(self.probs, self.det_times)

    def print_summary(self) -> None:
        analysis.print_summary(self.probs, self.det_times)

    def to_csv(
        self,
        probs_path: Union[str, Path] = "probs.csv",
        det_times_path: Union[str, Path] = "det_times.csv",
    ) -> None:
        analysis.to_csv(self.probs, self.det_times, probs_path, det_times_path)

    def to_json(
        self,
        probs_path: Union[str, Path] = "probs.json",
        det_times_path: Union[str, Path] = "det_times.json",
    ) -> None:
        analysis.to_json(self.probs, self.det_times, probs_path, det_times_path)

    def plot_detection(self, ax: Any = None, show: bool = True) -> Any:
        """Curva de detecção com a referência uniforme ``k/N``."""
        plt = _require_matplotlib()
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))
        ax.plot(np.arange(self.steps + 1), self.det_times, lw=1.2, label="detecção")
        ax.axhline(self.uniform_detection, color="gray", ls="--", lw=1, label="uniforme k/N")
        ax.set_xlabel("passo")
        ax.set_ylabel("probabilidade nos marcados")
        ax.set_title(self.topology or "caminhada quântica")
        ax.legend()
        if show:
            plt.show()
        return ax

    def plot_heatmap(self, ax: Any = None, show: bool = True, cmap: str = "viridis") -> Any:
        """Probabilidade por vértice ao longo dos passos."""
        plt = _require_matplotlib()
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))
        image = ax.imshow(self.probs.T, aspect="auto", origin="lower", cmap=cmap)
        ax.set_xlabel("passo")
        ax.set_ylabel("vértice")
        ax.figure.colorbar(image, ax=ax, label="probabilidade")
        if show:
            plt.show()
        return ax

    def __repr__(self) -> str:
        return (
            f"WalkResult(topology={self.topology!r}, steps={self.steps}, "
            f"N={self.num_vertices}, peak_detection={self.peak_detection:.6f}, "
            f"peak_step={self.peak_step})"
        )


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "os gráficos precisam do matplotlib: pip install 'QuantumWalkSimulation[viz]'"
        ) from exc
    return plt
