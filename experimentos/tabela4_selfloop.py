"""Tabela 4: efeito do self-loop no hipercubo Q4 (um marcado, 500 passos)."""

from quantumwalksimulation import walk
from _comum import gravar

PASSOS = 500
CASOS = [
    ("Sem self-loop (Shenvi, Kempe e Whaley, 2003)", dict(num_selfloop=0)),
    ("MSLQW-PPI, m=1, peso n2/N*k, oráculo parcial", dict()),
]

linhas = []
for nome, kw in CASOS:
    r = walk("hypercube", n=4, steps=PASSOS, marked=[0], **kw)
    linhas.append([nome, f"{100 * r.first_peak_detection:.2f}%", r.first_peak_step,
                   f"{100 * r.peak_detection:.2f}%", r.peak_step])

gravar("tabela4_selfloop",
       ["configuracao", "primeiro_pico", "passo", "maximo_janela", "passo_maximo"], linhas)
