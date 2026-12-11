"""Tabela 5: reprodução da Tabela 3 de Souza et al. (2024), hipercubo n = 12.

Para cada k e cada fórmula de peso, varre m de 1 a 12 self-loops com oráculo
de inversão parcial (s = 1) e registra a maior probabilidade de sucesso e o m
que a produz. Os marcados são fixos e não adjacentes; o artigo tira a média
de 100 posições sorteadas. Por isso a probabilidade pode diferir do valor
publicado; a maior diferença aparece com k = 4 e peso n/N, em que a
probabilidade de sucesso depende mais da posição dos marcados.

Uso: python tabela5_souza2024.py
"""

from quantumwalksimulation import HypercubeWalkSimulation
from _comum import gravar

N_DIM, PASSOS = 12, 400
MARCADOS = {2: [0, 3], 3: [0, 3, 5], 4: [0, 3, 5, 6]}
PESOS = [("n/N", "rhodes_wong"), ("(n/N)k", "souza"), ("n2/N", "n2_over_N"), ("(n2/N)k", "n2_over_N_k")]
PUBLICADO = {
    (2, "n/N"): (0.887, 1), (2, "(n/N)k"): (0.999, 1), (2, "n2/N"): (0.999, 6), (2, "(n2/N)k"): (0.999, 12),
    (3, "n/N"): (0.750, 1), (3, "(n/N)k"): (0.999, 1), (3, "n2/N"): (0.999, 4), (3, "(n2/N)k"): (0.999, 12),
    (4, "n/N"): (0.663, 1), (4, "(n/N)k"): (0.999, 1), (4, "n2/N"): (0.998, 3), (4, "(n2/N)k"): (0.999, 12),
}

linhas = []
for k, marcados in MARCADOS.items():
    for rotulo, nome in PESOS:
        melhor_p, melhor_m = -1.0, None
        for m in range(1, 13):
            p = HypercubeWalkSimulation(n=N_DIM, steps=PASSOS, num_selfloop=m, weight_name=nome,
                                        oracle_mode="partial", inverted_self_loops=1,
                                        marked=marcados).run().peak_detection
            if p > melhor_p:
                melhor_p, melhor_m = p, m
        p_pub, m_pub = PUBLICADO[(k, rotulo)]
        linhas.append([k, rotulo, f"{melhor_p:.3f}", melhor_m, f"{p_pub:.3f}", m_pub,
                       f"{abs(melhor_p - p_pub):.4f}", "sim" if melhor_m == m_pub else "não"])

gravar("tabela5_souza2024",
       ["k", "peso", "p_obtido", "m_obtido", "p_publicado", "m_publicado", "diferenca_p", "m_igual"],
       linhas)
