"""Tabela 5: reprodução da Tabela 3 de Souza et al. (2024), hipercubo n = 12.

Como no artigo, a probabilidade de sucesso de cada configuração é a média
sobre 100 posições sorteadas de vértices marcados não adjacentes (distância
de Hamming de pelo menos 2 entre quaisquer dois marcados). Para cada k e
cada fórmula de peso, varre m de 1 a 12 self-loops com oráculo de inversão
parcial (s = 1) e registra a maior média e o m que a produz. As mesmas
posições são usadas para todos os valores de m; cada k tem o próprio gerador
com semente fixa, de modo que uma execução com menos amostras usa as
primeiras posições da execução completa.

O desvio padrão gravado é o da probabilidade de sucesso entre as posições
(populacional), não o erro padrão da média, que é cerca de 10 vezes menor com
100 amostras. As diferenças em relação ao artigo que ficam acima dessa
dispersão (a maior, k = 4 com peso n/N) não vêm da amostragem e também não
se reduzem com janelas de simulação mais longas; a origem não foi
identificada.

Uso: python tabela5_souza2024.py [--amostras 100] [--processos N]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from quantumwalksimulation import HypercubeWalkSimulation
from _comum import gravar

N_DIM, PASSOS, SEMENTE = 12, 400, 2024
PESOS = [("n/N", "rhodes_wong"), ("(n/N)k", "souza"), ("n2/N", "n2_over_N"), ("(n2/N)k", "n2_over_N_k")]
PUBLICADO = {
    (2, "n/N"): (0.887, 1), (2, "(n/N)k"): (0.999, 1), (2, "n2/N"): (0.999, 6), (2, "(n2/N)k"): (0.999, 12),
    (3, "n/N"): (0.750, 1), (3, "(n/N)k"): (0.999, 1), (3, "n2/N"): (0.999, 4), (3, "(n2/N)k"): (0.999, 12),
    (4, "n/N"): (0.663, 1), (4, "(n/N)k"): (0.999, 1), (4, "n2/N"): (0.998, 3), (4, "(n2/N)k"): (0.999, 12),
}


def posicoes_nao_adjacentes(k, quantidade):
    rng = np.random.default_rng([SEMENTE, k])
    sorteadas = []
    while len(sorteadas) < quantidade:
        v = [int(x) for x in rng.choice(2 ** N_DIM, size=k, replace=False)]
        if all(bin(a ^ b).count("1") >= 2 for i, a in enumerate(v) for b in v[i + 1:]):
            sorteadas.append(v)
    return sorteadas


def media_de_sucesso(tarefa):
    nome, m, posicoes = tarefa
    picos = [
        HypercubeWalkSimulation(n=N_DIM, steps=PASSOS, num_selfloop=m, weight_name=nome,
                                oracle_mode="partial", inverted_self_loops=1,
                                marked=marcados).run().peak_detection
        for marcados in posicoes
    ]
    return float(np.mean(picos)), float(np.std(picos))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--amostras", type=int, default=100)
    parser.add_argument("--processos", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.amostras < 1 or args.processos < 1:
        parser.error("--amostras e --processos devem ser >= 1")

    posicoes = {k: posicoes_nao_adjacentes(k, args.amostras) for k in (2, 3, 4)}
    tarefas = [(k, rotulo, nome, m) for k in (2, 3, 4) for rotulo, nome in PESOS for m in range(1, 13)]
    with ProcessPoolExecutor(max_workers=args.processos) as executor:
        medias = list(executor.map(media_de_sucesso, [(nome, m, posicoes[k]) for k, _, nome, m in tarefas]))
    resultado = {(k, rotulo, m): media for (k, rotulo, _, m), media in zip(tarefas, medias)}

    linhas = []
    for k in (2, 3, 4):
        for rotulo, _ in PESOS:
            m_obtido = max(range(1, 13), key=lambda m: resultado[(k, rotulo, m)][0])
            p, dp = resultado[(k, rotulo, m_obtido)]
            p_pub, m_pub = PUBLICADO[(k, rotulo)]
            linhas.append([k, rotulo, f"{p:.4f}", f"{dp:.4f}", m_obtido, f"{p_pub:.3f}", m_pub,
                           f"{abs(p - p_pub):.4f}", "sim" if m_obtido == m_pub else "não"])

    gravar("tabela5_souza2024",
           ["k", "peso", "p_obtido", "desvio_padrao", "m_obtido", "p_publicado", "m_publicado",
            "diferenca_p", "m_igual"],
           linhas)
    print(f"\n{args.amostras} posições sorteadas por k, semente {SEMENTE}")


if __name__ == "__main__":
    main()
