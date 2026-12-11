# QuantumWalkSimulation

Simulação de caminhadas quânticas discretas com moeda (DTQW) para busca
espacial em quatro topologias: grafo toroidal `T(L, n)`, grade finita, grafo
arbitrário e hipercubo `Q_n`. Todas aceitam self-loops ponderados
(caminhada lackadaisical) e oráculo de inversão total ou parcial, o que
inclui o modelo MSLQW-PPI de Souza et al. (2024).

A biblioteca acompanha a dissertação de mestrado de Igor Gomes de Oliveira
no Programa de Pós-Graduação em Informática Aplicada da UFRPE.

## Instalação

```bash
pip install QuantumWalkSimulation
pip install "QuantumWalkSimulation[viz]"   # com os gráficos (matplotlib)
```

Requer Python 3.9 ou superior e NumPy 1.21 ou superior.

## Uso

```python
from quantumwalksimulation import walk

res = walk("hipercubo", n=4, steps=100)   # padrão do hipercubo: MSLQW-PPI
res.peak_detection                        # 0.6820...
res.peak_step                             # 25
res.first_peak_step                       # 4

probs, det_times = res                    # também desempacota como tupla
probs.shape                               # (101, 16): linha 0 = estado inicial
```

As topologias aceitam nomes em inglês e em português:

```python
walk("toro", L=3, n=2, steps=200)                      # torus, toroidal
walk("grade", dims=[4, 4], steps=200)                  # grid
walk("grafo", N=5, edges=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], steps=200)
walk("grafo", adjacency=matriz, steps=200)             # graph
walk("hipercubo", n=6, steps=200, num_selfloop=0)      # hypercube, Grover puro
```

As classes também estão disponíveis diretamente: `QuantumWalkSimulation`
(toroidal, apelidos `ToroidalWalk` e `TorusWalk`), `GridWalkSimulation`
(`GridWalk`), `GraphWalkSimulation` (`GraphWalk`) e
`HypercubeWalkSimulation` (`HypercubeWalk`). Todas têm `.run()`, que devolve
um `WalkResult`.

A função `qw()` da 0.1.x continua disponível:

```python
from quantumwalksimulation import qw

r = qw(base=2, degree=12, num_selfloop=6, t_f=400, weight_value=144 / 4096,
       marked_vertices=[0, 3], inverted_self_loops=1, structure="hypercube")
```

## Modelo

Cada vértice `v` tem uma posição de moeda por aresta incidente e uma por
self-loop. Um passo é `U = S · C · O`:

- `O`, oráculo: troca o sinal das posições dos vértices marcados. No modo
  `total`, todas; no modo `partial`, as arestas e `s` dos `m` self-loops.
- `C`, moeda de Grover com self-loops: `C_v = 2|s_v⟩⟨s_v| - I`, com `|s_v⟩`
  proporcional a `(1, ..., 1, √(l/m), ..., √(l/m))`.
- `S`, deslocamento flip-flop: o arco `v → u` passa a ser `u → v`; os
  self-loops ficam.

O estado inicial é `(1/√N) Σ_v |v⟩|s_v⟩`, uniforme nos vértices. O estado
nunca é renormalizado durante a evolução, de modo que a soma das
probabilidades mede a unitariedade de `U`.

| Topologia | Vértices | Grau | Observação |
|---|---|---|---|
| Toroidal `T(L, n)` | `L^n` | `2n` | periódica; com `L = 2` as arestas são duplas |
| Grade finita | `∏ dims` | até `2n` | a moeda de cada vértice atua só nas direções que existem nele |
| Grafo arbitrário | `N` | variável | formulação de Szegedy sobre arestas orientadas |
| Hipercubo `Q_n` | `2^n` | `n` | padrão: MSLQW-PPI com 1 self-loop, peso `n²/N·k`, oráculo parcial |

Em ciclos sem self-loop a moeda de Grover de grau 2 apenas troca as duas
direções; a evolução vira uma permutação com sinais e a probabilidade fica
igual a `1/N` em todos os passos. Um self-loop com peso positivo desfaz essa
simetria.

## Parâmetros

| Parâmetro | Significado |
|---|---|
| `steps` (`t_f`) | número de passos |
| `marked` (`marked_vertices`) | vértices marcados; padrão `[0]` |
| `num_selfloop` | `m`, self-loops por vértice |
| `weight_value` | `l`, peso total dos self-loops; tem precedência sobre `weight_name`. Sem peso nem nome, o toro usa `rhodes_wong` e o hipercubo `n2_over_N_k`; grade finita e grafo exigem o peso |
| `weight_name` | `rhodes_wong` (`n/N`), `souza` (`n/N·k`), `n2_over_N` (`n²/N`), `n2_over_N_k` (`n²/N·k`); só em grafos regulares, com `n` igual ao grau |
| `oracle_mode` | `total` ou `partial` |
| `inverted_self_loops` | `s` do oráculo parcial, `1 ≤ s ≤ m` |

## Resultado

`WalkResult` reúne `probs` (forma `(steps + 1, N)`) e `det_times`
(probabilidade somada dos marcados em cada passo) e oferece `peak_step`,
`peak_detection`, `first_peak_step`, `first_peak_detection`,
`uniform_detection` (`k/N`), `amplification`, `summary()`,
`print_summary()`, `to_csv()`, `to_json()` (com `load_csv()` e `load_json()`
para ler de volta), `plot_detection()` e
`plot_heatmap()`.

Em evolução unitária a curva de detecção é quase periódica, e o máximo de
uma janela longa depende do tamanho da janela. `first_peak_step` é o
primeiro máximo local que alcança metade do máximo da janela, a medida usual
de tempo de busca.

## Linha de comando

```bash
quantumwalksimulation toro --L 3 --n 2 --steps 100
quantumwalksimulation hipercubo --n 4 --steps 50 --probs probs.csv --det det.csv
quantumwalksimulation grafo --N 5 --edges 0 1 1 2 2 3 3 4 4 0 --steps 50 --plot
python -m quantumwalksimulation grade --dims 4 4 --steps 50 --marked 5
```

## Reprodução dos resultados

A pasta [`experimentos/`](https://github.com/Igoro2016/QuantumWalkSimulation/tree/main/experimentos) do repositório tem um script por tabela da
dissertação; cada um grava o CSV em `experimentos/resultados/`. Entre eles,
a reprodução da Tabela 3 de Souza et al. (2024) no hipercubo `n = 12`, em
que o número ótimo de self-loops coincide com o publicado nas 12
combinações.

## Desenvolvimento

```bash
pip install -e ".[dev]"
pytest
```

A suíte confere unitariedade de `U` em todas as topologias e modos de
moeda, conservação de probabilidade sem renormalização, identidade numérica
com a implementação de referência em laços, o operador do hipercubo e o do
toro contra a montagem direta pelas definições, os isomorfismos
`T(4,2) ≅ Q_4` e grade `2×2 ≅ C_4 ≅ Q_2`, e a reprodução de Souza et al.
(2024).

## Referências

- Ambainis, A.; Kempe, J.; Rivosh, A. Coins make quantum walks faster.
  *Proceedings of the 16th ACM-SIAM Symposium on Discrete Algorithms*,
  2005, p. 1099-1108.
- Portugal, R. Establishing the equivalence between Szegedy's and coined
  quantum walks using the staggered model. *Quantum Information
  Processing*, v. 15, n. 4, p. 1387-1409, 2016.
- Rhodes, M. L.; Wong, T. G. Search on vertex-transitive graphs by
  lackadaisical quantum walk. *Quantum Information Processing*, v. 19,
  n. 9, 2020.
- Shenvi, N.; Kempe, J.; Whaley, K. B. Quantum random-walk search
  algorithm. *Physical Review A*, v. 67, n. 5, 052307, 2003.
- Souza, L. S.; Carvalho, J. H. A.; Ferreira, T. A. E. Lackadaisical
  quantum walk in the hypercube to search for multiple marked vertices.
  *Brazilian Conference on Intelligent Systems (BRACIS)*, 2021, p. 249-263.
- Souza, L. S.; Carvalho, J. H. A.; Santos, H. C. T.; Ferreira, T. A. E.
  Multi-self-loop lackadaisical quantum walk with partial phase inversion.
  arXiv:2305.01121, 2024.
- Szegedy, M. Quantum speed-up of Markov chain based algorithms.
  *45th IEEE Symposium on Foundations of Computer Science*, 2004, p. 32-41.
- Wong, T. G. Grover search with lackadaisical quantum walks. *Journal of
  Physics A*, v. 48, n. 43, 435304, 2015.

## Licença

MIT.
