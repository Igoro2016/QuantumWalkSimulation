# Experimentos

Um script por tabela da dissertação. Cada um imprime a tabela, grava o CSV em
`resultados/` e, ao lado dele, um `_ambiente.txt` com a versão da biblioteca,
do Python, do NumPy e a arquitetura da máquina.

```bash
pip install -e ..
python tabela1_conservacao.py   # conservação de probabilidade, 300 passos
python tabela2_desempenho.py    # vetorizado contra referência em laços
python tabela3_deteccao.py      # pico de detecção por topologia, 500 passos
python tabela4_selfloop.py      # efeito do self-loop no hipercubo Q4
python tabela5_souza2024.py     # reprodução de Souza et al. (2024), n = 12, média de 100 posições
```

Convenções:

- o passo 0 é o estado inicial, e o passo `t` é o estado depois de `t`
  aplicações de `U`;
- "máximo da janela" é a maior probabilidade de detecção dentro dos passos
  simulados, e o passo correspondente é o primeiro que a atinge (tolerância
  de `1e-12`); "primeiro pico" é o primeiro máximo local que alcança metade
  desse máximo;
- a Tabela 2 mede tempo de relógio e varia com a máquina; a diferença
  numérica entre as duas implementações não varia.
- a Tabela 5 segue a metodologia do artigo: cada probabilidade é a média
  sobre 100 posições sorteadas de marcados não adjacentes, com semente fixa;
  leva cerca de 15 minutos em 10 processos (`--amostras` e `--processos`
  ajustam isso). A coluna `desvio_padrao` é a dispersão da probabilidade de
  sucesso entre as posições, não a incerteza da média. A probabilidade sai
  com quatro casas; o artigo publica três. A maior diferença em relação ao
  artigo (k = 4 com peso n/N, cerca de 0,005) fica acima dessa dispersão e
  não diminui com janelas de simulação mais longas: não vem da amostragem,
  e a origem não foi identificada.

Os CSV em `resultados/` são os da última execução registrada no repositório.
