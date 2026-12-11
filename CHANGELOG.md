# Histórico de versões

## 0.2.0 (2026-12-11)

Versão que unifica a biblioteca descrita na dissertação (`biblioteca_qw`) com
o núcleo MSLQW-PPI publicado na 0.1.x.

### Corrigido

- O wheel da 0.1.2 foi publicado sem nenhum módulo: o `pyproject.toml`
  apontava para `src/QuantumWalkSimulation`, e a pasta é
  `src/quantumwalksimulation`. A integração contínua agora instala o wheel
  num ambiente limpo e roda o exemplo do README em todo PR e em todo push no
  `main`; a publicação deve partir de um commit com essa verificação verde.
- A grade periódica de `qw(structure="grid")` usava deslocamento que mantém a
  direção da aresta. Com moeda de Grover esse deslocamento não amplifica a
  probabilidade do vértice marcado; passou a ser o flip-flop.
- O código da `biblioteca_qw` descrito na dissertação renormalizava o estado
  a cada passo, o que escondia qualquer perda de unitariedade e tornava
  trivial a medida de conservação. O núcleo unificado não renormaliza (a
  `qw()` da 0.1.x também não renormalizava).
- O exemplo do README importava `QuantumWalkSimulation`; o módulo é
  `quantumwalksimulation`.

### Mudou

- `probs` tem forma `(t_f + 1, N)` e `det_times` forma `(t_f + 1,)`: a linha
  0 é o estado inicial, e o passo `t` é o estado depois de `t` aplicações de
  `U`. Na 0.1.x a linha 0 já era o estado depois do primeiro passo.
- `qw()` devolve `QWResult`, subclasse de `WalkResult` que mantém
  `structure`, `N`, `n_dims` e `coin_dim` para leitura. O construtor com
  esses campos, da 0.1.x, não existe mais.
- O peso padrão dos self-loops passa a depender da topologia: `rhodes_wong`
  (`grau / N`) no toro e `n2_over_N_k` no hipercubo; grade finita e grafo
  exigem `weight_value`. `params["weight_name"]` registra a fórmula
  efetivamente usada, ou `None` quando o peso veio de `weight_value`.
- Licença declarada no formato SPDX (`license = "MIT"`), como exige o
  setuptools atual.
- `peak_step` é o primeiro passo que atinge o máximo da janela (tolerância
  de `1e-12`), em vez do `argmax`, que dependia de arredondamento entre
  máximos quase periódicos de mesma altura.
- As quatro topologias compartilham um só núcleo vetorizado; nenhuma monta
  matriz densa de evolução.

### Novo

- Topologias toroidal `T(L, n)`, grade finita e grafo arbitrário, além do
  hipercubo, com self-loops ponderados e oráculo de inversão total ou parcial
  em todas.
- `walk()`/`simulate()` com apelidos em português, `WalkResult` com primeiro
  pico, amplificação, resumo, exportação e gráficos, e linha de comando
  `quantumwalksimulation`.
- Fórmulas de peso `rhodes_wong`, `souza`, `n2_over_N` e `n2_over_N_k`.
- `reference.py`: implementação em laços Python e matriz densa de `U`, para
  conferência de identidade numérica e de unitariedade.
- Scripts em `experimentos/` que geram cada tabela da dissertação.

## 0.1.2 (2026-07-13)

Wheel publicado sem código (ver 0.2.0).

## 0.1.1 e 0.1.0

Função `qw()` com o MSLQW-PPI no hipercubo e na grade periódica.
