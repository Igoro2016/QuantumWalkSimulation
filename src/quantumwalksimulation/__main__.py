"""
Linha de comando.

$ quantumwalksimulation torus --L 3 --n 2 --steps 100
$ quantumwalksimulation grade --dims 4 4 --steps 50 --marked 0
$ quantumwalksimulation hipercubo --n 4 --steps 40 --probs probs.csv --det det.csv
$ quantumwalksimulation grafo --N 5 --edges 0 1 1 2 2 3 3 4 4 0 --steps 50
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence, Tuple

from quantumwalksimulation.easy import normalize_topology, walk
from quantumwalksimulation.engine import WEIGHT_NAMES


def _edge_pairs(values: Sequence[int]) -> List[Tuple[int, int]]:
    if len(values) % 2 != 0:
        raise SystemExit("--edges precisa de um número par de inteiros: u0 v0 u1 v1 ...")
    return [(values[i], values[i + 1]) for i in range(0, len(values), 2)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantumwalksimulation",
        description="Caminhada quântica discreta com moeda (DTQW).",
    )
    sub = parser.add_subparsers(dest="topology", required=True)

    torus = sub.add_parser("torus", aliases=["toroidal", "toro"], help="toro T(L, n)")
    torus.add_argument("--L", type=int, required=True, help="vértices por dimensão")
    torus.add_argument("--n", type=int, required=True, help="número de dimensões")

    grid = sub.add_parser("grid", aliases=["grade"], help="grade finita")
    grid.add_argument("--dims", nargs="+", type=int, required=True)

    graph = sub.add_parser("graph", aliases=["grafo"], help="grafo arbitrário")
    graph.add_argument("--N", type=int, required=True)
    graph.add_argument("--edges", nargs="+", type=int, required=True,
                       help="lista plana de arestas: u0 v0 u1 v1 ...")

    cube = sub.add_parser("hypercube", aliases=["hipercubo"], help="hipercubo Q_n")
    cube.add_argument("--n", type=int, required=True)

    for p in (torus, grid, graph, cube):
        p.add_argument("--steps", type=int, required=True)
        p.add_argument("--marked", nargs="+", type=int, default=None)
        p.add_argument("--num-selfloop", type=int, default=None)
        p.add_argument("--weight", type=float, default=None, help="peso l dos self-loops")
        p.add_argument("--weight-name", choices=WEIGHT_NAMES, default=None)
        p.add_argument("--oracle", choices=("partial", "total"), default=None)
        p.add_argument("--inverted-self-loops", type=int, default=1)
        p.add_argument("--probs", default=None, help="CSV de saída de probs")
        p.add_argument("--det", default=None, help="CSV de saída de det_times")
        p.add_argument("--plot", action="store_true", help="mostra a curva de detecção")
        p.add_argument("--summary", action="store_true", help="imprime o resumo")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _executar(args)
    except (ValueError, TypeError) as erro:
        mensagem = str(erro).replace("informe weight_value", "informe --weight")
        parser.error(mensagem)
        return 2


def _executar(args: argparse.Namespace) -> int:
    kind = normalize_topology(args.topology)
    options = dict(
        steps=args.steps,
        marked=args.marked,
        num_selfloop=args.num_selfloop,
        weight_value=args.weight,
        weight_name=args.weight_name,
        oracle_mode=args.oracle,
        inverted_self_loops=args.inverted_self_loops,
    )
    if kind == "torus":
        result = walk(kind, L=args.L, n=args.n, **options)
    elif kind == "grid":
        result = walk(kind, dims=args.dims, **options)
    elif kind == "graph":
        result = walk(kind, N=args.N, edges=_edge_pairs(args.edges), **options)
    else:
        result = walk(kind, n=args.n, **options)

    if bool(args.probs) != bool(args.det):
        raise SystemExit("informe --probs e --det juntos.")
    if args.probs:
        result.to_csv(args.probs, args.det)
        print(f"CSV gravado em {args.probs} e {args.det}")
    if args.summary or not (args.probs or args.plot):
        result.print_summary()
    if args.plot:
        result.plot_detection()
    return 0


if __name__ == "__main__":
    sys.exit(main())
