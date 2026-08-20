"""Compare local matrix traversal against a live FalkorDB server.

Prerequisites:
  1. Start a server:  docker compose up -d   (see docker-compose.yml)
  2. Install driver:  pip install falkordb   (see requirements-falkor.txt)

Then:
  python examples/falkor_demo.py --host localhost --port 6379

It loads the sample graph into FalkorDB, runs the same questions through both
FalkorDB (Cypher compiled to matrix algebra) and the local matrix engine, and
checks that the answers agree.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from matrix_graph import Graph, GraphQuery  # noqa: E402
from matrix_graph import falkor  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_social_graph.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=6379)
    parser.add_argument("--graph-name", default="social")
    args = parser.parse_args()

    graph = Graph.from_json(DATA)
    local = GraphQuery(graph, backend="sparse")

    try:
        fg = falkor.connect(args.host, args.port, args.graph_name)
        falkor.load_graph(fg, graph)
    except Exception as exc:
        print("Could not reach FalkorDB. Is the server running and the driver "
              f"installed?\n  {exc}")
        raise SystemExit(1)

    questions = [
        ("Mary follows (1 hop)",
         lambda: local.k_hop("Mary", "follows", 1),
         lambda: falkor.k_hop(fg, "Mary", "follows", 1)),
        ("Friends-of-friends (2 hops)",
         lambda: local.k_hop("Mary", "follows", 2),
         lambda: falkor.k_hop(fg, "Mary", "follows", 2)),
        ("Follows then Likes",
         lambda: local.pattern("Mary", ["follows", "likes"]),
         lambda: falkor.pattern(fg, "Mary", ["follows", "likes"])),
    ]

    all_ok = True
    for label, local_fn, falkor_fn in questions:
        local_ans = local_fn()
        falkor_ans = falkor_fn()
        ok = local_ans == falkor_ans
        all_ok = all_ok and ok
        print(f"[{'OK ' if ok else 'DIFF'}] {label}")
        print(f"        matrix   : {local_ans}")
        print(f"        falkordb : {falkor_ans}")

    print("\nAll answers match:", "PASS" if all_ok else "FAIL")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
