# matrix-graph-traversal

**Graph traversal expressed as matrix multiplication** — a small, runnable
project that shows how a graph can be stored as an adjacency matrix and how
"walking the graph" then becomes linear algebra. This is the core idea behind
matrix-native graph databases such as
[FalkorDB](https://github.com/FalkorDB/FalkorDB), which store edges as sparse
matrices and compile Cypher queries into matrix algebra using the
[GraphBLAS](https://graphblas.org) standard.

## Why this exists

A classic graph database answers a question like *"who do the people I follow
follow?"* by **pointer chasing**: start at a node, follow an edge, follow
another edge, and so on — one hop at a time, inherently sequential. As the graph
grows, deep multi-hop traversals get slow.

There is another way to ask the same question. Represent the graph as a matrix:

- Rows are source nodes, columns are destination nodes.
- `F[i, j] = 1` means *i follows j*. Your whole graph is now a matrix of 0s and 1s.

Then:

| Graph question | Linear algebra |
| --- | --- |
| Who does node *i* follow? (1 hop) | row *i* of `F` |
| Who do *i*'s followees follow? (2 hops) | row *i* of `F @ F` (i.e. `F²`) |
| *k* hops away | row *i* of `F ** k` |
| "*i* follows *b*, *b* likes *c*" | row *i* of `F @ L` (Follows × Likes) |

One matrix product replaces an entire level of hop-by-hop walking. Matrix
multiplication has been optimized for decades, runs in parallel on CPUs/GPUs,
and — crucially — becomes cheap when the matrices are stored **sparse** (only
the edges that exist). That is exactly what makes multi-hop traversal over large
knowledge graphs (for AI agents, RAG, recommendations) scale.

This project demonstrates the principle end to end and **proves it is correct**:
every matrix answer is checked against a plain pointer-chasing (BFS) reference,
and optionally against a real GraphBLAS engine and a live FalkorDB server.

### What the demo shows

```
Follows matrix F  (row follows column):
       Mar Bob Ali Car Dav Eri Fra
 Mary    0   1   1   0   0   0   0
  Bob    0   0   0   1   0   0   0
Alice    0   0   0   1   1   0   0
 ...

F x F = F^2  (entry [i,j] = number of 2-hop paths i -> j):
 Mary    0   0   0   2   1   0   0      # Mary reaches Carol via 2 paths, Dave via 1

Q2: Who do the people Mary follows follow?  (2 hops -> F^2)
    matrix : ['Carol', 'Dave']
    bfs    : ['Carol', 'Dave']
    cypher : MATCH (a)-[:FOLLOWS*2]->(b) WHERE a.name = $source RETURN DISTINCT b.name AS name

Benchmark: random graph, 800 nodes, ~6 out-edges/node
    memory  sparse       :  85x smaller than dense
    time    sparse F @ F :  ~1000x faster than dense
```

## Code map

```
matrix-graph-traversal/
├── src/matrix_graph/
│   ├── __init__.py            # package surface: Graph, GraphQuery, traversal, cypher
│   ├── graph.py               # Graph data structure + adjacency-matrix builders
│   ├── traversal.py           # the heart: matrix traversal + pointer-chasing reference
│   ├── queries.py             # high-level, name-based queries (matrix-backed)
│   ├── cypher.py              # translate patterns to Cypher (what FalkorDB runs)
│   ├── graphblas_backend.py   # OPTIONAL: traversal on real SuiteSparse:GraphBLAS
│   └── falkor.py              # OPTIONAL: run the Cypher against a live FalkorDB
├── examples/
│   ├── demo.py                # offline walkthrough + dense-vs-sparse benchmark
│   └── falkor_demo.py         # OPTIONAL: compare matrix results with a live server
├── tests/
│   ├── test_traversal.py      # matrix == BFS on random graphs (dense + sparse)
│   ├── test_queries.py        # expected answers on the sample social graph
│   ├── test_cypher.py         # Cypher string builder (pure, no server)
│   └── test_graphblas_backend.py  # GraphBLAS == reference (auto-skips if absent)
├── data/
│   └── sample_social_graph.json   # tiny 7-node graph with 'follows' and 'likes'
├── conftest.py                # makes src/ importable in tests without installing
├── docker-compose.yml         # OPTIONAL FalkorDB server for the live demo
├── requirements.txt           # core: numpy, scipy
├── requirements-dev.txt       # pytest (offline tests)
├── requirements-graphblas.txt # optional: python-graphblas
└── requirements-falkor.txt    # optional: falkordb driver
```

| File | Responsibility |
| --- | --- |
| `graph.py` | Holds nodes/relations and builds the adjacency matrix for a relation as **dense** (`dense_matrix`) or **sparse** (`sparse_matrix`). Handles the node↔index mapping. |
| `traversal.py` | Pure functions. `matrix_power`/`compose` do traversal via `@`; `reachable_from`/`row_counts` read out a source row. `k_hop_bfs`/`compose_bfs`/`k_hop_walk_counts` are the pointer-chasing reference used to verify correctness. Works on NumPy **and** SciPy sparse. |
| `queries.py` | `GraphQuery` — the friendly API. Ask by name (`k_hop("Mary", "follows", 2)`, `pattern("Mary", ["follows","likes"])`); each has a `*_reference` twin that answers by pointer chasing. `backend="dense"` or `"sparse"`. |
| `cypher.py` | Builds the equivalent Cypher (`k_hop_cypher`, `pattern_cypher`). Pure strings, so it is unit-tested with no server. |
| `graphblas_backend.py` | Optional. `GraphBLASQuery` runs the same traversal on real SuiteSparse:GraphBLAS via `python-graphblas`, using the boolean `any_pair` semiring — the same engine class FalkorDB is built on. |
| `falkor.py` | Optional. Loads the graph into a live FalkorDB instance and runs the generated Cypher, so you can confirm results against a production matrix-native engine. |
| `examples/demo.py` | The offline story: print `F` and `F²`, answer three questions three ways (matrix / BFS / Cypher), confirm they agree, and benchmark dense vs sparse. |
| `examples/falkor_demo.py` | The online story: same questions, matrix engine vs live FalkorDB. |

### How the pieces fit

```mermaid
flowchart TD
    JSON["data/sample_social_graph.json<br/>nodes + relations"] --> G["graph.py<br/>Graph"]
    G -->|dense_matrix / sparse_matrix| M["adjacency matrices<br/>(NumPy / SciPy)"]
    G -->|edge_indices| REF["pointer-chasing<br/>reference (BFS)"]

    M --> T["traversal.py<br/>matrix_power · compose"]
    REF --> T

    T --> Q["queries.py<br/>GraphQuery (by name)"]
    Q --> DEMO["examples/demo.py<br/>+ dense-vs-sparse benchmark"]

    Q -. verified equal .-> REF

    subgraph optional [Optional backends]
        GB["graphblas_backend.py<br/>SuiteSparse:GraphBLAS"]
        CY["cypher.py<br/>Cypher builder"] --> FK["falkor.py<br/>live FalkorDB"]
    end

    G --> GB
    G --> CY
    Q -. cross-checked .-> GB
    Q -. cross-checked .-> FK
    FK --> FDEMO["examples/falkor_demo.py"]
```

The invariant that ties everything together: **the matrix path and the
pointer-chasing path always return the same set of nodes.** The test-suite
enforces this on both the sample graph and many random graphs.

> Note on semantics: the matrix approach counts *walks* of length exactly `k`
> (nodes may repeat if the graph has cycles). The pointer-chasing reference here
> uses the same walk semantics, so they match exactly. Cypher's variable-length
> patterns (`*k`) additionally forbid reusing an edge within one path; on acyclic
> graphs (like the sample) the two coincide.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt          # numpy, scipy
pip install -r requirements-dev.txt      # pytest, for the tests
```

## Run

Offline walkthrough and benchmark (no server needed):

```bash
python examples/demo.py                       # full demo + benchmark
python examples/demo.py --skip-benchmark      # just the sample walkthrough
python examples/demo.py --nodes 2000 --avg-degree 8   # bigger benchmark
```

Run the tests (all offline):

```bash
pytest -q
```

Use it as a library:

```python
from matrix_graph import Graph, GraphQuery

g = Graph.from_json("data/sample_social_graph.json")
q = GraphQuery(g, backend="sparse")

q.k_hop("Mary", "follows", 2)            # ['Carol', 'Dave']   (F squared)
q.pattern("Mary", ["follows", "likes"])  # ['Erin', 'Frank']   (F @ L)
```

## Optional: real GraphBLAS engine

Run the identical traversal on SuiteSparse:GraphBLAS — the same engine class
FalkorDB uses — via [python-graphblas](https://github.com/python-graphblas/python-graphblas):

```bash
pip install -r requirements-graphblas.txt
python examples/demo.py     # the demo auto-detects and cross-checks it
```

## Optional: compare against a live FalkorDB

FalkorDB is a matrix-native graph database (a Redis module powered by GraphBLAS).
Start one and check that the local matrix results match a production engine:

```bash
docker compose up -d                 # starts falkordb/falkordb (ports 6379, 3000)
pip install -r requirements-falkor.txt
python examples/falkor_demo.py --host localhost --port 6379
docker compose down
```

No credentials or API keys are used anywhere in this project. If you point the
demo at a secured FalkorDB, pass connection settings via your own environment
variables rather than committing them.

## Further reading

- FalkorDB (matrix-native graph database): <https://github.com/FalkorDB/FalkorDB>
- GraphBLAS standard: <https://graphblas.org>
- python-graphblas: <https://github.com/python-graphblas/python-graphblas>
- The Cypher query language: <https://opencypher.org>
