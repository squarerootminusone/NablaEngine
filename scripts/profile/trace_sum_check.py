"""Unit check for scripts/profile/trace_sum.py: window stage split, graph count, and H2D/D2H copy exposure (CPU)."""

import contextlib
import io
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_sum

SCHEMA = """
create table StringIds (id integer primary key, value text);
create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, shortName int, mangledName int, gridX int, gridY int, gridZ int);
create table CUPTI_ACTIVITY_KIND_MEMCPY (start int, end int);
create table CUPTI_ACTIVITY_KIND_MEMSET (start int, end int);
create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start int, end int, graphId int);
create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, nameId int);
"""
MS = 1_000_000


def _make_db(path, strings, kernels=(), memcpys=(), memsets=(), graphs=(), runtime=()):
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("insert into StringIds values (?, ?)", enumerate(strings))
    db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?, ?, ?, 1, 1)", kernels)
    db.executemany("insert into CUPTI_ACTIVITY_KIND_MEMCPY values (?, ?)", memcpys)
    db.executemany("insert into CUPTI_ACTIVITY_KIND_MEMSET values (?, ?)", memsets)
    db.executemany("insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values (?, ?, ?)", graphs)
    db.executemany("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, ?)", runtime)
    db.commit()
    db.close()


def main():
    with tempfile.TemporaryDirectory() as td:
        p_node = Path(td) / "node.sqlite"
        names = ["k_pre_a", "k_post", "k_adjoint", "nvjet_gemm", "loop_fusion", "cuMemcpyDtoHAsync"]
        k, cpy, mset = [], [], []
        # 3 backward groups (spaced 50 ms) => 2 complete updates with collector (4096) + window (1024) + fits
        k.append((0, 5 * MS, 2, 2, 1024))
        for u in range(2):
            b = (u + 1) * 50 * MS
            k += [
                (b - 44 * MS, b - 40 * MS, 3, 3, 64),    # fits matmul (4 ms)
                (b - 38 * MS, b - 36 * MS, 0, 0, 4096),  # collector pre
                (b - 36 * MS, b - 32 * MS, 1, 1, 4096),  # collector post (grid 4096)
                (b - 30 * MS, b - 29 * MS, 4, 4, 32),    # draw starts xla
                (b - 25 * MS, b - 22 * MS, 0, 0, 1024),  # window fwd pre (3 ms)
                (b - 22 * MS, b - 12 * MS, 1, 1, 1024),  # window fwd post (10 ms)
                (b - 10 * MS, b, 2, 2, 1024),            # window bwd adjoint (10 ms)
            ]
            # H2D/D2H copy: 2 ms overlapping k_post (hidden by engine) + 1 ms exposed after k_post
            cpy.append((b - 14 * MS, b - 11 * MS))
            mset.append((b - 11 * MS, b - 10 * MS))
        _make_db(p_node, names, kernels=k, memcpys=cpy, memsets=mset, runtime=[(0, 1 * MS, 5)])
        rows, _, nodes = trace_sum.load(p_node)
        assert nodes is True
        parts, n = trace_sum.stages(rows)
        assert n == 2, f"expected 2 updates, got {n}"
        assert [s for s, _, _ in parts[:5]] == ["fits", "collector", "draw starts", "window forward", "window backward"]
        wf = next((a, b) for s, a, b in parts if s == "window forward")
        kinds, _ = trace_sum.exposed(rows, *wf)
        assert abs(sum(kinds.values()) - (wf[1] - wf[0]) / MS) < 1e-6
        assert abs(kinds["engine"] - 13.0) < 1e-6 and abs(kinds["copy"]) < 1e-6
        wb = next((a, b) for s, a, b in parts if s == "window backward")  # (from the end of the last k_post)
        kinds, _ = trace_sum.exposed(rows, *wb)
        assert abs(kinds["engine"] - 10.0) < 1e-6 and abs(kinds["copy"] - 2.0) < 1e-6

        p_graph = Path(td) / "graph.sqlite"
        _make_db(p_graph, ["cuMemcpyDtoHAsync_v2"],
                 graphs=[(0, 10 * MS, 1), (12 * MS, 20 * MS, 2), (25 * MS, 30 * MS, 3)],
                 runtime=[(10 * MS, 12 * MS, 0), (20 * MS, 25 * MS, 0)])
        grows, ghost, gnodes = trace_sum.load(p_graph)
        assert gnodes is False and len(grows) == 3
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            trace_sum.gaps(grows, ghost, 5)
        assert "idle 7.00 of 30.0 ms, in 2 gaps" in buf.getvalue(), buf.getvalue()
    print("trace_sum ok (window split, 3 graphs, H2D/D2H overlap)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
