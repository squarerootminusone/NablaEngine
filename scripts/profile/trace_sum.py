"""Where the GPU time of a training update goes, from an Nsight Systems trace exported to sqlite (PERFORMANCE.md).

    python scripts/profile/trace_sum.py TRACE.sqlite [--top N] [--gaps N] [--split MS]

Every moment counts once: for an engine kernel (k_*) if one runs, else a matrix product, another XLA kernel, a copy, or
idle. A trace with --cuda-graph-trace=node gives this per stage of an update (the collector, the window's forward and
backward, the fits) and per kernel. The stages come from the order of the engine's kernels: the backward starts after the
window's last k_post (so it has the value of the last state too), the fits after its last k_adjoint (so they have the rest
of the first step's backward); a collector is told apart by its world count, else it counts as forward. A trace with
--cuda-graph-trace=graph has no kernels inside graphs: it gives the time per graph and the idle time, which the node trace
overstates. --gaps N lists the N longest idle moments and what the host did in them."""
import argparse
import bisect
import collections
import sqlite3
import sys

KINDS = ("engine", "matmul", "xla", "copy", "idle")


def load(path):
    """(intervals [start, end, name, kind, grid], host calls [start, end, name], has node-level kernels)"""
    db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    names = dict(db.execute("select id, value from StringIds"))
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    rows = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        for s, e, n, m, g in db.execute("select start, end, shortName, mangledName, gridX * gridY * gridZ "
                                        "from CUPTI_ACTIVITY_KIND_KERNEL"):
            n, m = names[n], names[m].lower()
            blas = any(q in m for q in ("gemm", "nvjet", "cutlass")) or n == "Kernel2"
            rows.append((s, e, n, "engine" if n.startswith("k_") else "matmul" if blas else "xla", g))
    for t in ("MEMCPY", "MEMSET"):
        if f"CUPTI_ACTIVITY_KIND_{t}" in tables:
            rows += [(s, e, t.lower(), "copy", 0) for s, e in
                     db.execute(f"select start, end from CUPTI_ACTIVITY_KIND_{t}")]
    nodes = any(r[3] == "engine" for r in rows)
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables:
        rows += [(s, e, f"graph {i}", "xla", 0) for s, e, i in
                 db.execute("select start, end, graphId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE")]
    host = []
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        host = [(s, e, names[n]) for s, e, n in db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")]
    return sorted(rows), sorted(host), nodes


def stages(rows, split=20.0):
    """[(stage, start, end)] and the number of updates: one update runs from the end of a backward to the next one's"""
    adj = [r for r in rows if r[2].startswith("k_adjoint")]
    groups = []
    for a in adj:  # adjoint calls more than `split` ms apart belong to different updates
        if groups and a[0] - groups[-1][-1][1] < split * 1e6:
            groups[-1].append(a)
        else:
            groups.append([a])
    post = [r for r in rows if r[2].startswith("k_post")]
    pre = [r for r in rows if r[2].startswith("k_pre_a")] or [r for r in rows if r[2].startswith("k_pre")]
    if len(groups) < 2:
        sys.exit("the trace needs at least two backward passes (two updates)")
    collector = max(p[4] for p in post)  # the collector runs more worlds than the window
    if collector == min(p[4] for p in post):
        collector = None
    out = []
    for g, h in zip(groups, groups[1:]):
        a, z = g[-1][1], h[-1][1]
        back = max(p[1] for p in post if p[1] <= h[0][0])
        col = [p for p in post if a < p[0] < z and p[4] == collector]
        starts = [r[0] for r in pre if a < r[0] < z]
        if col:
            c0 = min(starts)
            w0 = min(s for s in starts if s > col[-1][1])
            out += [("fits", a, c0), ("collector", c0, col[-1][1]), ("draw starts", col[-1][1], w0)]
        else:
            w0 = min(starts)
            out.append(("fits", a, w0))
        out += [("window forward", w0, back), ("window backward", back, z)]
    return out, len(groups) - 1


def exposed(rows, a, b):
    """ms per kind and [launches, run ns, exposed ns] per kernel between a and b"""
    kinds, kernels, events = collections.Counter(), collections.defaultdict(lambda: [0, 0.0, 0.0]), []
    first = bisect.bisect_left(rows, (a - 50_000_000,))
    for r in rows[first:bisect.bisect_right(rows, (b,))]:
        s, e = max(r[0], a), min(r[1], b)
        if e > s:
            events += [(s, 1, r), (e, 0, r)]
            q = kernels[r[3], r[2]]
            q[0] += 1
            q[1] += e - s
    on, t = {}, a
    for x, begin, r in sorted(events, key=lambda q: q[:2]) + [(b, 0, None)]:
        if x > t:
            running = {q[3] for q in on.values()}
            kind = next((k for k in KINDS if k in running), "idle")
            kinds[kind] += (x - t) / 1e6
            same = [q for q in on.values() if q[3] == kind]
            for q in same:
                kernels[kind, q[2]][2] += (x - t) / len(same)
            t = x
        if r is None:
            break
        if begin:
            on[id(r)] = r
        else:
            on.pop(id(r), None)
    return kinds, kernels


def report(rows, top, split):
    parts, n = stages(rows, split)
    wall = collections.Counter()
    kinds = collections.defaultdict(collections.Counter)
    kernels = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0, 0.0]))
    for name, a, b in parts:
        wall[name] += (b - a) / 1e6
        k, q = exposed(rows, a, b)
        kinds[name] += k
        for key, v in q.items():
            for i in range(3):
                kernels[name][key][i] += v[i]
    print(f"{n} updates of {sum(wall.values()) / n:.1f} ms")
    print(f"{'ms per update':18s}{'wall':>8s}" + "".join(f"{k:>9s}" for k in KINDS))
    order = [s for s in ("collector", "draw starts", "window forward", "window backward", "fits") if s in wall]
    for s in order:
        print(f"{s:18s}{wall[s] / n:8.2f}" + "".join(f"{kinds[s][k] / n:9.2f}" for k in KINDS))
    print(f"{'sum':18s}{sum(wall.values()) / n:8.2f}"
          + "".join(f"{sum(kinds[s][k] for s in order) / n:9.2f}" for k in KINDS))
    for s in order:
        print(f"\n{s}: launches, run time and exposed time (ms) per update")
        for (kind, name), (c, run, ex) in sorted(kernels[s].items(), key=lambda q: -q[1][2])[:top]:
            print(f"   {kind:7s}{name[:58]:58s}{c / n:8.1f} {run / n / 1e6:8.3f} {ex / n / 1e6:8.3f}")


def gaps(rows, host, top):
    if not rows:
        sys.exit("no GPU work in the trace")
    end, last, out = rows[0][1], rows[0][2], []
    for s, e, name, *_ in rows[1:]:
        if s > end:
            out.append((s - end, end, s, last, name))
        if e > end:
            end, last = e, name
    span = (end - rows[0][0]) / 1e6
    print(f"idle {sum(g[0] for g in out) / 1e6:.2f} of {span:.1f} ms, in {len(out)} gaps")
    for d, s, e, before, after in sorted(sorted(out, reverse=True)[:top], key=lambda g: g[1]):
        calls = collections.Counter()
        for x, y, name in host:
            if y > s and x < e:
                calls[name.split("_v")[0]] += min(y, e) - max(x, s)
        print(f"   at {(s - rows[0][0]) / 1e6:8.2f} ms {d / 1e3:7.0f} us  after {before[:32]:32s} before {after[:32]:32s} "
              + ", ".join(f"{k} {v / 1e3:.0f}" for k, v in calls.most_common(3)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace")
    p.add_argument("--top", type=int, default=12, help="kernels per stage")
    p.add_argument("--gaps", type=int, default=0, help="list the N longest idle moments")
    p.add_argument("--split", type=float, default=20.0, help="ms without k_adjoint that separate two updates")
    a = p.parse_args()
    rows, host, nodes = load(a.trace)
    if nodes:
        report(rows, a.top, a.split)
    else:
        busy = collections.Counter()
        for s, e, name, *_ in rows:
            busy[name] += (e - s) / 1e6
        print("ms in the whole trace:", ", ".join(f"{k} {v:.1f}" for k, v in busy.most_common(a.top)))
    if a.gaps or not nodes:
        gaps(rows, host, a.gaps or 10)


if __name__ == "__main__":
    main()
