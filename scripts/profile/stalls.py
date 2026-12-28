"""Stall samples and executed instructions per source function and line, from an Nsight Compute report (PERFORMANCE.md).

    python scripts/profile/stalls.py REPORT.ncu-rep SOURCE_DIR [--lines N]

The report needs --set full and a build with DK_NVCC_EXTRA=-lineinfo; SOURCE_DIR holds that build's generated .cu units
(DK_KEEP_WORK=1 keeps them). Per launch: time, issue activity, warps per SM; then per function its share of the stall
samples and of the instructions, the lanes active per instruction, and the reasons its warps wait for."""
import argparse
import collections
import re
import shutil
import sys
from pathlib import Path

HEAD = ("gpu__time_duration.sum", "smsp__issue_active.avg.pct_of_peak_sustained_active",
        "sm__warps_active.avg.per_cycle_active", "smsp__thread_inst_executed_per_inst_executed.ratio",
        "launch__registers", "launch__sm_shared_mem_per_block")
STALL = re.compile(r"smsp__pcsamp_warps_issue_stalled_(?!.*not_issued)(\w+)$")
NOT_NAMES = {"__launch_bounds__", "__attribute__", "__declspec", "__align__", "alignas", "decltype", "asm", "sizeof"}
STARTS = re.compile(r"(template|__device__|__global__|__host__|static|inline|struct|namespace|typedef|extern)\b")


def ncu_report():
    exe = shutil.which("ncu")
    if exe is None:
        sys.exit("ncu is not on the PATH")
    root = Path(exe).resolve().parent
    for d in (root, root.parent, *root.parent.glob("nsight-compute*"), *root.parents[1].glob("nsight-compute*")):
        if (d / "extras/python").is_dir():
            sys.path.insert(0, str(d / "extras/python"))
            break
    import ncu_report as module
    return module


def functions(text):
    """the function each line belongs to. Generated units start every function at column 0, so a new start resets the
    brace count: #if / #else branches may open more braces than they close."""
    out, name, depth, head = [], "(top)", 0, ""
    for line in text.splitlines():
        code = re.sub(r"/\*.*?\*/|//.*$|\"(\\.|[^\"\\])*\"", " ", line)
        if code.lstrip().startswith("#"):
            out.append(name)
            continue
        if STARTS.match(line):
            name, depth, head = "(top)", 0, ""
        if depth == 0:
            head += " " + code.split("{")[0]
            if "{" in code:
                ids = [i for i in re.findall(r"([A-Za-z_]\w*)\s*\(", head) if i not in NOT_NAMES]
                name = ids[0] if ids and not re.search(r"\b(struct|union|enum)\b[^()]*$", head) else "(data)"
            elif ";" in code:
                head = ""
        out.append(name)
        depth += code.count("{") - code.count("}")
        if depth <= 0 and "}" in code:
            name, depth, head = "(top)", 0, ""
    return out


def per_line(action, metric, where):
    """{(file, line): count} of an instruction-level metric"""
    out = collections.Counter()
    m = action.metric_by_name(metric)
    if m.has_correlation_ids() and m.num_instances() > 1:
        pcs = m.correlation_ids()
        for i in range(m.num_instances()):
            v = m.as_uint64(i)
            if v:
                out[where(pcs.as_uint64(i))] += v
    return out


def show(action, text, owner, lines):
    names, cache = set(action.metric_names()), {}

    def where(pc):
        if pc not in cache:
            s = action.source_info(pc)
            cache[pc] = (Path(s.file_name()).name, s.line()) if s else ("", 0)
        return cache[pc]

    def function(w):
        f = owner.get(w[0], ())
        return f[w[1] - 1] if 0 < w[1] <= len(f) else w[0] or "(none)"

    print(f"=== {action.name()}")
    for n in HEAD:
        if n in names:
            print(f"   {n:60s} {action.metric_by_name(n).as_double():.4g}")
    reasons, by_f, by_l = collections.Counter(), {}, {}
    for n in names:
        hit = STALL.match(n)
        for w, v in per_line(action, n, where).items() if hit else ():
            reasons[hit.group(1)] += v
            by_f.setdefault(function(w), collections.Counter())[hit.group(1)] += v
            by_l.setdefault(w, collections.Counter())[hit.group(1)] += v
    total = sum(reasons.values())
    if not total:
        print("   no stall samples: was the report taken with --set full?")
        return
    inst, lanes = collections.Counter(), collections.Counter()
    for n, c in (("inst_executed", inst), ("thread_inst_executed", lanes)):
        for w, v in per_line(action, n, where).items() if n in names else ():
            c[function(w)] += v
    all_inst = sum(inst.values()) or 1
    print("   waiting for: " + ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in reasons.most_common(8)))
    for f, c in sorted(by_f.items(), key=lambda q: -sum(q[1].values()))[:lines]:
        s = sum(c.values())
        print(f"   {f:30s} {100 * s / total:5.1f}% of samples {100 * inst[f] / all_inst:5.1f}% of instructions "
              f"{lanes[f] / max(1, inst[f]):4.1f} lanes  "
              + ", ".join(f"{k} {100 * v / s:.0f}%" for k, v in c.most_common(4)))
    for w, c in sorted(by_l.items(), key=lambda q: -sum(q[1].values()))[:lines]:
        t = text.get(w[0], ())
        print(f"      line {w[1]:6d} {100 * sum(c.values()) / total:4.1f}% {c.most_common(1)[0][0]:18s} [{function(w)}] "
              + (t[w[1] - 1].strip()[:110] if 0 < w[1] <= len(t) else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report")
    p.add_argument("sources")
    p.add_argument("--lines", type=int, default=20, help="functions and lines to list per launch")
    a = p.parse_args()
    text = {f.name: f.read_text().splitlines() for f in Path(a.sources).glob("*.cu")}
    owner = {k: functions("\n".join(v)) for k, v in text.items()}
    ctx = ncu_report().load_report(a.report)
    for i in range(ctx.num_ranges()):
        rng = ctx.range_by_idx(i)
        for k in range(rng.num_actions()):
            show(rng.action_by_idx(k), text, owner, a.lines)


if __name__ == "__main__":
    main()
