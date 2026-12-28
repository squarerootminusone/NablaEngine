"""flip_check.py run MATRIX_PY SRC OUT [KNOB=V ...] | compare A B: the phase-1 cases (model x option x target, no knob
sweep) of scripts/codegen/source_matrix.py on tree SRC with the given DK_* environment; compare: status, unit texts, library key
and plan per case, A against B. For a change of defaults: the old tree with the switches set must equal the new tree
with none (21 Dec 2026, P2P's switches: 8037 cases, 0 differing).

  python scripts/contact/gradients/flip_check.py run scripts/codegen/source_matrix.py <old>/src old.json DK_FFI_CMDBUF=1 DK_IW_HOIST=1 ...
  python scripts/contact/gradients/flip_check.py run scripts/codegen/source_matrix.py src new.json
  python scripts/contact/gradients/flip_check.py compare old.json new.json"""
import json, os, sys, importlib.util, time
from concurrent.futures import ProcessPoolExecutor


def one(args):
    matrix, src, env, name = args
    os.environ.update(env)
    os.environ.setdefault("DK_FP64", "0")
    sys.path.insert(0, src)
    spec = importlib.util.spec_from_file_location("sm", matrix)
    sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
    from pathlib import Path
    specs = dict(sm.model_specs(Path(src).parent, False))
    out = {}
    base_env = dict({"DK_FP64": "0"}, **env)
    for oname, ob in sm.option_cases(name):
        targets = sm.TARGETS_ALL if oname == "base" else ("lib",) if oname.startswith("lib_") else sm.TARGETS_CASE
        for t in targets:
            r = sm.run_case(specs[name], ob, base_env, t)
            out[f"{name}|{oname}|{t}"] = {k: r.get(k) for k in ("status", "error", "units", "lib", "plan")}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        matrix, src, outp = sys.argv[2:5]
        env = dict(x.split("=", 1) for x in sys.argv[5:])
        sys.path.insert(0, src)
        spec = importlib.util.spec_from_file_location("sm", matrix)
        sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
        from pathlib import Path
        names = [n for n, _ in sm.model_specs(Path(src).parent, False)]
        t0 = time.time(); res = {}
        with ProcessPoolExecutor(8) as ex:
            for r in ex.map(one, [(matrix, src, env, n) for n in names]):
                res.update(r)
        json.dump(res, open(outp, "w"))
        st = {}
        for r in res.values():
            st[r["status"]] = st.get(r["status"], 0) + 1
        print(len(res), "cases", st, f"{time.time() - t0:.0f} s")
    else:
        A, B = (json.load(open(f)) for f in sys.argv[2:4])
        bad = []
        for c in sorted(set(A) | set(B)):
            a, b = A.get(c), B.get(c)
            if a is None or b is None:
                bad.append((c, "only in " + ("B" if a is None else "A"))); continue
            why = [k for k in ("status", "units", "lib", "plan") if a.get(k) != b.get(k)]
            if a["status"] != "ok" and a["status"] == b["status"] and (a.get("error") or "")[:80] == (b.get("error") or "")[:80]:
                why = []
            if why:
                bad.append((c, ",".join(why) + f" ({a['status']} {(a.get('error') or '')[:60]} -> {b['status']} {(b.get('error') or '')[:100]})"))
        print(f"{len(A)} vs {len(B)} cases; differing {len(bad)}")
        for c, w in bad[:60]:
            print(" ", c, "::", w)
        sys.exit(1 if bad else 0)
