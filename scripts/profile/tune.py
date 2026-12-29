"""Which settings make a scene fast (docs/speed.md): tries each speed setting on it and prints the ones to keep.

  python scripts/profile/tune.py scene.xml --substeps 4                 # the engine alone, on an MJCF scene
  python scripts/profile/tune.py -- -m nablapo.cli.train CONFIG --out {out} --set run.updates=400 run.hours=10   # training

1. keys   the engine's code is generated for every setting; settings that leave it unchanged are dropped (CPU, seconds)
2. build  the libraries that are left are compiled side by side (CPU, one to three minutes; kept in --work)
3. time   one setting per GPU, all else at the defaults; then those that helped, together, beside the defaults once more:
          a gain smaller than the difference between the two runs of the defaults doesn't count

With --build, without a GPU and on the login node of a Slurm cluster it stops after step 2; the same command in a job on
the GPU then goes on with step 3 at once (build for its type: DK_ARCH). The settings are those of
nablaengine.config.SPEED, or --try NAME=VALUE ...; a name without DK_ is one of the command (--try
learner.window.remat=false) and is put behind it, so end the command with its --set.

A training command is any Python program that writes DIR/log.jsonl with "update" and "wall_s" for its {out} = DIR; the time
is taken over the last 60% of the updates. Two runs with the same logged values are compared to 1%. XLA picks its matrix
kernels by timing them, so a run can also go another way and meet other contacts: then a gain below 4% doesn't count
(repeat it, or compare the kernel times of a trace).

A scene alone is timed on states of MuJoCo C rollouts under random controls, or on --states FILE.npz (qpos, qvel, ctrl
and warm, one row per world): use your task's own states if you have them, the contacts decide what helps."""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import queue
import re
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
NOISE = 0.01   # a smaller gain doesn't count
DRIFT = 0.04   # nor this one of a training that went another way: XLA chose other kernels, say, and it met other contacts
GEOMS = ("plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh")


# ---- inside the measured program
class _Key(Exception):
    pass


def hooked(mode, argv):
    """Runs the program argv with jax_ffi.init replaced: "keys" writes the key of the library of every setting, "build"
    compiles this process's; both end the program there."""
    from nablaengine import config, jax_ffi
    from nablaengine.codegen.compiler import library_key
    from nablaengine.contact.shapes.surface import surfaces
    from nablaengine.jax_ffi import library
    real = jax_ffi.init

    def keys(*a, **k):
        def key(*x):
            raise _Key(library_key(*x)[3])
        m, base, out = k.get("model"), config.snapshot(), {}
        build, library._build = library._build, key
        for name, env in json.loads(os.environ["TUNE_SETTINGS"]).items():
            try:
                with config.frozen({**base, **env}):
                    library._init(*a, **k)
            except _Key as e:
                out[name] = str(e)
            except (ValueError, RuntimeError, AssertionError) as e:
                out[name] = f"not possible here: {str(e)[:90]}"
        library._build = build
        facts = {}
        if m is not None:
            exact = set(surfaces(m) or ())
            shape = lambda g: "exact" if int(g) in exact else GEOMS[int(m.geom_type[g])]
            pairs = collections.Counter("-".join(sorted((shape(x), shape(y)))) for x, y in zip(m.pair_geom1, m.pair_geom2))
            facts = dict(dofs=int(m.nv), bodies=int(m.nbody), pairs=pairs)
        Path(os.environ["TUNE_OUT"]).write_text(json.dumps(dict(keys=out, facts=facts, task={
            k: v for k, v in base.items() if k in config.SPEED and k not in os.environ})))
        os._exit(0)

    def build(*a, **k):
        print("built", real(*a, **k)["key"], flush=True)
        os._exit(0)

    jax_ffi.init = keys if mode == "keys" else build
    program(argv)


def program(argv):
    """python argv, in this process."""
    if argv[0] == "-m":
        sys.argv = argv[1:]
        sys.path.insert(0, os.getcwd())
        runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = argv
        sys.path.insert(0, str(Path(argv[0]).resolve().parent))
        runpy.run_path(argv[0], run_name="__main__")


def load(path):
    """The engine's model of an MJCF file, or of a saved .mjb."""
    import mujoco
    p = Path(path)
    if p.suffix == ".mjb":
        return mujoco.MjModel.from_binary_path(str(p))
    from nablaengine.envs.convert import to_engine
    files = {str(f.relative_to(p.parent)): f.read_bytes() for f in p.parent.rglob("*")
             if f.suffix.lower() in (".xml", ".obj", ".stl", ".msh", ".png", ".skn") and f != p}
    return to_engine(p.read_text(), files).model


def rollouts(m, n, substeps, worlds=128, steps=60):
    """n states of MuJoCo C: rollouts from the first keyframe (or qpos0), new random controls every 10 control steps."""
    import mujoco
    lim = m.actuator_ctrllimited.astype(bool)
    lo, hi = np.where(lim, m.actuator_ctrlrange[:, 0], 0.0), np.where(lim, m.actuator_ctrlrange[:, 1], 0.0)
    at = np.linspace(steps // 3, steps - 1, max(1, -(-n // worlds))).astype(int)

    def one(w):
        rng, d, out = np.random.default_rng(w), mujoco.MjData(m), []
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        for t in range(steps):
            if t % 10 == 0:
                d.ctrl[:] = rng.uniform(lo, hi)
            if t in at:
                out.append([d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy()])
            mujoco.mj_step(m, d, substeps)
        return out
    with cf.ThreadPoolExecutor(os.cpu_count()) as ex:
        rows = [r for rs in ex.map(one, range(worlds)) for r in rs]
    rows = [r for r in rows if all(np.isfinite(x).all() for x in r)][:n]
    return {k: np.stack([r[i] for r in rows]) for i, k in enumerate(("qpos", "qvel", "ctrl", "warm"))}


def scene(argv):
    """The measured program of an MJCF scene: SCENE STATES OUT WORLDS SUBSTEPS."""
    path, states, out, B, S = argv[0], argv[1], Path(argv[2]), int(argv[3]), int(argv[4])
    m = load(path)
    from nablaengine import jax_ffi
    info = jax_ffi.init(model=m, foot_pairs=[])
    import jax
    import jax.numpy as jnp
    z, rd = np.load(states), jax_ffi.real_dtype()
    i = np.arange(B) % len(z["qpos"])
    q, v, u = (jnp.asarray(z[k][i], rd) for k in ("qpos", "qvel", "ctrl"))
    w = np.zeros((B, jax_ffi.warm_words()), rd)
    if "warm" in z:
        w[:, :m.nv] = z["warm"][i][:, :m.nv]
    w, fr, com = jnp.asarray(w), jnp.ones((B,), rd), jnp.zeros((B, int(info.get("com_words", 3))), rd)

    def step(q, v, u):
        return jax_ffi.step(q, v, w, u, fr, com, substeps=S, iterations=max(int(m.opt.iterations), 1))[:2]
    c = tuple(jnp.asarray(np.random.default_rng(1).normal(size=x.shape), rd) for x in jax.eval_shape(step, q, v, u))
    res, vals = {}, []
    for name, f in (("forward", jax.jit(step)), ("with gradient", jax.jit(lambda q, v, u: jax.vjp(step, q, v, u)[1](c)))):
        r, ts = jax.block_until_ready(f(q, v, u)), []
        while len(ts) < 30 or (sum(ts) < 2 and len(ts) < 1000):
            t = time.perf_counter()
            jax.block_until_ready(f(q, v, u))
            ts.append(time.perf_counter() - t)
        res[name] = float(np.median(ts)) * 1e3
        vals += [np.asarray(x) for x in jax.tree_util.tree_leaves(r)]
    np.savez(out / "values.npz", *vals)
    (out / "time.json").write_text(json.dumps(res))


# ---- the search
def code():
    """A hash of the engine's files and this process's DK_* variables: the same code gives the same keys."""
    env = {k: v for k, v in os.environ.items() if k.startswith("DK_") and k not in ("DK_BUILD_JOBS", "DK_CACHE_DIR")}
    h = hashlib.sha256(json.dumps(sorted(env.items())).encode())
    for f in sorted((HERE.parents[2] / "src").rglob("*")):
        if f.suffix in (".py", ".cuh", ".cu", ".h"):
            h.update(str(f).encode() + f.read_bytes())
    return h.hexdigest()


def gpus():
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return [x for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x.strip()]
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    except OSError:
        return []
    return [str(i) for i, x in enumerate(x for x in r.stdout.splitlines() if x.startswith("GPU "))]


def bind(g):
    """On a node with a CPU per GPU (GH200): run next to the GPU's own memory."""
    node = Path(f"/sys/devices/system/node/node{g}/cpulist")
    here = os.uname().machine == "aarch64" and node.exists() and node.read_text().strip()
    return ["numactl", f"--cpunodebind={g}", f"--membind={g}"] if here and len(gpus()) > 1 else []


def log(d):
    rows = [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines() if x.startswith("{")]
    return [r for r in rows if "wall_s" in r and "update" in r]


def alike(kind, d, d0):
    """(whether the run d computed the same as the run of the defaults d0, in words)"""
    if kind == "train":
        a, b = ({r["update"]: {k: v for k, v in r.items() if not (k.endswith("_s") or "per_s" in k)} for r in log(x)}
                for x in (d, d0))
        other = [u for u in sorted(set(a) & set(b)) if a[u] != b[u]]
        return (False, f"another training from update {other[0]} on") if other else (True, "same training")
    p, q = np.load(d0 / "values.npz"), np.load(d / "values.npz")
    if all(p[k].tobytes() == q[k].tobytes() for k in p.files):
        return True, "same bits"
    far = [np.nanmax(np.abs(p[k] - q[k])) / max(np.nanmax(np.abs(p[k])), 1e-30) for k in p.files]
    return True, f"largest difference {max(far[:2]):.0e} (states), {max(far[2:]):.0e} (gradients) of the largest value"


def choose(ms, same, sets, again=None):
    """({setting: gain over the defaults}, {knob: best setting that counts}, the gain that counts): ms {setting: ms or None},
    same {setting: whether it computed what the defaults did}, again: ms of the defaults' second run."""
    base, noise = ms["defaults"], NOISE
    if again:
        noise = max(noise, abs(base - again) / min(base, again))
        base = (base + again) / 2
    gain, best = {x: 1 - v / base if v else -1.0 for x, v in ms.items()}, {}
    for x in ms:
        k = " ".join(sets[x])
        if x != "defaults" and gain[x] > max(noise, 0 if same[x] else DRIFT, gain[best[k]] if k in best else 0):
            best[k] = x
    return gain, best, noise


def read(kind, d):
    """{what: ms} of a finished run."""
    if kind == "scene":
        return json.loads((d / "time.json").read_text())
    rows = [(r["update"], r["wall_s"]) for r in log(d)]
    a = next(r for r in rows if r[0] >= 0.4 * rows[-1][0])
    if rows[-1][0] == a[0]:
        raise ValueError(f"too few updates in {d}/log.jsonl")
    return {"update": (rows[-1][1] - a[1]) / (rows[-1][0] - a[0]) * 1e3}


def main():
    argv, cmd = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?", help="MJCF file (or .mjb); or a training command after --")
    ap.add_argument("--try", dest="tries", nargs="+", default=None, metavar="NAME=VALUE", help="only these settings")
    ap.add_argument("--build", action="store_true", help="stop after step 2")
    ap.add_argument("--work", default=None, help="folder of libraries, runs and results (default ./tune-NAME)")
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--substeps", type=int, default=4, help="of one call, as your control step has")
    ap.add_argument("--states", default=None, help="npz with qpos, qvel, ctrl (and warm)")
    a = ap.parse_args(argv)
    if bool(a.scene) == bool(cmd):
        ap.error("give a scene, or a training command after --")
    from nablaengine import config
    kind = "scene" if a.scene else "train"
    name = Path(a.scene or next((x for x in cmd if x.endswith((".yaml", ".toml", ".xml"))), cmd[-1])).stem
    work = Path(a.work or f"tune-{name}").resolve()
    work.mkdir(parents=True, exist_ok=True)
    states = Path(a.states).resolve() if a.states else work / "states.npz"
    tries = [t.split("=", 1) for t in a.tries] if a.tries else [(k, v) for k, vs in config.SPEED.items() for v in vs]
    sets = {"defaults": {}, **{f"{k}={v}": {k: v} for k, v in tries}}

    def command(label, folder):
        d = work / folder / re.sub(r"[^\w.=+-]", "_", label)
        if kind == "scene":
            c = [str(HERE), "--scene", str(Path(a.scene).resolve()), str(states), str(d), str(a.worlds), str(a.substeps)]
        else:
            c = [x.replace("{out}", str(d)) for x in cmd]
        return d, c + [f"{k}={v}" for k, v in sets[label].items() if not k.startswith("DK_")]

    def run(label, folder, mode=None, gpu=None, **env):
        """The program under the setting label; its folder, and its last lines if it failed."""
        d, c = command(label, folder)
        stamp = hashlib.sha256(json.dumps([c, key.get(label), os.environ.get("XLA_FLAGS")]).encode()).hexdigest()
        if (d / "done").exists() and (d / "done").read_text() == stamp and mode != "keys":
            return d, None                                 # finished before, with the same library and command
        if d.exists() and mode:                            # (nothing in it but what the program wrote before the engine)
            shutil.rmtree(d)
        elif d.exists():
            d.rename(d.with_name(f"{d.name}.old{int(time.time())}"))
        e = dict(os.environ, DK_CACHE_DIR=str(work / "cache"), **env)
        e["PYTHONPATH"] = os.pathsep.join(filter(None, (str(HERE.parents[2] / "src"), e.get("PYTHONPATH"))))  # this engine
        e.update({k: v for k, v in sets[label].items() if k.startswith("DK_")} if mode != "keys" else {})
        if mode:
            e["JAX_PLATFORMS"] = "cpu"
            c = [str(HERE), "--hooked", mode] + c
        else:
            e["CUDA_VISIBLE_DEVICES"] = gpu
        if kind == "scene":
            d.mkdir(parents=True, exist_ok=True)
        else:
            d.parent.mkdir(parents=True, exist_ok=True)
        log = d.with_name(d.name + ".log")
        with open(log, "w") as f:
            rc = subprocess.run((bind(gpu) if gpu else []) + [sys.executable] + c, env=e, stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL).returncode
        if rc:
            tail = [x for x in log.read_text(errors="replace").splitlines() if x.strip()][-3:]
            return d, f"failed ({log}): " + " | ".join(tail)[-300:]
        d.mkdir(parents=True, exist_ok=True)
        (d / "done").write_text(stamp)
        return d, None

    # 1. keys
    key = {}

    def keys(labels):
        env = {x: {k: v for k, v in sets[x].items() if k.startswith("DK_")} for x in labels}
        stamp = hashlib.sha256(json.dumps([code(), env, command(labels[0], "keys")[1]]).encode()).hexdigest()
        out = work / f"keys-{stamp[:12]}.json"
        if out.exists():                                   # (found before, on the machine that compiled)
            return json.loads(out.read_text())
        err = run(labels[0], "keys", "keys", TUNE_SETTINGS=json.dumps(env), TUNE_OUT=str(out))[1]
        if err:
            raise SystemExit(err)
        if not out.exists():
            raise SystemExit("the program ended without starting the engine (nablaengine.jax_ffi.init)")
        return json.loads(out.read_text())

    if kind == "scene" and not states.exists():
        np.savez(states, **rollouts(load(a.scene), a.worlds, a.substeps))
    r = keys(list(sets))
    f = r["facts"]
    key.update(r["keys"])
    print(f"{name}: {f.get('dofs')} dofs, {f.get('bodies')} bodies, {sum(f.get('pairs', {}).values())} pairs ("
          + ", ".join(f"{n} {t}" for t, n in sorted(f.get("pairs", {}).items(), key=lambda x: -x[1])) + ")")
    if r["task"]:
        print("set by the task itself:", " ".join(f"{k}={v}" for k, v in r["task"].items()))
    shell = {k: v for k, v in os.environ.items() if k in config.SPEED}
    if shell:
        print("set in this shell, so part of the defaults here:", " ".join(f"{k}={v}" for k, v in shell.items()))
    if key["defaults"].startswith("not possible"):
        raise SystemExit(f"defaults: {key['defaults']}")
    seen, live = {}, []
    for x in sets:
        own = [k for k in sets[x] if not k.startswith("DK_")]
        if key[x].startswith("not possible"):
            print(f"  {x:28s} {key[x]}")
        elif key[x] in seen and not own:
            print(f"  {x:28s} the same library as {seen[key[x]]}")
        else:
            seen.setdefault(key[x], x)
            live.append(x)

    # 2. build
    def build(labels):
        first = {key[x]: x for x in reversed(labels)}
        jobs = str(max(1, len(os.sched_getaffinity(0)) // max(1, len(first)))) if hasattr(os, "sched_getaffinity") else "4"
        with cf.ThreadPoolExecutor(len(first)) as ex:
            for x, (d, err) in zip(first.values(), ex.map(lambda x: run(x, "build", "build", **{
                    "DK_BUILD_JOBS": os.environ.get("DK_BUILD_JOBS", jobs)}), first.values())):
                if err:
                    raise SystemExit(f"{x}: {err}")
    t0 = time.time()
    build(live)
    print(f"to time: {', '.join(live)} (libraries ready after {time.time() - t0:.0f} s)", flush=True)
    dev = gpus()
    login = shutil.which("sbatch") and "SLURM_JOB_ID" not in os.environ  # (its GPUs, if it has any, are everybody's)
    if a.build or login or not dev:
        print("compiled; " + ("on a Slurm cluster this script times only inside a job" if login else "nothing timed")
              + f": run the same command on a GPU, without --build (--work {work})")
        return

    # 3. time
    def measure(labels):
        free, res = queue.Queue(), {}
        for g in dev:
            free.put(g)

        def one(x):
            g = free.get()
            try:
                d, err = run(x, "time", gpu=g)
                return x, err or read(kind, d)
            except (OSError, ValueError, StopIteration, LookupError) as e:
                return x, f"failed: {e}"
            finally:
                free.put(g)
        with cf.ThreadPoolExecutor(len(dev)) as ex:
            res.update(ex.map(one, labels))
        return res
    res = measure(live)
    if isinstance(res["defaults"], str):
        raise SystemExit(f"defaults: {res['defaults']}")
    col, again, d0 = list(res["defaults"]), None, command("defaults", "time")[0]

    def judge():
        ok = {x: v for x, v in res.items() if x != "defaults, again"}
        same.update({x: alike(kind, command(x, "time")[0], d0) for x, v in res.items() if isinstance(v, dict)})
        return choose({x: v[col[-1]] if isinstance(v, dict) else None for x, v in ok.items()},
                      {x: same.get(x, (False, ""))[0] for x in ok}, sets, again)
    same = {}
    gain, best, noise = judge()
    if best:
        more = ["defaults, again"]
        sets[more[0]], key[more[0]] = {}, key["defaults"]
        if len(best) > 1:
            more.append(" ".join(best.values()))
            sets[more[1]] = {k: v for x in best.values() for k, v in sets[x].items()}
            key.update(keys(more[1:])["keys"])
            build(more[1:])
        res.update(measure(more))
        if isinstance(res[more[0]], dict):
            again = res[more[0]][col[-1]]
        gain, best, noise = judge()
    print(f"\n{'setting':44s}" + "".join(f"{c + ', ms':>20s}" for c in col) + f"{'gain':>8s}")
    for x, v in res.items():
        g = f"{gain[x] * 100:7.1f}%" if x in gain and x != "defaults" else " " * 8
        ms = "".join(f"{v[c]:20.2f}" for c in col) + g if isinstance(v, dict) else f" {v}"
        print(f"{x:44s}{ms}  {same[x][1] if x in same and x != 'defaults' else ''}")
    if noise > 3 * NOISE:
        print(f"\nthe two runs of the defaults differ by {noise * 100:.0f}%: does something else use this machine?")
    if any(not a for a, _ in same.values()):
        print("\nanother training: XLA chose other kernels, or the setting changes digits, and the states differ; such a gain "
              f"counts from {DRIFT * 100:.0f}%")
    top = max(best.values(), key=gain.get, default="defaults")
    print("\n" + ("keep the defaults" if top == "defaults" else f"use: {top}   ({gain[top] * 100:.1f}% less time)"))
    (work / "result.json").write_text(json.dumps(dict(scene=name, facts=f, keys=key, ms=res, use=sets[top]), indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--hooked"]:
        hooked(sys.argv[2], sys.argv[3:])
    elif sys.argv[1:2] == ["--scene"]:
        scene(sys.argv[2:])
    else:
        main()
