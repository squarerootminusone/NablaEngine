"""Run the scenes of a parity chain job on one node: one queue over every step, longest scene first, JOBS scenes per
GPU, any free slot taking the next scene. (The older layout walked the steps one by one per GPU and waited for each
step's slowest scene, so most slots sat empty and the job ended on its longest scene started last.)

  python runall.py MODE --steps "1 2 3" --out OUT_DIR [--gpus 4] [--jobs 8] [--tlim SECONDS] [--worlds 16] -- FLAGS

MODE validate or gradcheck; FLAGS go to hoi.MODE. Each scene runs as `python -m hoi.MODE --scene NAME` in its own
process with CUDA_VISIBLE_DEVICES set, HOI_WORLDS=worlds from step 3 on, and claims OUT_DIR/stageS/NAME.lock as hoi's
stage loop does, so several jobs can share one run. Finished scenes are skipped. Step 8 (clutter2 pairs) takes a whole
GPU. Expected times come from times/<mode>.json under $PARITY_TIMES (default $P/times), which this updates; a scene
without a time counts by its validate json's seconds, else 300 s. A scene is not started with less than a minute left
and is stopped at the deadline. A scene that ends without a result (out of GPU memory next to others) runs once more,
alone on its GPU. A GPU starts at most one scene every --gap seconds ($PARITY_GAP, default 15): 32 scenes starting at
once ran out of GPU memory.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from subset import install

install()
from hoi import pool, scenes  # noqa: E402

P = os.environ.get("PARITY_TIMES") or ((os.environ.get("SCRATCH") or "/iopsstor/scratch/cscs/" + os.environ.get("USER", ""))
                                      + "/nablaengine-parity/times")


def main():
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("validate", "gradcheck"))
    ap.add_argument("--steps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tlim", type=float, default=1680)
    ap.add_argument("--worlds", default="16")
    ap.add_argument("--gap", type=float, default=float(os.environ.get("PARITY_GAP", 15)))   # s between starts on a GPU
    ap.add_argument("--match", default="")
    ap.add_argument("flags", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    ext = ".grad.json" if a.mode == "gradcheck" else ".json"
    tf = Path(P) / f"{a.mode}.json"
    try:
        times = json.loads(tf.read_text())
    except (OSError, ValueError):
        times = {}

    def expect(st, n):
        if n in times:
            return times[n]
        f = out.parent / "validate" / f"stage{st}" / f"{n}.json"
        try:
            s = json.loads(f.read_text()).get("seconds") or {}
            return sum(v for v in s.values() if isinstance(v, (int, float)))
        except (OSError, ValueError):
            return 300.0

    queue = []
    for st in (int(x) for x in a.steps.split()):
        (out / f"stage{st}").mkdir(parents=True, exist_ok=True)
        for n in scenes.names(st):
            if a.match in n and not (out / f"stage{st}" / f"{n}{ext}").exists():
                queue.append((expect(st, n), st, n, False))
    queue.sort(key=lambda x: -x[0])
    print(f"{len(queue)} scenes to run on {a.gpus} GPUs x {a.jobs}, {sum(q[0] for q in queue) / 3600:.1f} h expected",
          flush=True)

    running = {}   # Popen -> (gpu, step, name, start, lock, weight)
    load = [0] * a.gpus
    last = [0.0] * a.gpus   # when each GPU last started a scene: starting many at once ran GPUs out of memory
    done = failed = 0
    left = lambda: a.tlim - (time.time() - t_start)
    while queue or running:
        # start what fits: the longest waiting scene first; step 8 waits for an empty GPU
        i = 0
        while i < len(queue) and left() > 60:
            ex, st, n, retry = queue[i]
            w = a.jobs if st == 8 or retry else 1
            free = [k for k in range(a.gpus) if load[k] + w <= a.jobs]
            if not free:
                if w == 1:
                    break
                i += 1
                continue
            ready = [k for k in free if time.time() - last[k] >= a.gap]
            if not ready:
                break
            g = min(ready, key=lambda k: load[k])
            queue.pop(i)
            d = out / f"stage{st}"
            lock = d / f"{n}.lock"
            if (d / f"{n}{ext}").exists() or not pool.claim(lock):
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            if st >= 3:
                env["HOI_WORLDS"] = a.worlds
            log = open(d / f"{n}.log", "a" if retry else "w")   # (a retry keeps the first try's output)
            if retry:
                log.write("\n==== retry alone on GPU %d\n" % g)
                log.flush()
            pr = subprocess.Popen([sys.executable, "-m", f"hoi.{a.mode}", "--scene", n, "--out", str(d)] + a.flags,
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            running[pr] = (g, st, n, time.time(), lock, w, ex, retry)
            last[g] = time.time()
            load[g] += w
        if not queue and not running:
            break
        if left() <= 60 and not running:
            break
        time.sleep(2)
        for pr in list(running):
            g, st, n, t0, lock, w, ex, retry = running[pr]
            rc = pr.poll()
            if rc is None and left() > 0:
                continue
            if rc is None:
                pr.kill()
                pr.wait()
                rc = "deadline"
            running.pop(pr)
            load[g] -= w
            lock.unlink(missing_ok=True)
            dt = time.time() - t0
            ok = (out / f"stage{st}" / f"{n}{ext}").exists()
            if ok:
                times[n] = round(dt, 1)
                done += 1
            elif rc != "deadline" and not retry:   # (out of GPU memory next to others): once more, alone on a GPU
                queue.append((ex, st, n, True))
                queue.sort(key=lambda x: -x[0])
            else:
                failed += 1
            print(f"{time.strftime('%H:%M:%S')} gpu {g} s{st} {n:34s} {dt:6.0f} s {'ok' if ok else f'no result ({rc})'}",
                  flush=True)
        if not running and queue and left() <= 60:
            break
    print(f"done {done}, no result {failed}, not started {len(queue)}, {(time.time() - t_start) / 60:.1f} min", flush=True)
    try:
        tf.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(tf.read_text()) if tf.exists() else {}
        old.update(times)
        tmp = tf.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(old, indent=0, sort_keys=True))
        os.replace(tmp, tf)
    except OSError as e:
        print("times not saved:", e, flush=True)


if __name__ == "__main__":
    main()
