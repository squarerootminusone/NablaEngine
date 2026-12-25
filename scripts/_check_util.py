"""Shared CLI, error-statistics, and CUDA probe-kernel harness for NablaEngine check scripts."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def stats(x, *, p90=True, p99=True, empty=None, include_n=True):
    """Summary error statistics of a numeric array (None or `empty` when empty)."""
    a = np.asarray(x, np.float64).ravel()
    if a.size == 0:
        return dict(empty) if isinstance(empty, dict) else empty
    out = {}
    if include_n:
        out["n"] = int(a.size)
    out["median"] = float(np.median(a))
    if p90:
        out["p90"] = float(np.quantile(a, 0.9))
    if p99:
        out["p99"] = float(np.quantile(a, 0.99))
    out["max"] = float(a.max())
    return out


_CPP_MAIN = r"""
int main(int argc, char** argv) {
  const char* dir = argv[1];
  const int nw = atoi(argv[2]), nout = atoi(argv[3]), ncst = atoi(argv[4]);
  char path[1024];
  auto rd = [&](const char* nm, size_t n) {
    std::vector<float> v(n);
    snprintf(path, sizeof path, "%s/%s", dir, nm);
    FILE* f = fopen(path, "rb");
    if (!f || fread(v.data(), 4, n, f) != n) { printf("read %s\n", nm); exit(1); }
    fclose(f);
    return v;
  };
  std::vector<float> cf = rd("consts.bin", ncst);
  const float* p = cf.data();
LOAD_CONSTS
  std::vector<float> hq = rd("qpos.bin", (size_t)nw * NQ), hv = rd("qvel.bin", (size_t)nw * NV);
  float *dq, *dv, *dout;
  cudaMalloc(&dq, hq.size() * 4); cudaMalloc(&dv, hv.size() * 4); cudaMalloc(&dout, (size_t)nw * nout * 4);
  cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice);
  cudaFuncSetAttribute(KERNEL_NAME, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Sim));
  KERNEL_NAME<<<nw, 32, sizeof(Sim)>>>(KERNEL_ARGS);
  cudaError_t e = cudaDeviceSynchronize();
  std::vector<float> ho((size_t)nw * nout);
  cudaMemcpy(ho.data(), dout, ho.size() * 4, cudaMemcpyDeviceToHost);
  snprintf(path, sizeof path, "%s/out.bin", dir);
  FILE* f = fopen(path, "wb");
  fwrite(ho.data(), 4, ho.size(), f);
  fclose(f);
  printf("%s\n", cudaGetErrorString(e));
  return e == cudaSuccess ? 0 : 1;
}
"""


def run_sim_kernel(m, kernel_src, q, v, nout, work, *, kernel_name="k_rows", bin_name="rows", pass_nout=True):
    """Compile and run a standalone forest-engine CUDA probe kernel taking (nw, dq, dv, dout[, nout]) -> (len(q), nout)."""
    from nablaengine.codegen import cuda
    from nablaengine.engine.backward import adjoint
    from nablaengine.engine.forward import host

    consts, lays, sizes = adjoint.engine_constants(m, [])
    work = Path(work)
    kargs = "nw, dq, dv, dout, nout" if pass_nout else "nw, dq, dv, dout"
    main_src = (_CPP_MAIN.replace("LOAD_CONSTS", host.loader(lays, sizes))
                .replace("KERNEL_NAME", kernel_name).replace("KERNEL_ARGS", kargs))
    cu = work / f"{bin_name}.cu"
    exe = work / bin_name
    cu.write_text(adjoint.cuda_source(m) + kernel_src + main_src)
    consts.astype(np.float32).tofile(work / "consts.bin")
    cuda.compile_cuda(str(cu), str(exe), extra=["-w"])
    np.asarray(q, np.float32).tofile(work / "qpos.bin")
    np.asarray(v, np.float32).tofile(work / "qvel.bin")
    r = subprocess.run([str(exe), str(work), str(len(q)), str(nout), str(len(consts))], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    return np.fromfile(work / "out.bin", np.float32).reshape(len(q), nout)


def run_forest_cli(script_file, doc, scenes, default_scene, cmds, run_one, *,
                   xml_fn=None, extra_args=None, extra_argv=None, extra_rep=None,
                   states_default=64, states_help=None, states_resolve=None,
                   mjw_help="a Python with mujoco_warp (3.17) for the fwd reference",
                   scene_choices=None, preview_len=900):
    """Shared CLI driver for scripts/forest/*_check.py."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=cmds)
    ap.add_argument("--scene", default=default_scene, choices=scene_choices if scene_choices is not None else scenes)
    ap.add_argument("--all", action="store_true", help="every scene, one subprocess each")
    ap.add_argument("--states", type=int, default=states_default,
                    **({"help": states_help} if states_help else {}))
    ap.add_argument("--substeps", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--seed", type=int, default=0)
    if extra_args is not None:
        extra_args(ap)
    ap.add_argument("--mjw-python", default="", help=mjw_help)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if states_resolve is not None:
        a.states = states_resolve(a)
    if a.cmd == "xml" and xml_fn is not None:
        print(xml_fn(a.scene))
        return 0
    if a.all:
        res, ok = {}, True
        for sc in scenes:
            argv = [sys.executable, str(script_file), a.cmd, "--scene", sc, "--states", str(a.states),
                    "--seed", str(a.seed), "--substeps", *map(str, a.substeps)]
            if a.mjw_python:
                argv += ["--mjw-python", a.mjw_python]
            if extra_argv is not None:
                argv += extra_argv(a)
            r = subprocess.run(argv, capture_output=True, text=True)
            try:
                res[sc] = json.loads(r.stdout)
            except json.JSONDecodeError:
                res[sc] = dict(error=(r.stdout + r.stderr)[-3000:], **{"pass": False})
            ok &= bool(res[sc].get("pass"))
            print(sc, json.dumps(res[sc].get("result", res[sc]))[:preview_len], file=sys.stderr, flush=True)
        rep = dict(command=a.cmd, **(extra_rep(a) if extra_rep else {}), scenes=res)
    else:
        one = run_one(a)
        if one is None:
            return 0
        rep, ok = one
    from nablaengine.testing import provenance
    rep["provenance"] = provenance.provenance()
    rep["pass"] = bool(ok)
    txt = json.dumps(rep, indent=1, default=str)
    print(txt)
    if a.out:
        o = Path(a.out)
        if o.exists():
            sys.exit(f"{o} exists (not overwritten)")
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(txt)
    return 0 if ok else 1
