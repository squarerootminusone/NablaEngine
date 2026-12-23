"""Compiling the step library: nvcc commands, parallel unit builds and the on-disk cache keyed by the final source
(_build). Used by the JAX and PyTorch interfaces; jax_ffi re-exports every name here."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from nablaengine import cuda
from nablaengine import config

__all__ = ("STATS", "common_flags", "unit_command", "BUILD_JOB_GB", "_host_mem_available_gb", "build_jobs",
           "cache_dir", "real_dtype", "_build")  # (re-exported by jax_ffi)

STATS = dict(builds=0, build_seconds=0.0, loads=0)


def common_flags(arch):
    """The nvcc flags of every library unit that has no architecture flags of its own (build_plan's unit_arch)."""
    return ["-O3", f"-arch={arch}", "-std=c++17", "-Xcompiler", "-fPIC", *config.env.get("DK_NVCC_EXTRA", "").split()]


def unit_command(name, arch, defines, unit_arch=None, include=None):
    """nvcc's arguments (after the nvcc path, before "-c -o <object> <source>") for the library's translation unit
    name: common_flags(arch), or -O3 with the unit's own architecture flags (unit_arch) and the rest of them, then its
    -D options (defines[name]), and for the FFI unit dk_ffi.cu -I<include> (XLA's FFI headers)."""
    common = common_flags(arch)
    unit_arch = unit_arch or {}
    flags = ["-O3", *unit_arch[name], *common[2:]] if name in unit_arch else common
    inc = [f"-I{include}"] if name == "dk_ffi.cu" else []
    return [*flags, *defines[name], *inc]


BUILD_JOB_GB = 3.0


def _host_mem_available_gb():
    avail = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 2**20
                break
    except OSError:
        pass
    for lim, use in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                     ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            cap = (int(open(lim).read().strip()) - int(open(use).read().strip())) / 2**30
        except (OSError, ValueError):
            continue
        if 0 < cap < 2**20:
            avail = cap if avail is None else min(avail, cap)
        break
    return avail


def build_jobs():
    env = config.env.get("DK_BUILD_JOBS")
    if env:
        return max(1, int(env))
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    mem = _host_mem_available_gb()
    return max(1, cpus if mem is None else min(cpus, int(mem // BUILD_JOB_GB)))


def cache_dir():
    d = Path(config.env.get("DK_CACHE_DIR") or Path(config.env.get("XDG_CACHE_HOME") or Path.home() / ".cache")
             / "nablaengine")
    d.mkdir(parents=True, exist_ok=True)
    return d


def real_dtype():
    """The engine's floating type: float32, or float64 in a DK_FP64=1 process (forest_engine.fp64; the JAX side then
    needs jax_enable_x64)."""
    from nablaengine.forest_engine import fp64 as _fp64
    return np.float64 if _fp64.enabled() else np.float32


def _build(units, defines, arch, include, consts, unit_arch=None, prefix="libdk_g1"):
    from nablaengine.forest_engine import fp64 as _fp64
    if _fp64.enabled():
        units = {n: _fp64.transform(t, n) for n, t in units.items()}
        prefix += "_fp64"
    else:  # DK_FP32_DEFINES="A=1 B": #defines ahead of every float32 unit. Default CV_EPA_C=1 (MuJoCo C's GJK end and
        # EPA, as the double build); DK_FP32_DEFINES=" " gives MuJoCo Warp's version as before
        ex = "".join(f"#define {d.partition('=')[0]} {d.partition('=')[2]}\n"
                     for d in config.env.get("DK_FP32_DEFINES", "CV_EPA_C=1").split())
        if ex:
            units = {n: ex + t for n, t in units.items()}
    roll = (config.env.get("DK_CONTACT_ROLL") or "0").strip()  # the contact routines' loops rolled, the box clip out
    # of line (boxbox.ROLL_DEVICE): 1 the adjoint's D1 copies only, 3 D1 and the forward's RF (both round explicitly:
    # bitwise), 2 every scalar type; less machine code (k_adjoint's and k_pre's instruction cache)
    if roll not in ("0", "1", "2", "3"):
        raise ValueError(f"$DK_CONTACT_ROLL={roll!r}: must be 0, 1, 2 or 3")
    if roll != "0":
        units = {n: f"#define DK_CONTACT_ROLL {roll}\n" + t for n, t in units.items()}
    rfdiv = (config.env.get("DK_RF_DIV_OOL") or "0").strip()  # RF's division out of line (dual.RF_DEVICE): bitwise
    if rfdiv not in ("0", "1"):
        raise ValueError(f"$DK_RF_DIV_OOL={rfdiv!r}: must be 0 or 1")
    if rfdiv == "1":
        units = {n: "#define DK_RF_DIV_OOL 1\n" + t for n, t in units.items()}
    if config.env.get("DK_FOOT_MODEL_MU") == "1":  # init's foot_pairs keep their own friction: the friction input is
        # unused, so foot_solref / foot_solimp can apply to pairs of different friction
        old = (("PFOOT(pair) ? s.fric : PMU(pair)", "PMU(pair)"), ("PFOOT(pair) ? fric[w] : PMU(pair)", "PMU(pair)"))
        hits = sum(t.count(a) for t in units.values() for a, _ in old)
        for a, b in old:
            units = {n: t.replace(a, b) for n, t in units.items()}
        if hits < 2 or any("s.fric : PMU" in t or "fric[w] : PMU" in t for t in units.values()):
            raise RuntimeError(f"DK_FOOT_MODEL_MU: foot friction reads replaced {hits} (expected 2 or more, none left)")
        prefix += "_fmu"
    if config.env.get("DK_HSCALE") == "1":  # per-world step length (forest_engine.hscale): fric[w] scales the step
        from nablaengine.forest_engine import hscale as _hscale
        units = _hscale.apply(units)
        prefix += "_hs"
    from nablaengine.forest_engine import anchor as _anchor
    if _anchor.enabled():  # friction anchors (forest_engine.anchor, DK_ANCHOR=k): a position term on friction rows
        if _fp64.enabled():
            raise RuntimeError("nablaengine.jax_ffi: DK_ANCHOR needs the float32 build (DK_FP64=0)")
        units = _anchor.apply(units)
        prefix += "_anc"
    nvcc = cuda.nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout
    if include is None:
        assert "dk_ffi.cu" not in units, "the FFI unit dk_ffi.cu needs XLA's FFI headers (include)"
        hdr = None
    else:
        hdr = hashlib.sha256(b"".join((Path(include) / "xla" / "ffi" / "api" / f).read_bytes()
                                      for f in ("api.h", "ffi.h", "c_api.h"))).hexdigest()
    common = common_flags(arch)
    unit_arch = dict(unit_arch or {})
    kd = dict(units=units, defines=defines, common=common, nvcc=ver, ffi_headers=hdr,
              consts=hashlib.sha256(consts.tobytes()).hexdigest())
    if unit_arch:
        kd["unit_arch"] = unit_arch
    if arch == "sm_120":
        kd["sm120_frontend"] = cuda.frontend()
    elif arch in cuda.N7_VIRTUAL:
        kd[f"{arch}_frontend"] = cuda.frontend_of(arch)
    if arch in cuda.REG_CAPS:
        kd["reg_caps"] = cuda.reg_caps(arch)
    if arch in cuda.FOREST_ADJ_CAPS and config.env.get(cuda.FOREST_ADJ_VAR):
        kd["forest_adj_cap"] = cuda.forest_adj_cap()
    key = hashlib.sha256(json.dumps(kd, sort_keys=True).encode()).hexdigest()[:20]
    out = cache_dir() / f"{prefix}_{arch}_{key}.so"
    if out.exists():
        return out, False, key
    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix=f"build_{key}_", dir=cache_dir()))
    try:
        def compile_unit(name):
            (work / name).write_text(units[name])
            r = subprocess.run([nvcc, *unit_command(name, arch, defines, unit_arch, include), "-c", "-o",
                                str(work / (name + ".o")), str(work / name)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True)
            if r.returncode:
                hint = (f" (killed by signal {-r.returncode}: probably out of host memory; set DK_BUILD_JOBS lower than "
                        f"{build_jobs()})") if r.returncode < 0 else ""
                raise RuntimeError(f"nvcc failed on {name}{hint}:\n" + "\n".join([x for i, x in enumerate(r.stdout.splitlines()) if " error" in x or "error:" in x][:20]) + "\n" + r.stdout[-1500:])
        with ThreadPoolExecutor(max_workers=max(1, min(len(units), build_jobs()))) as ex:
            list(ex.map(compile_unit, sorted(units)))
        r = subprocess.run([nvcc, "-shared", f"-arch={arch}", "-o", str(work / "lib.so"),
                            *(str(work / (n + ".o")) for n in sorted(units))], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
        if r.returncode:
            raise RuntimeError(f"nvcc link failed:\n{r.stdout[-4000:]}")
        os.replace(work / "lib.so", out)
    finally:
        from nablaengine import workdir
        if workdir.keep_requested():  # $DK_KEEP_WORK: keep the generated units and objects (code-size work)
            print(f"nablaengine.jax_ffi: kept the build directory {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)
    STATS["builds"] += 1
    STATS["build_seconds"] += time.time() - t0
    return out, True, key
