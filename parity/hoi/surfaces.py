"""Smooth surfaces (nablaengine.contact.shapes.surface) in MuJoCo C, so that scenes with them go through the same checks.

MuJoCo C has no such shape and takes the enclosing box. install(m) compiles the engine's own contact text for the CPU in
double precision (surfaces_host.cpp) and puts it in MuJoCo's collision table for box-box and capsule-box: with it both
simulators step the same shapes. That checks everything after the contact routine, and the engine's derivatives, against
MuJoCo C; the routine itself is checked against shapes MuJoCo C has (scenes54.py) and dense samples.
One model per process; the library's path is in $HOI_SURF_LIB for the reference's worker processes."""
import ctypes
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path


def _text(m):
    from nablaengine import config
    from nablaengine.contact.ccd import __file__ as ccd
    from nablaengine.contact.shapes import surface as sf
    n, fixed = m.ngeom, sf.flats(m)
    with config.frozen({**config.snapshot(), "DK_SURF_FILE": "0"}):  # (the grids in the text, also when the engine reads them from a file)
        t, ids = sf.tables(m, list(range(n)), fixed)
    row = lambda on: ",".join(str(ids[g] if g in ids and (g in fixed) == on else -1) for g in range(n))
    t += (f"\n#define SURF_TWO 1\n#define SURF_FLATS {int(bool(fixed))}\nDKC int c_gsurf[{n}] = {{{row(False)}}};"
          f"\nDKC int c_gflat[{n}] = {{{row(True)}}};\n#define SURF_FLAT_OF(g) c_gflat[g]\n")
    dev = re.sub(r"template <class R, bool TWO = false>\n__device__ int surf_lanes\(.*?\n}\n", "", sf.DEVICE, flags=re.S)
    return (Path(ccd).parent / "dual.cuh").read_text() + "\n" + dev.replace("@TABLES@", t)


def build(m):
    """The compiled library for the model's surfaces, kept by the hash of its text."""
    import mujoco
    host = Path(__file__).parent / "surfaces_host.cpp"
    text = _text(m)
    key = hashlib.sha256((text + host.read_text() + mujoco.__version__).encode()).hexdigest()[:16]
    d = Path(os.environ.get("HOI_SURF_DIR") or Path(tempfile.gettempdir()) / f"hoi_surfaces_{os.getuid()}")
    d.mkdir(parents=True, exist_ok=True)
    lib = d / f"surf_{key}.so"
    if not lib.exists():
        tab, tmp = d / f"surf_{key}.{os.getpid()}.h", d / f"surf_{key}.{os.getpid()}.so"
        tab.write_text(text)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-w", "-shared", "-fPIC", f'-DTAB="{tab}"',
                        f"-I{Path(mujoco.__file__).parent / 'include'}", str(host), "-o", str(tmp)], check=True)
        os.replace(tmp, lib)
        tab.unlink()
    return str(lib)


def load(lib):
    import mujoco
    mj = ctypes.CDLL(next(str(p) for p in Path(mujoco.__file__).parent.glob("libmujoco*") if p.suffix != ".a"))
    ctypes.CDLL(lib).surfaces_install(ctypes.byref(ctypes.c_void_p.in_dll(mj, "mjCOLLISIONFUNC")))


def install(m):
    """MuJoCo C with the model's surfaces, in this process and its workers. Returns the library's hash."""
    lib = build(m)
    if os.environ.get("HOI_SURF_LIB", lib) != lib:
        raise RuntimeError("surfaces: one model per process")
    os.environ["HOI_SURF_LIB"] = lib
    load(lib)
    return Path(lib).stem
