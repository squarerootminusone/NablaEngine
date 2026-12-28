"""Every hot-path XLA_FFI_DEFINE_HANDLER_SYMBOL must declare kCmdBufferCompatible (directly or via ffi_cmdbuf.py),
unless explicitly allowlisted below. Static CPU check; run by tools/check.py and CI."""

import re
import sys
from pathlib import Path

from nablaengine.codegen import ffi_cmdbuf

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "nablaengine"
HANDLER_RE = re.compile(r"XLA_FFI_DEFINE_HANDLER_SYMBOL\s*\(\s*([A-Za-z0-9_]+)\s*,([\s\S]*?)\)\s*;")

# Intentionally unmarked handlers (non-hot-path, scratch-allocator, or pending cmdbuf work):
ALLOW_UNMARKED = frozenset((
    "DkStepKin", "DkStepFwdKin", "DkStepBwdKin", "DkStepBwdSoftKin",  # keep scratch allocator (ffi_cmdbuf docstring)
    "DkStepBwdSur", "DkStepBwdSurKin",                                # contact-surrogate backward
    "DkStepAct", "DkStepFwdAct", "DkStepBwdAct",                      # muscle actuators (ffi_cmdbuf disabled)
    "DkTerrainRays", "DkRayVjp", "DkOptixRays", "DkSceneRays",        # ray / sensor FFI
    "DstQuery", "DstQueryVjp",                                        # distance queries
    "DqKin", "DqKinVjp", "DqDyn", "DqJac", "DqJacVjp",                # dynamics queries (pending feat/dynq-cmdbuf)
))
HOT_CMDBUF = frozenset(("DkStep", "DkStepFwd", *ffi_cmdbuf.MARKED))


def main():
    patched = ffi_cmdbuf.ffi_unit((SRC / "codegen" / "sources" / "ffi_shims.cuh").read_text())
    patched_ok = {m.group(1) for m in HANDLER_RE.finditer(patched) if "kCmdBufferCompatible" in m.group(2)}
    missing_hot = sorted(HOT_CMDBUF - patched_ok)
    errors = [f"ffi_cmdbuf did not mark hot-path handler {s}" for s in missing_hot]

    for p in sorted(SRC.rglob("*")):
        if p.suffix not in (".cuh", ".py") or p.name == "ffi_cmdbuf.py":
            continue
        for m in HANDLER_RE.finditer(p.read_text()):
            sym, body = m.group(1), m.group(2)
            if "kCmdBufferCompatible" in body or sym in patched_ok or sym in ALLOW_UNMARKED:
                continue
            rel = p.relative_to(ROOT).as_posix()
            errors.append(f"{rel}: {sym} omits kCmdBufferCompatible (mark it or allowlist in check_cmdbuf.py)")

    if errors:
        print("\n".join(errors))
        return 1
    print(f"cmdbuf ok ({len(patched_ok)} hot-path marked, {len(ALLOW_UNMARKED)} allowlisted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
