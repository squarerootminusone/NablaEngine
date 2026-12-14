"""Object and contact scenes for NablaEngine, checked against MuJoCo C.

Float64 unless DK_FP64 says otherwise: the engine of squarerootminusone/NablaMimic (nabla/engine.sh) builds float32
unless DK_FP64 is set, so it defaults to 1 here, before anything imports nablaengine. Lyra's env.sh exports
DK_FP64=0 (Lyra runs float32; float64 runs go on the Clariden GH200)."""
import os

os.environ.setdefault("DK_FP64", "1")
