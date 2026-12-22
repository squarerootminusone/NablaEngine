"""Object and contact scenes for NablaEngine, checked against MuJoCo C.

Defaults to float64 (`DK_FP64=1`) before anything imports `nablaengine`; set `DK_FP64=0` for float32."""
import os

os.environ.setdefault("DK_FP64", "1")
