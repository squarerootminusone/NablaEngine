"""The scene without its one tendon: p2p_sharpa_iiwa_notendon.xml, for backward passes that refuse tendons (MuJoCo Warp
#1535 as of 357a75d and NablaPO's patched tree of it). The tendon pad_t (fixed, on the inert pad joint pad0) and its
servo pad_ta go; the pad joint stays, unactuated. common.controls keeps the other servos' columns by name.

  python make_notendon.py            # writes p2p_sharpa_iiwa_notendon.xml beside the scene; run with BENCH_XML=it
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / "p2p_sharpa_iiwa.xml").read_text()
s, n1 = re.subn(r"<tendon>.*?</tendon>", "", s, flags=re.S)
s, n2 = re.subn(r"<position name=\"pad_ta\"[^>]*/>", "", s)
assert (n1, n2) == (1, 1), (n1, n2)
(HERE / "p2p_sharpa_iiwa_notendon.xml").write_text(s)
print("wrote p2p_sharpa_iiwa_notendon.xml")
