"""Run a hoi check on a fixed subset of the scenes: every Kth scene of each step (K from $PARITY_SUBSET, e.g. 4 for
about a quarter; at least the first scene of every step). Unset or 1: all scenes.

  PARITY_SUBSET=4 python subset.py validate --stage 5 --out ...      # = python -m hoi.validate on the subset
  PARITY_SUBSET=4 python subset.py gradcheck --stage 5 --out ...

summarize.py calls install() too, so its totals count the same subset.
"""
import importlib
import os
import sys


def install():
    k = int(os.environ.get("PARITY_SUBSET") or 1)
    if k <= 1:
        return
    from hoi import scenes
    full = scenes.names

    def names(stage=None):
        ns = full(stage)
        if stage is None:
            return [n for st in sorted({int(x.split("_")[0][1:]) for x in ns}) for n in names(st)]
        return ns[::k]
    scenes.names = names


if __name__ == "__main__":
    install()
    mod = importlib.import_module("hoi." + sys.argv[1])
    sys.argv = [f"hoi.{sys.argv[1]}"] + sys.argv[2:]
    mod.main()
