"""Which MuJoCo models the engine supports: input validation of a model before anything is built.

Package layout:
- types.py:        constants, Finding/CapabilityReport/UnsupportedModel, and MuJoCo pair helpers
- tree_rules.py:   G1/tree engine rule table (TREE_RULES)
- forest_rules.py: forest engine rule table (FOREST_RULES)
"""
import warnings

import mujoco

from nablaengine import config

from .forest_rules import FOREST_RULES, check_forest
from .tree_rules import TREE_RULES, check_tree
from .types import (
    ADJOINT_TYPES, ALLOW_VAR, COM_BODY, CONTACTS_PER_PAIR, CTRLSPEC_OK, D, DISABLE_NOOP, DISABLE_OK,
    DISABLE_OK_NO_BOX, DISPATCHED, E, ENABLE_OK, FOREST_CONDIM, FOREST_TYPES, FORWARD_TYPES, G, GEOM_CODE, J,
    SCOPES, T, CapabilityReport, Finding, UnsupportedModel, _UNSET, _bits, _jsonable, _mask, _name, _pair_codes,
    _short, collision_geoms, filter_pairs,
)


def check(m, foot_pairs=None, com_body=_UNSET, scope="engine"):
    """The CapabilityReport of model m for a build scope ('forward', 'engine', 'kinematics', or 'forest')."""
    if scope not in SCOPES:
        raise ValueError(f"scope {scope!r}: one of {', '.join(SCOPES)}")
    if scope == "forest":
        return check_forest(m, foot_pairs, None if com_body is _UNSET else com_body)
    if com_body is _UNSET:
        com_body = COM_BODY
    return check_tree(m, foot_pairs, com_body, scope, set(SCOPES[scope]))


def allowed_codes():
    """The codes $DK_ALLOW_UNSUPPORTED lets through (a set; {'all'} for every code)."""
    v = config.env.get(ALLOW_VAR, "").strip()
    return {c.strip() for c in v.split(",") if c.strip()}


def require(m, foot_pairs=None, com_body=_UNSET, scope="engine", context=""):
    """check(), then raise UnsupportedModel if it has errors (except $DK_ALLOW_UNSUPPORTED overrides)."""
    rep = check(m, foot_pairs, com_body, scope)
    errs = rep.errors()
    if errs:
        allow = allowed_codes()
        kept = [f for f in errs if not ("all" in allow or f.code in allow)]
        if kept:
            raise UnsupportedModel(CapabilityReport(scope, [f for f in rep.findings if f not in errs or f in kept]),
                                   context)
        warnings.warn(f"nablaengine: ${ALLOW_VAR}={config.env.get(ALLOW_VAR)}: building for a model the engine does "
                      f"not support ({', '.join(sorted({f.code for f in errs}))}): its physics is not MuJoCo's"
                      + (f" ({context})" if context else ""), RuntimeWarning, stacklevel=2)
    return rep


def diff(a, b):
    """Codes whose status or value differ between two reports."""
    def by_code(r):
        out = {}
        for f in r.findings:
            out.setdefault(f.code, []).append(f)
        return out
    ia, ib = by_code(a), by_code(b)
    res = []
    for code in sorted(set(ia) | set(ib), key=lambda c: (c[0], int("".join(ch for ch in c[1:] if ch.isdigit()) or 0), c)):
        fa, fb = ia.get(code, []), ib.get(code, [])
        sa = [(f.status, f.value) for f in fa]
        sb = [(f.status, f.value) for f in fb]
        if sa != sb:
            res.append(dict(code=code, what=(fa or fb)[0].what, a=sa, b=sb))
    return res


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(description="The engine's capability report of a MuJoCo model (nablaengine.model."
                                             "capability: the input validation of jax_ffi.init and the checks)")
    ap.add_argument("--model", required=True, help="an .mjb or MJCF (.xml) file")
    ap.add_argument("--foot-pairs", default="", help="comma-separated friction (foot) pair indices, or a g1_meta.json")
    ap.add_argument("--com-body", default=None)
    ap.add_argument("--scope", default="engine", choices=sorted(SCOPES))
    ap.add_argument("--all", action="store_true", help="print the passing checks too")
    ap.add_argument("--json", default="", help="write the report here")
    args = ap.parse_args(argv)
    p = Path(args.model)
    m = mujoco.MjModel.from_binary_path(str(p)) if p.suffix == ".mjb" else mujoco.MjModel.from_xml_path(str(p))
    fp = None
    if args.foot_pairs.endswith(".json"):
        fp = json.loads(Path(args.foot_pairs).read_text())["foot_pairs"]
    elif args.foot_pairs:
        fp = [int(x) for x in args.foot_pairs.split(",")]
    rep = check(m, fp, _UNSET if args.com_body is None else args.com_body, args.scope)
    print(rep.table(args.all) or "(no findings)")
    print(rep.summary())
    if args.json:
        Path(args.json).write_text(json.dumps(rep.to_dict(), indent=1) + "\n")
    return 0 if rep.ok() else 1


__all__ = (
    "ADJOINT_TYPES", "ALLOW_VAR", "COM_BODY", "CONTACTS_PER_PAIR", "CTRLSPEC_OK", "CapabilityReport", "D",
    "DISABLE_NOOP", "DISABLE_OK", "DISABLE_OK_NO_BOX", "DISPATCHED", "E", "ENABLE_OK", "FOREST_CONDIM",
    "FOREST_RULES", "FOREST_TYPES", "FORWARD_TYPES", "Finding", "G", "GEOM_CODE", "J", "SCOPES", "T", "TREE_RULES",
    "UnsupportedModel", "allowed_codes", "check", "check_forest", "check_tree", "collision_geoms", "diff",
    "filter_pairs", "main", "require",
)
