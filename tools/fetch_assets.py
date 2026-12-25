#!/usr/bin/env python3
"""Fetch, inspect, or verify NablaEngine externalized binary asset packs from HuggingFace.

Examples:
  python tools/fetch_assets.py                                  # fetch all packs into default cache
  python tools/fetch_assets.py --dest "$SCRATCH/nablaengine-assets"   # pre-populate offline cluster cache
  python tools/fetch_assets.py --in-place                       # unpack directly into this git checkout
  python tools/fetch_assets.py --pack benchmarks-data,fixtures-ref
  python tools/fetch_assets.py --list                           # show pack status across search roots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from nablaengine.data import assets as _assets  # noqa: E402


def main():
    repo, rev, packs = _assets.load_manifest()
    ap = argparse.ArgumentParser(description="Fetch NablaEngine binary asset packs from HuggingFace.")
    ap.add_argument(
        "--pack",
        default=None,
        help=f"comma-separated subset of packs (default: all: {', '.join(packs)})",
    )
    ap.add_argument(
        "--dest",
        default=None,
        help="destination directory (default: $DK_ASSETS_DIR, $SCRATCH/nablaengine-assets if present, or ~/.cache/nablaengine/assets)",
    )
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="unpack directly into the repository checkout (ignored by .gitignore)",
    )
    ap.add_argument("--force", action="store_true", help="re-download and overwrite even if already present")
    ap.add_argument("--list", action="store_true", help="list packs, revision, and search roots without downloading")
    ap.add_argument("--quiet", action="store_true", help="suppress progress messages")
    args = ap.parse_args()

    if args.dest and args.in_place:
        ap.error("--dest and --in-place are mutually exclusive")

    if args.list:
        print(f"repo:     {repo}")
        print(f"revision: {rev}")
        print(f"roots:    {', '.join(str(r) for r in _assets.search_roots())}")
        for name, (archive, sha256, size_bytes, prefixes) in packs.items():
            markers = [r for r in _assets.search_roots() if _assets._marker_path(r, archive).is_file()]
            status = f"cached in {markers[0]}" if markers else "not cached"
            print(f"  {name:18s} {size_bytes / 1e6:5.1f} MB  {sha256[:12]}  {status}  ({', '.join(prefixes)})")
        return 0

    selected = list(packs) if not args.pack else [p.strip() for p in args.pack.split(",") if p.strip()]
    dest = REPO if args.in_place else (Path(args.dest).expanduser() if args.dest else _assets.download_root())
    for name in selected:
        out_dir, files = _assets.fetch_pack(name, dest=dest, force=args.force, quiet=args.quiet)
        if not args.quiet:
            if files is None:
                print(f"OK   {name:18s} already up to date in {out_dir}")
            else:
                print(f"OK   {name:18s} unpacked {len(files)} files into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
