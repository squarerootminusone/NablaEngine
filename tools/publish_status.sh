#!/usr/bin/env bash
# Publish https://paulm.ist/NablaEngine/ (GitHub Pages, branch gh-pages): index.html, built by parity/report/status.py
# from parity/results/ and parity/report/tracker.json (the nabla session's validation data), and vid/, the clips the
# page's scene cards show. Clips not given are kept as gh-pages has them.
#
#   tools/publish_status.sh                      # rebuild index.html, keep vid/
#   tools/publish_status.sh --clips DIR          # also replace vid/ with the clips tracker.json names, taken from DIR
#
# gh-pages is always one commit (clips would pile up in history otherwise). The push is a force push with a lease on
# the commit this script started from, so two publishes at once cannot drop each other's part: the later one fails
# and is simply rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
CLIPS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --clips) CLIPS="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[ -z "$CLIPS" ] || [ -d "$CLIPS" ] || { echo "no directory $CLIPS"; exit 1; }
URL="$(git remote get-url origin)"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
git -C "$T" init -q
OLD=""
if git -C "$T" fetch -q "$URL" gh-pages 2>/dev/null; then
  OLD=$(git -C "$T" rev-parse FETCH_HEAD)
  git -C "$T" checkout -q FETCH_HEAD
fi
python3 parity/report/status.py
cp parity/report/site/index.html "$T/index.html"
rm -rf "$T/badges"; cp -R parity/report/site/badges "$T/badges"   # README badges (shields.io endpoint JSON)
rm -rf "$T/validation"   # (a separate tracker page, merged into index.html on 15 Dec)
if [ -n "$CLIPS" ]; then
  rm -rf "$T/vid"; mkdir -p "$T/vid"
  python3 - "$CLIPS" "$T/vid" <<'PY'
import json, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
miss = 0
for r in json.loads(Path("parity/report/tracker.json").read_text())["rows"]:
    for key, ext in (("clips64", "f64"), ("clips", "f32")):
        if r.get(key):
            f = src / f"{r['scene']}.{ext}.mp4"
            if f.exists():
                shutil.copy2(f, dst / f.name)
            else:
                miss += 1
                print("missing", f.name)
print(len(list(dst.iterdir())), "clips,", sum(p.stat().st_size for p in dst.iterdir()) >> 20, "MiB;", miss, "missing")
PY
fi
touch "$T/.nojekyll"
git -C "$T" checkout -q --orphan publish
git -C "$T" add -A
REV="$(git rev-parse --short origin/main 2>/dev/null || git rev-parse --short HEAD)"
git -C "$T" -c user.name="$(git config user.name)" -c user.email="$(git config user.email)" \
  commit -qm "status page at main $REV$([ -n "$CLIPS" ] && echo ", clips replaced")"
if [ -n "$OLD" ]; then
  git -C "$T" push -q --force-with-lease="refs/heads/gh-pages:$OLD" "$URL" publish:refs/heads/gh-pages
else
  git -C "$T" push -q "$URL" publish:refs/heads/gh-pages
fi
echo "published: index.html rebuilt, vid/ $([ -n "$CLIPS" ] && echo replaced || echo kept)"
