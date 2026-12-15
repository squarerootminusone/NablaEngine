#!/usr/bin/env bash
# Build the status page (parity/report/status.py) and publish it to the gh-pages branch, which GitHub Pages serves.
# gh-pages holds only the generated page: each publish replaces it with one commit (the one force push in this repo).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 parity/report/status.py
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cp parity/report/site/index.html "$T/"
touch "$T/.nojekyll"
git -C "$T" init -q -b gh-pages
git -C "$T" add -A
git -C "$T" -c user.name="$(git config user.name)" -c user.email="$(git config user.email)" \
  commit -qm "status page at main $(git rev-parse --short main)"
git -C "$T" push -q --force "$(git remote get-url origin)" gh-pages
echo "published; GitHub Pages serves it within a minute"
