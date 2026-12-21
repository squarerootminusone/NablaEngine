#!/usr/bin/env bash
# Check out one ref of this repo into DEST and record which build it is.
#
#   bash tools/build_ref.sh REF DEST
#
# REF: a commit SHA (pin this in consumer env scripts), a tag or a branch. The clone comes from $NABLAENGINE_MIRROR
# (the bare mirror on the cluster: Clariden $SCRATCH/NablaEngine.git, Lyra /scratch/$USER/NablaEngine.git), else from
# GitHub. DEST is rebuilt only if it is missing or holds another commit; a DEST with local edits is refused, never
# overwritten. Writes DEST/ENGINE_COMMIT (sha, ref, date) and prints the PYTHONPATH and DK_CACHE_DIR to use. Give every
# engine commit its own kernel cache: the cache key does not cover the patched source, so two builds sharing one
# DK_CACHE_DIR can load each other's kernels. Excludes gh-pages so video artifacts are never fetched.
set -euo pipefail
REF="${1:?REF}"; DEST="${2:?DEST}"
SRC="${NABLAENGINE_MIRROR:-git@github.com:squarerootminusone/NablaEngine.git}"
if [[ ! -d "$DEST/.git" ]]; then
  git clone -q --single-branch --branch main "$SRC" "$DEST"
  git -C "$DEST" config --replace-all remote.origin.fetch '+refs/heads/*:refs/remotes/origin/*'
  git -C "$DEST" config --add remote.origin.fetch '^refs/heads/gh-pages'
fi
if [[ -n "$(git -C "$DEST" status --porcelain --untracked-files=no)" ]]; then
  echo "refusing: $DEST has local edits (commit them to a branch of this repo instead)" >&2; exit 1
fi
git -C "$DEST" fetch -q origin '+refs/heads/*:refs/remotes/origin/*' '^refs/heads/gh-pages' --tags
# Prefer origin/$REF over a stale local branch of the same name; fall back to full SHAs / tags
SHA="$(git -C "$DEST" rev-parse --verify "origin/$REF^{commit}" 2>/dev/null || git -C "$DEST" rev-parse --verify "$REF^{commit}")"
git -C "$DEST" checkout -q --detach "$SHA"
printf 'sha %s\nref %s\nbuilt %s\n' "$SHA" "$REF" "$(date -u +%FT%TZ)" > "$DEST/ENGINE_COMMIT"
echo "engine $SHA ($REF) in $DEST"
echo "export PYTHONPATH=$DEST/src:\$PYTHONPATH DK_CACHE_DIR=\${CACHE_ROOT:-\$HOME/.cache}/dk-${SHA:0:12}"
