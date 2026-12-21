#!/usr/bin/env bash
# Publish this clone's branches to GitHub (never forced: a branch someone else moved is refused), then copy GitHub's
# code branches and tags (excluding gh-pages, which holds large status-page videos) to the cluster mirrors.
# GitHub is the source of truth; any session can run this without clobbering another session's branch.
# Override cluster targets via env: CLARIDEN_MIRROR, CLARIDEN_JUMP, CLARIDEN_SSH_KEY, CLARIDEN_SSH_CERT,
# LYRA_MIRROR, LYRA_HOST, LYRA_FALLBACK_IP, LYRA_SSH_KEY.
set -uo pipefail
cd "$(dirname "$0")/.."
git push -q origin --all 2>&1 | grep -v "^To \|^ ! \[rejected\]\|^hint:" ; git push -q origin --tags 2>/dev/null
git fetch -q origin --prune '+refs/heads/*:refs/remotes/origin/*' '^refs/heads/gh-pages' --tags
git remote set-head origin -d 2>/dev/null || true
SRC='+refs/remotes/origin/*:refs/heads/*'
EXCL_HEAD='^refs/remotes/origin/HEAD'
EXCL_PAGES='^refs/remotes/origin/gh-pages'

CL_KEY="${CLARIDEN_SSH_KEY:-$HOME/.ssh/id_ed25519_cscs}"
CL_CERT="${CLARIDEN_SSH_CERT:-$HOME/.ssh/id_ed25519_cscs-cert.pub}"
CL_JUMP="${CLARIDEN_JUMP:-${USER}@ela.cscs.ch}"
CL_MIRROR="${CLARIDEN_MIRROR:-${USER}@clariden.alps.cscs.ch:/iopsstor/scratch/cscs/${USER}/NablaEngine.git}"
K="-i $CL_KEY -o CertificateFile=$CL_CERT -o IdentitiesOnly=yes -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
CL=clariden
GIT_SSH_COMMAND="ssh $K -o ProxyCommand='ssh $K -W %h:%p $CL_JUMP'" git push -q --prune \
  "$CL_MIRROR" "$SRC" "$EXCL_HEAD" "$EXCL_PAGES" 'refs/tags/*:refs/tags/*' 2>/dev/null || CL="NOT clariden"

# Lyra resolves only through EPFL DNS; fall back to LYRA_FALLBACK_IP when the name doesn't resolve
L="${LYRA_HOST:-lyra.hpc.epfl.ch}"
if [ -n "${LYRA_FALLBACK_IP:-}" ] && ! host "$L" >/dev/null 2>&1; then
  L="$LYRA_FALLBACK_IP"
fi
LY_KEY="${LYRA_SSH_KEY:-$HOME/.ssh/id_ed25519_scitas}"
LY_USER="${LYRA_USER:-$USER}"
LY_MIRROR="${LYRA_MIRROR:-${LY_USER}@${L}:/scratch/${LY_USER}/NablaEngine.git}"
LY=lyra
GIT_SSH_COMMAND="ssh -i $LY_KEY -o IdentitiesOnly=yes -o HostKeyAlias=${LYRA_HOST:-lyra.hpc.epfl.ch} -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3" git push -q --prune \
  "$LY_MIRROR" "$SRC" "$EXCL_HEAD" "$EXCL_PAGES" 'refs/tags/*:refs/tags/*' 2>/dev/null || LY="NOT lyra (unreachable; rerun later)"
echo "GitHub main $(git rev-parse --short origin/main); mirrored to $CL, $LY"
