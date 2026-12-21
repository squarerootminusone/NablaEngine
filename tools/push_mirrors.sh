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
# the cluster user names: NE_CSCS_USER (default $USER) and NE_LYRA_USER (Lyra is skipped without it), from the
# environment or ~/.config/nablaengine/mirrors.env
[ -f "$HOME/.config/nablaengine/mirrors.env" ] && . "$HOME/.config/nablaengine/mirrors.env"
CU=${NE_CSCS_USER:-$USER}; LU=${NE_LYRA_USER:-}
EXCL_HEAD='^refs/remotes/origin/HEAD'
EXCL_PAGES='^refs/remotes/origin/gh-pages'
K="-i $HOME/.ssh/id_ed25519_cscs -o CertificateFile=$HOME/.ssh/id_ed25519_cscs-cert.pub -o IdentitiesOnly=yes -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
CL=clariden
GIT_SSH_COMMAND="ssh $K -o ProxyCommand='ssh $K -W %h:%p $CU@ela.cscs.ch'" git push -q --prune \
  "$CU@clariden.alps.cscs.ch:/iopsstor/scratch/cscs/$CU/NablaEngine.git" "$SRC" "$EXCL_HEAD" "$EXCL_PAGES" 'refs/tags/*:refs/tags/*' 2>/dev/null || CL="NOT clariden"
# Lyra resolves only through EPFL DNS; fall back to its address (same host key) when the name doesn't resolve
L=lyra.hpc.epfl.ch; host "$L" >/dev/null 2>&1 || L=10.91.56.10
LY=lyra
if [ -n "$LU" ]; then
  GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_scitas -o IdentitiesOnly=yes -o HostKeyAlias=lyra.hpc.epfl.ch -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3" git push -q --prune \
    "$LU@$L:/scratch/$LU/NablaEngine.git" "$SRC" "$EXCL_HEAD" "$EXCL_PAGES" 'refs/tags/*:refs/tags/*' 2>/dev/null || LY="NOT lyra (unreachable; rerun later)"
else
  LY="NOT lyra (NE_LYRA_USER unset)"
fi
echo "GitHub main $(git rev-parse --short origin/main); mirrored to $CL, $LY"
