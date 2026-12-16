#!/usr/bin/env bash
# Publish this clone's branches to GitHub (never forced: a branch someone else moved is refused), then copy GitHub's
# branches and tags to the cluster mirrors. GitHub is the source of truth; the mirrors are exact copies of it, so
# any session can run this without clobbering another session's branch.
set -uo pipefail
cd "$(dirname "$0")/.."
git push -q origin --all 2>&1 | grep -v "^To \|^ ! \[rejected\]\|^hint:" ; git push -q origin --tags 2>/dev/null
git fetch -q origin --prune '+refs/heads/*:refs/remotes/origin/*' --tags; git remote set-head origin -d 2>/dev/null
SRC='+refs/remotes/origin/*:refs/heads/*'
K="-i $HOME/.ssh/id_ed25519_cscs -o CertificateFile=$HOME/.ssh/id_ed25519_cscs-cert.pub -o IdentitiesOnly=yes -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
CL=clariden
GIT_SSH_COMMAND="ssh $K -o ProxyCommand='ssh $K -W %h:%p paulmist@ela.cscs.ch'" git push -q --prune \
  paulmist@clariden.alps.cscs.ch:/iopsstor/scratch/cscs/paulmist/NablaEngine.git "$SRC" '^refs/remotes/origin/HEAD' 'refs/tags/*:refs/tags/*' 2>/dev/null || CL="NOT clariden"
# Lyra resolves only through EPFL DNS; fall back to its address (same host key) when the name doesn't resolve
L=lyra.hpc.epfl.ch; host "$L" >/dev/null 2>&1 || L=10.91.56.10
LY=lyra
GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_scitas -o IdentitiesOnly=yes -o HostKeyAlias=lyra.hpc.epfl.ch -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3" git push -q --prune \
  "misterka@$L:/scratch/misterka/NablaEngine.git" "$SRC" '^refs/remotes/origin/HEAD' 'refs/tags/*:refs/tags/*' 2>/dev/null || LY="NOT lyra (unreachable; rerun later)"
echo "GitHub main $(git rev-parse --short origin/main); mirrored to $CL, $LY"
