#!/usr/bin/env bash
# Push every branch and tag to GitHub and to the cluster mirrors (Clariden through ela, Lyra direct).
set -euo pipefail
cd "$(dirname "$0")/.."
git push -q origin --all && git push -q origin --tags
K="-i $HOME/.ssh/id_ed25519_cscs -o CertificateFile=$HOME/.ssh/id_ed25519_cscs-cert.pub -o IdentitiesOnly=yes -o ConnectTimeout=20"
GIT_SSH_COMMAND="ssh $K -o ProxyCommand='ssh $K -W %h:%p paulmist@ela.cscs.ch'" git push -q --force clariden --all
GIT_SSH_COMMAND="ssh $K -o ProxyCommand='ssh $K -W %h:%p paulmist@ela.cscs.ch'" git push -q clariden --tags
# Lyra resolves only through EPFL DNS; fall back to its address (same host key) when the name doesn't resolve
L=lyra.hpc.epfl.ch; host "$L" >/dev/null 2>&1 || L=10.91.56.10
export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_scitas -o IdentitiesOnly=yes -o HostKeyAlias=lyra.hpc.epfl.ch"
git push -q --force "misterka@$L:/scratch/misterka/NablaEngine.git" 'refs/heads/*:refs/heads/*' 2>&1 | grep -v "SCITAS\|Warning\|Please read" || true
git push -q "misterka@$L:/scratch/misterka/NablaEngine.git" --tags 2>&1 | grep -v "SCITAS\|Warning\|Please read" || true
echo "pushed $(git rev-parse --short main) to origin, clariden, lyra"
