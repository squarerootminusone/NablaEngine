#!/usr/bin/env bash
# Push every branch and tag to GitHub and to the cluster mirrors (Clariden through ela, Lyra direct).
set -euo pipefail
cd "$(dirname "$0")/.."
git push -q origin --all && git push -q origin --tags
K="-i $HOME/.ssh/id_ed25519_cscs -o CertificateFile=$HOME/.ssh/id_ed25519_cscs-cert.pub -o IdentitiesOnly=yes -o ConnectTimeout=20"
GIT_SSH_COMMAND="ssh $K -o ProxyCommand='ssh $K -W %h:%p paulmist@ela.cscs.ch'" git push -q --force clariden --all
GIT_SSH_COMMAND="ssh $K -o ProxyCommand='ssh $K -W %h:%p paulmist@ela.cscs.ch'" git push -q clariden --tags
GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_scitas -o IdentitiesOnly=yes" git push -q --force lyra --all 2>&1 | grep -v "SCITAS\|Warning\|Please read" || true
GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_scitas -o IdentitiesOnly=yes" git push -q lyra --tags 2>&1 | grep -v "SCITAS\|Warning\|Please read" || true
echo "pushed $(git rev-parse --short main) to origin, clariden, lyra"
