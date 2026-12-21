#!/bin/bash
# run.sh "cmd": run a command in the parity environment (uenv with nvcc 12.9 and g++ 14), cwd parity/.
UENV_ARGS=()
[ -n "${UENV_REPO:-}" ] && UENV_ARGS=(--repo "$UENV_REPO")
exec uenv "${UENV_ARGS[@]}" run "${UENV_IMAGE:-pytorch/v2.9.1:v2}" --view=default -- \
  bash -c "source ${PARITY_DIR:-$ENGINE_DIR}/parity/clariden/env.sh && cd ${PARITY_DIR:-$ENGINE_DIR}/parity && $*"
