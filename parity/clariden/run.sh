#!/bin/bash
# run.sh "cmd": run a command in the parity environment (uenv with nvcc 12.9 and g++ 14), cwd parity/.
exec uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- \
  bash -c "source ${PARITY_DIR:-$ENGINE_DIR}/parity/clariden/env.sh && cd ${PARITY_DIR:-$ENGINE_DIR}/parity && $*"
