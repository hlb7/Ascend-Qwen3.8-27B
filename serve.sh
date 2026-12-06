#!/usr/bin/env bash
set -eo pipefail
repo=$(cd -- "$(dirname -- "$0")" && pwd)
: "${MODEL_DIR:?Set the local model directory}"
: "${CANN_SET_ENV:?Set the toolkit set_env.sh path}"
: "${ATB_SET_ENV:?Set the ATB set_env.sh path}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select four physical cards}"
source "$CANN_SET_ENV"
source "$ATB_SET_ENV"
export ASCEND_RT_VISIBLE_DEVICES VLLM_USE_V1=0 HF_HUB_OFFLINE=1 PP4_ACTIVE_WAIT=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$repo:$repo/core${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
export QWEN38_HYBRID_GE=1 QWEN38_PP_MTP=1 QWEN38_MTP_K=1
unset QWEN38_SHORT_GE QWEN38_MTP_DRAFT_GE
exec "${PYTHON_BIN:-python3}" -m vllm.entrypoints.cli.main serve "$MODEL_DIR" \
  --served-model-name Qwen3.8-27B --pipeline-parallel-size 4 --tensor-parallel-size 1 \
  --dtype float16 --enforce-eager --max-model-len 256 --max-num-batched-tokens 256 \
  --max-num-seqs 8 --gpu-memory-utilization 0.75 --host 127.0.0.1 --port "${PORT:-18438}"
