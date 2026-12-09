#!/usr/bin/env bash
# =============================================================================
# serve_pure_p_20261215.sh  (not part of the PR)
# Ascend/sglang release/20261215 DeepSeek-V4.1 W4A8 纯P启动脚本
#
# 参考同事 pure-p-a3-b060-portable/serve.sh 最佳 NPU/CANN/HCCL/SGLang 环境参数，
# 严格运行原版 Ascend/sglang release/20261215（不加任何 Python overlay 补丁），
# 通过环境变量参数化 CP策略 / DP / Chunk / Overlap / Multi-Stream / SWA Ratio 等。
#
# 用法：
#   bash serve_pure_p_20261215.sh               # 正常前台启动 server
#   bash serve_pure_p_20261215.sh --preflight   # 仅调用 prepare_server_args 校验参数
#   bash serve_pure_p_20261215.sh --print-cmd   # 仅打印最终启动命令（DRY_RUN 用）
# =============================================================================
set -eo pipefail

MODE=${1:-}
case "$MODE" in
  ''|--preflight|--print-cmd) ;;
  *) echo "Usage: bash $0 [--preflight|--print-cmd]" >&2; exit 2 ;;
esac

# ---- 路径与端口 ----
REPO_DIR=${REPO_DIR:-/home/a00821909/sglang}
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-31090}

# ---- 并行与调度参数 ----
TP_SIZE=${TP_SIZE:-16}
DP_SIZE=${DP_SIZE:-1}
CP_SIZE=${CP_SIZE:-$((TP_SIZE / DP_SIZE))}
CP_STRATEGY=${CP_STRATEGY:-interleave}     # interleave | zigzag
CHUNK_PER_RANK=${CHUNK_PER_RANK:-65536}    # 每 DP rank 分块，全局 = DP_SIZE * CHUNK_PER_RANK
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-131072}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-139264}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-262144}
MEM_FRACTION=${MEM_FRACTION:-0.82}
MAX_RUNNING_REQ=${MAX_RUNNING_REQ:-32}
SWA_RATIO=${SWA_RATIO:-0.51}
SWA_PREFIX_TAILS=${SWA_PREFIX_TAILS:-64}
DISABLE_OVERLAP=${DISABLE_OVERLAP:-1}      # 1=--disable-overlap-schedule, 0=开启 overlap
ENABLE_DP_LM_HEAD=${ENABLE_DP_LM_HEAD:-1}  # 1=--enable-dp-lm-head

# ---- MoE 与加速开关 ----
MOE_BACKEND=${MOE_BACKEND:-ascend_ops}     # ascend_ops | deepep
ASCEND_OPS_CFG=${ASCEND_OPS_CFG:-'{"prefill":"alltoallv","decode":"low_latency"}'}
DEEPEP_MODE=${DEEPEP_MODE:-normal}
FUSED_GMM=${FUSED_GMM:-1}                  # #1531 + #1120 W4A8 融合 GMM1+SwiGLU+Quant
MULTI_STREAM=${MULTI_STREAM:-0}            # SGLANG_NPU_USE_MULTI_STREAM（MoE shared_experts alt_stream 并行）
NEEDS_CPU_SEQ_LENS=${NEEDS_CPU_SEQ_LENS:-0} # 0=消除 per-step pageable D2H StreamSynchronize 气泡
HCCL_BUFFSIZE_VAL=${HCCL_BUFFSIZE:-400}
EXTRA_ARGS=${EXTRA_ARGS:-}

# ---- NPU / CANN / HCCL / SGLang 环境（对齐同事 pure-p-a3-b060-portable/serve.sh）----
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING

if [[ "$MODE" != "--print-cmd" ]]; then
  for f in /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
           /usr/local/Ascend/nnal/atb/set_env.sh; do
    [[ -f "$f" ]] && source "$f"
  done
  export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
fi

export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-300}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1800}
export ACL_DEVICE_SYNC_TIMEOUT=${ACL_DEVICE_SYNC_TIMEOUT:-60}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-lo}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-61800}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export STREAMS_PER_DEVICE=${STREAMS_PER_DEVICE:-32}
export TRANSFORMERS_VERBOSITY=error
export SGLANG_SET_CPU_AFFINITY=${SGLANG_SET_CPU_AFFINITY:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export INF_NAN_MODE_FORCE_DISABLE=${INF_NAN_MODE_FORCE_DISABLE:-1}
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export HCCL_BUFFSIZE="$HCCL_BUFFSIZE_VAL"
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-1800}
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS="$NEEDS_CPU_SEQ_LENS"
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-192}
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT="$FUSED_GMM"
export SGLANG_NPU_USE_MULTI_STREAM="$MULTI_STREAM"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_DIR/python${PYTHONPATH:+:$PYTHONPATH}"

# ---- 组装 launch_server 参数 ----
moe_args=()
if [[ "$MOE_BACKEND" == "ascend_ops" ]]; then
  moe_args=(--ep-size "$TP_SIZE" --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$ASCEND_OPS_CFG")
elif [[ "$MOE_BACKEND" == "deepep" ]]; then
  moe_args=(--ep-size "$TP_SIZE" --moe-a2a-backend deepep --deepep-mode "$DEEPEP_MODE")
else
  echo "Unsupported MOE_BACKEND=$MOE_BACKEND" >&2
  exit 2
fi

GLOBAL_CHUNK=$((DP_SIZE * CHUNK_PER_RANK))

args=(
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --tp-size "$TP_SIZE"
  --attn-dp-size "$DP_SIZE"
  --page-size 128
  --trust-remote-code
  --device npu
  --attention-backend dsv4
  --watchdog-timeout 1200
  --max-running-requests "$MAX_RUNNING_REQ"
  --mem-fraction-static "$MEM_FRACTION"
  --max-total-tokens "$MAX_TOTAL_TOKENS"
  --max-prefill-tokens "$MAX_PREFILL_TOKENS"
  --chunked-prefill-size "$GLOBAL_CHUNK"
  --context-length "$CONTEXT_LENGTH"
  --disable-radix-cache
  --swa-prefix-tails "$SWA_PREFIX_TAILS"
  --swa-full-tokens-ratio "$SWA_RATIO"
  --kv-cache-dtype auto
  --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}'
  --reasoning-parser deepseek-v4
  --language-model-only
  "${moe_args[@]}"
  --disable-shared-experts-fusion
  --enable-metrics
  --enable-cache-report
  --disable-decode-cuda-graph
  --disable-prefill-cuda-graph
)

if (( ENABLE_DP_LM_HEAD == 1 )); then
  args+=(--enable-dp-lm-head)
fi
if (( CP_SIZE > 1 )); then
  args+=(--attn-cp-size "$CP_SIZE" --enable-prefill-cp --cp-strategy "$CP_STRATEGY")
fi
if (( DISABLE_OVERLAP == 1 )); then
  args+=(--disable-overlap-schedule)
fi
if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  extra_arr=($EXTRA_ARGS)
  args+=("${extra_arr[@]}")
fi

if [[ "$MODE" == "--print-cmd" ]]; then
  printf "ENV: HCCL_BUFFSIZE=%s FUSED_GMM=%s MULTI_STREAM=%s NEEDS_CPU_SEQ_LENS=%s\n" \
    "$HCCL_BUFFSIZE" "$SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT" \
    "$SGLANG_NPU_USE_MULTI_STREAM" "$SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS"
  printf "CMD: python3 -u -m sglang.launch_server"
  for a in "${args[@]}"; do printf " %q" "$a"; done
  printf "\n"
  exit 0
fi

if [[ "$MODE" == "--preflight" ]]; then
  python3 -u -c '
import json, os, sys
from sglang.srt.server_args import prepare_server_args
cfg = prepare_server_args(sys.argv[1:])
assert cfg.disable_radix_cache and not cfg.enable_hierarchical_cache and not cfg.speculative_algorithm
assert cfg.disaggregation_mode == "null"
assert cfg.disable_prefill_cuda_graph and cfg.disable_decode_cuda_graph
keys = ("tp_size", "attn_dp_size", "attn_cp_size", "cp_strategy", "chunked_prefill_size", "swa_full_tokens_ratio", "moe_a2a_backend", "disable_overlap_schedule", "disable_radix_cache")
print(json.dumps({k: getattr(cfg, k) for k in keys}, default=str))
' "${args[@]}"
  exit 0
fi

echo "==================== release/20261215 纯P 启动参数 ===================="
echo "  REPO_DIR       : $REPO_DIR"
echo "  MODEL_PATH     : $MODEL_PATH (served as $SERVED_MODEL_NAME)"
echo "  PORT           : $PORT"
echo "  TP/DP/CP       : $TP_SIZE / $DP_SIZE / $CP_SIZE (strategy=$CP_STRATEGY)"
echo "  CHUNK          : global=$GLOBAL_CHUNK (per_rank=$CHUNK_PER_RANK) | MAX_PREFILL=$MAX_PREFILL_TOKENS"
echo "  KV / MEM / SWA : MAX_TOTAL=$MAX_TOTAL_TOKENS | MEM=$MEM_FRACTION | SWA_RATIO=$SWA_RATIO"
echo "  MOE            : $MOE_BACKEND | FUSED_GMM=$FUSED_GMM | MULTI_STREAM=$MULTI_STREAM | OVERLAP=$((1 - DISABLE_OVERLAP))"
echo "  HCCL_BUFFSIZE  : $HCCL_BUFFSIZE | NEEDS_CPU_SEQ_LENS=$NEEDS_CPU_SEQ_LENS"
echo "  EXTRA_ARGS     : ${EXTRA_ARGS:-<none>}"
echo "======================================================================="

exec python3 -u -m sglang.launch_server "${args[@]}"
