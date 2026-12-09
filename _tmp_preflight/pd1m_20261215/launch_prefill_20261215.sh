#!/usr/bin/env bash
# =============================================================================
# launch_prefill_20261215.sh  (not part of the PR)
# Ascend/sglang release/20261215 — 1P1D (1M/1K, 99% 命中) Prefill 节点启动脚本
#
# 默认运行节点: 61.47.19.66 (HTTP :30001, Bootstrap :8998)
# 支持:
#   bash launch_prefill_20261215.sh              # 正常前台启动
#   bash launch_prefill_20261215.sh --preflight  # 5秒 prepare_server_args 校验
#   bash launch_prefill_20261215.sh --print-cmd  # 打印完整启动命令
# =============================================================================
set -eo pipefail

MODE=${1:-}
case "$MODE" in
  ''|--preflight|--print-cmd) ;;
  *) echo "Usage: bash $0 [--preflight|--print-cmd]" >&2; exit 2 ;;
esac

REPO_DIR=${REPO_DIR:-/home/a00821909/sglang}
PREFILL_IP=${PREFILL_IP:-61.47.19.66}
PORT=${PORT:-30001}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
MOONCAKE_RPC_PORT=${MOONCAKE_RPC_PORT:-50051}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}

# ---- 并行与显存配置 ----
TP_SIZE=${TP_SIZE:-16}
PP_SIZE=${PP_SIZE:-1}
DP_SIZE=${DP_SIZE:-1}                           # 配对A: DP=1,USE_CP=1(attn_tp=1) | 配对B: DP=8,USE_CP=0(attn_tp=2)
USE_CP=${USE_CP:-1}
CP_STRATEGY=${CP_STRATEGY:-interleave}          # DSV4.1+DSPARK+PD 必须用 interleave
CHUNKED_PREFILL=${CHUNKED_PREFILL:-16384}       # 10K 独立后缀 1 步算完
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-16384}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-16}
SWA_PREFIX_TAILS=${SWA_PREFIX_TAILS:-2}
MEM_FRACTION=${MEM_FRACTION:-0.92}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-0}         # 0=剩余 HBM 全部给 KV (~3.0M full_token)
MOE_BACKEND=${MOE_BACKEND:-ascend_ops}          # ascend_ops | deepep
ASCEND_OPS_CFG=${ASCEND_OPS_CFG:-'{"prefill":"alltoallv","decode":"low_latency"}'}
DEEPEP_MODE=${DEEPEP_MODE:-normal}
DISABLE_OVERLAP=${DISABLE_OVERLAP:-0}

# ---- DSPARK 投机配置（P/D 两端必须对齐！）----
DISABLE_SPEC=${DISABLE_SPEC:-0}
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-7}       # 默认 7 (verify=8)；可设 5 / 6 / 7 / 8
DRAFT_QUANT=${DRAFT_QUANT:-modelslim}
DRAFT_ATTN_BACKEND=${DRAFT_ATTN_BACKEND:-ascend}
FORCE_DRAFT_NON_QUANT=${FORCE_DRAFT_NON_QUANT:-0}

# ---- 零改码提速开关 ----
FUSED_GMM=${FUSED_GMM:-1}
MULTI_STREAM=${MULTI_STREAM:-1}
NEEDS_CPU_SEQ_LENS=${NEEDS_CPU_SEQ_LENS:-0}
DSPARK_MULTI_STREAM=${DSPARK_MULTI_STREAM:-1}
DSPARK_GREEDY_DRAFT=${DSPARK_GREEDY_DRAFT:-1}
DSPARK_FAST_KERNEL=${DSPARK_FAST_KERNEL:-0}
HCCL_BUFFSIZE_VAL=${HCCL_BUFFSIZE:-640}

# ---- MemFabric / Mooncake 传输 ----
MF_PROTOCOL=${MF_PROTOCOL:-device_sdma}
MF_TRANSFER_TIMEOUT=${MF_TRANSFER_TIMEOUT:-30000}
ALL_CP_TRANSFER=${ALL_CP_TRANSFER:-1}
EARLY_SEND_CACHED=${EARLY_SEND_CACHED:-1}
EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

ATTN_TP=$((TP_SIZE / DP_SIZE))
if (( ATTN_TP > 8 )) && [[ "$USE_CP" != "1" ]]; then
  echo "[ERROR] DSV4.1 o_groups=8 要求非 CP 时 attn_tp<=8; 当前 TP=$TP_SIZE DP=$DP_SIZE" >&2
  exit 2
fi

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
unset HCCL_IF_IP HCCL_SOCKET_FAMILY RANK_TABLE_FILE 2>/dev/null || true

if [[ "$MODE" != "--print-cmd" ]]; then
  [[ -d "$MODEL_PATH" ]] || { echo "[ERROR] 权重目录不存在: $MODEL_PATH" >&2; exit 2; }
  if [[ "$MODE" == "" && "${SKIP_PKILL:-0}" != "1" ]]; then
    pkill -9 -f "sglang\.launch_server" 2>/dev/null || true
    pkill -9 -f "sglang::" 2>/dev/null || true
    sleep 2
  fi
  export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/dsv41-jit-cache}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/root/.cache/triton}"
  mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
  export CANN_OP_BUILDER_NO_FPRINT_CACHE=1

  set +u
  for f in /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash \
           /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash \
           /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
           /usr/local/Ascend/nnal/atb/set_env.sh; do
    [[ -f "$f" ]] && source "$f"
  done
  export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"

  export PYTHONPATH="${REPO_DIR}/python:${PYTHONPATH:-}"
  _MF_LIBS=$(python3 - <<'PY'
import os
parts = []
for mod, sub in (("memfabric_hybrid", "lib"), ("mooncake", None)):
    try:
        m = __import__(mod)
        p = os.path.dirname(m.__file__)
        if sub:
            p = os.path.join(p, sub)
        if os.path.isdir(p):
            parts.append(p)
    except Exception:
        pass
print(":".join(parts))
PY
  )
  [[ -n "$_MF_LIBS" ]] && export LD_LIBRARY_PATH="${_MF_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  export MC_TENT_CONF="${MC_TENT_CONF:-/tmp/memfabric_tent_prefill.json}"
  cat > "$MC_TENT_CONF" <<JSON
{"metadata_type":"p2p","rpc_server_hostname":"${PREFILL_IP}","rpc_server_port":0,"log_level":"info","transports":{"memfabric":{"enable":true},"ascend_direct":{"enable":false},"rdma":{"enable":false},"tcp":{"enable":false},"shm":{"enable":false},"gds":{"enable":false},"hp_tcp":{"enable":false},"fabric":{"enable":false},"mnnvl":{"enable":false},"nvlink":{"enable":false}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}
JSON
fi

export MOONCAKE_MASTER="${PREFILL_IP}:${MOONCAKE_RPC_PORT}"
export MC_USE_TENT=1
export MF_PROTOCOL="$MF_PROTOCOL"
export MF_TRANSFER_TIMEOUT="$MF_TRANSFER_TIMEOUT"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export TRANSFORMERS_VERBOSITY=error
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=1800
export ACL_DEVICE_SYNC_TIMEOUT=60
export HCCL_BUFFSIZE="$HCCL_BUFFSIZE_VAL"
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-61000}
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=${HCCL_IFNAME:-lo}
export GLOO_SOCKET_IFNAME=${GLOO_IFNAME:-lo}
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-1800}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-192}

export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT="$FUSED_GMM"
export SGLANG_NPU_USE_MULTI_STREAM="$MULTI_STREAM"
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS="$NEEDS_CPU_SEQ_LENS"
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0

export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export USE_NPU_MOE_GATING_TOP_K=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_DSPARK_ENABLE_MULTI_STREAM="$DSPARK_MULTI_STREAM"
export SGLANG_DSPARK_USE_GREEDY_DRAFT="$DSPARK_GREEDY_DRAFT"
export SGLANG_DSPARK_FAST_KERNEL="$DSPARK_FAST_KERNEL"
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1
export SGLANG_PROFILE_WITH_STACK=False
if [[ "$FORCE_DRAFT_NON_QUANT" == "1" ]]; then
  export FORCE_DRAFT_MODEL_NON_QUANT=1
else
  unset FORCE_DRAFT_MODEL_NON_QUANT
fi

export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-1800}
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-1800}
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER="$ALL_CP_TRANSFER"
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX="$EARLY_SEND_CACHED"

for kv in $EXTRA_ENV; do export "$kv"; done

args=(
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --tp-size "$TP_SIZE"
  --pp-size "$PP_SIZE"
  --attn-dp-size "$DP_SIZE"
  --page-size 128
  --trust-remote-code
  --device npu
  --attention-backend dsv4
  --watchdog-timeout 9000
  --disaggregation-mode prefill
  --disaggregation-transfer-backend mooncake
  --disaggregation-bootstrap-port "$BOOTSTRAP_PORT"
  --mem-fraction-static "$MEM_FRACTION"
  --max-running-requests "$MAX_RUNNING_REQUESTS"
  --swa-prefix-tails "$SWA_PREFIX_TAILS"
  --chunked-prefill-size "$CHUNKED_PREFILL"
  --max-prefill-tokens "$MAX_PREFILL_TOKENS"
  --kv-cache-dtype auto
  --disable-decode-cuda-graph
  --disable-prefill-cuda-graph
  --disable-shared-experts-fusion
  --enable-metrics
  --enable-cache-report
  --language-model-only
  --json-model-override-args '{"quantization_config": null}'
)

if (( DP_SIZE > 1 )); then
  args+=(--enable-dp-lm-head --load-balance-method round_robin)
fi
if [[ "$USE_CP" == "1" ]]; then
  args+=(--enable-prefill-cp --cp-strategy "$CP_STRATEGY")
fi

if [[ "$MOE_BACKEND" == "ascend_ops" ]]; then
  args+=(--moe-a2a-backend ascend_ops --moe-ascend-ops-config "$ASCEND_OPS_CFG")
elif [[ "$MOE_BACKEND" == "deepep" ]]; then
  args+=(--moe-a2a-backend deepep --deepep-mode "$DEEPEP_MODE")
fi

if [[ "$DISABLE_SPEC" != "1" ]]; then
  args+=(
    --speculative-algorithm DSPARK
    --speculative-draft-model-path "$MODEL_PATH"
    --speculative-draft-kv-cache-dtype bf16
    --speculative-dspark-block-size "$DSPARK_BLOCK_SIZE"
  )
  [[ "$DRAFT_QUANT" != "none" ]] && args+=(--speculative-draft-model-quantization "$DRAFT_QUANT")
  [[ "$DRAFT_ATTN_BACKEND" != "none" ]] && args+=(--speculative-draft-attention-backend "$DRAFT_ATTN_BACKEND")
fi

if [[ -n "$MAX_TOTAL_TOKENS" && "$MAX_TOTAL_TOKENS" != "0" ]]; then
  args+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
fi
if [[ "$DISABLE_OVERLAP" == "1" ]]; then
  args+=(--disable-overlap-schedule)
fi
if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  extra_arr=($EXTRA_ARGS)
  args+=("${extra_arr[@]}")
fi

if [[ "$MODE" == "--print-cmd" ]]; then
  printf "ENV: NEEDS_CPU_SEQ_LENS=%s MULTI_STREAM=%s DSPARK_MS=%s GREEDY_DRAFT=%s FUSED_GMM=%s HCCL_BUFFSIZE=%s\n" \
    "$NEEDS_CPU_SEQ_LENS" "$MULTI_STREAM" "$DSPARK_MULTI_STREAM" "$DSPARK_GREEDY_DRAFT" "$FUSED_GMM" "$HCCL_BUFFSIZE"
  printf "CMD: python3 -u -m sglang.launch_server"
  for a in "${args[@]}"; do printf " %q" "$a"; done
  printf "\n"
  exit 0
fi

if [[ "$MODE" == "--preflight" ]]; then
  python3 -u -c '
import json, sys
from sglang.srt.server_args import prepare_server_args
cfg = prepare_server_args(sys.argv[1:])
keys = ("disaggregation_mode","tp_size","attn_dp_size","attn_cp_size","cp_strategy","moe_a2a_backend","speculative_algorithm","speculative_dspark_block_size","speculative_num_draft_tokens","chunked_prefill_size")
print(json.dumps({k: getattr(cfg, k) for k in keys}, default=str))
' "${args[@]}"
  exit 0
fi

echo "==================== release/20261215 1P1D Prefill ===================="
echo "  PREFILL_IP/PORT : $PREFILL_IP:$PORT (Bootstrap:$BOOTSTRAP_PORT)"
echo "  REPO / COMMIT   : $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "  TP/DP/CP        : $TP_SIZE / $DP_SIZE / $([ "$USE_CP" = "1" ] && echo "ON($CP_STRATEGY)" || echo OFF)"
echo "  MOE / FUSED_GMM : $MOE_BACKEND | FUSED_GMM=$FUSED_GMM | MULTI_STREAM=$MULTI_STREAM | NEEDS_CPU_SEQ=$NEEDS_CPU_SEQ_LENS"
echo "  DSPARK          : block=$DSPARK_BLOCK_SIZE (draft_quant=$DRAFT_QUANT, attn=$DRAFT_ATTN_BACKEND, ms=$DSPARK_MULTI_STREAM, greedy=$DSPARK_GREEDY_DRAFT)"
echo "======================================================================="

cd "$REPO_DIR"
exec python3 -u -m sglang.launch_server "${args[@]}"
