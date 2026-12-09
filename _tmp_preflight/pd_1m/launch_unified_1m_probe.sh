#!/bin/bash
# =============================================================================
# _tmp_preflight/pd_1m/launch_unified_1m_probe.sh
# 单机 16-die A3 (61.47.19.67) 上午预演专用:
#   不开启 PD 分离, 直接以 Unified 模式加载完全相同的 DSV4.1 W4A8 + DSPARK + 1M Graph,
#   提前验证:
#     1) 1M (1,000,000 + 1,024) 长度下 A3 Indexer/Attention/Compressor 是否稳定无 OOM;
#     2) 1M 上下文下 Decode TPOT (DP=8 vs DP=16) 与 DSPARK accept length 真实基线;
#     3) 提前摸出下午 1P1D Decode 节点能稳压 TPOT <= 20ms 的并发上限与图 bs 配置。
#
# 用法:
#   # 默认 DP=8 (attn_tp=2), DSPARK block=5, 1M Graph:
#   nohup bash _tmp_preflight/pd_1m/launch_unified_1m_probe.sh > /tmp/unified_1m_probe.log 2>&1 &
#   # 对比 DP=16 (attn_tp=1) 或 DSPARK block=3/6:
#   DP_SIZE=16 DSPARK_BLOCK_SIZE=6 bash _tmp_preflight/pd_1m/launch_unified_1m_probe.sh
# =============================================================================

REPO_DIR=$(cd "$(dirname "$0")/../.." && pwd)
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}
[ -d "$MODEL_PATH" ] || { echo "[ERROR] 权重目录不存在: $MODEL_PATH"; exit 2; }

PORT=${PORT:-30000}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
TP_SIZE=${TP_SIZE:-16}
DP_SIZE=${DP_SIZE:-8}                         # 8 (attn_tp=2) | 16 (attn_tp=1)
CHUNKED_PREFILL=${CHUNKED_PREFILL:-$((8192 * DP_SIZE))}  # 每 DP rank 8192
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-16384}
MEM_FRACTION=${MEM_FRACTION:-0.88}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-32}
SWA_PREFIX_TAILS=${SWA_PREFIX_TAILS:-4}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-2200000} # 2.2M tok/rank (~6.6GB KV), 装 2 条独立 1M 且留足图捕获余量
MOE_BACKEND=${MOE_BACKEND:-deepep}
DEEPEP_MODE=${DEEPEP_MODE:-auto}              # Unified 需兼顾 prefill + decode -> auto
HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-200}           # 普通 HCCL 域用 200MB 省显存; DeepEP 单独走 DEEPEP_HCCL_BUFFSIZE=640
DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-640} # CamMoeDispatchNormal(1024) 需 579MB, CombineV2(64) 需 512MB -> 640MB 全过

DECODE_GRAPH=${DECODE_GRAPH:-1}
DECODE_BS=${DECODE_BS:-"1 2 3 4 6 8"}
GRAPH_MAX_SEQ=${GRAPH_MAX_SEQ:-1052672}

DISABLE_SPEC=${DISABLE_SPEC:-0}
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-5}
DRAFT_QUANT=${DRAFT_QUANT:-modelslim}
FORCE_DRAFT_NON_QUANT=${FORCE_DRAFT_NON_QUANT:-0}

EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

echo "================ Unified 1M 单机预演配置 (67) ================"
echo "  MODEL_PATH        : $MODEL_PATH (served=$SERVED_MODEL_NAME, port=$PORT)"
echo "  TP / DP / ATTN_TP : $TP_SIZE / $DP_SIZE / $((TP_SIZE / DP_SIZE))"
echo "  CHUNK / MAX_PREF  : $CHUNKED_PREFILL (全局, $((CHUNKED_PREFILL / DP_SIZE))/rank) / $MAX_PREFILL_TOKENS"
echo "  MEM_FRAC / MAXTOK : $MEM_FRACTION / $MAX_TOTAL_TOKENS"
echo "  MOE_BACKEND       : $MOE_BACKEND ($DEEPEP_MODE, HCCL=$HCCL_BUFFSIZE, DEEPEP_HCCL=$DEEPEP_HCCL_BUFFSIZE)"
echo "  DECODE_GRAPH      : $DECODE_GRAPH (bs=[$DECODE_BS], GRAPH_MAX_SEQ=$GRAPH_MAX_SEQ)"
echo "  DSPARK            : $([ "$DISABLE_SPEC" = "1" ] && echo OFF || echo "ON(block=$DSPARK_BLOCK_SIZE, quant=$DRAFT_QUANT)")"
echo "=============================================================="

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
unset HCCL_IF_IP HCCL_SOCKET_FAMILY RANK_TABLE_FILE 2>/dev/null || true

if [ "${SKIP_PKILL:-0}" != "1" ]; then
  pkill -9 -f "sglang\.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
  sleep 2
fi

export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/dsv41-jit-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/root/.cache/triton}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
export CANN_OP_BUILDER_NO_FPRINT_CACHE=1

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1 || true
sysctl -w vm.swappiness=0 >/dev/null 2>&1 || true
sysctl -w kernel.numa_balancing=0 >/dev/null 2>&1 || true

for f in /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash \
         /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash \
         /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
         /usr/local/Ascend/nnal/atb/set_env.sh; do
  [ -f "$f" ] && source "$f"
done

export PYTHONPATH="${REPO_DIR}/python:${PYTHONPATH:-}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1

export HCCL_BUFFSIZE="$HCCL_BUFFSIZE"
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-61000}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export HCCL_SOCKET_IFNAME=${HCCL_IFNAME:-lo}
export GLOO_SOCKET_IFNAME=${GLOO_IFNAME:-lo}

export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-64}
export DEEPEP_HCCL_BUFFSIZE="$DEEPEP_HCCL_BUFFSIZE"
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
# CamMoeDispatchNormal: per_round=2048 需 945MB; 改为 1024 仅需 ~473MB < DEEPEP_HCCL_BUFFSIZE=576MB (零额外 HBM)
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=${DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS:-1024}
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1

export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_SPLIT_SHARED_EXPERT_OVERLAP=${SGLANG_NPU_SPLIT_SHARED_EXPERT_OVERLAP:-1}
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
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_DSV4_GRAPH_MAX_SEQ="$GRAPH_MAX_SEQ"

export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export USE_NPU_MOE_GATING_TOP_K=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_DSPARK_ENABLE_MULTI_STREAM=0
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1
export SGLANG_PROFILE_WITH_STACK=False
if [ "$FORCE_DRAFT_NON_QUANT" = "1" ]; then
  export FORCE_DRAFT_MODEL_NON_QUANT=1
else
  unset FORCE_DRAFT_MODEL_NON_QUANT
fi

for kv in $EXTRA_ENV; do export "$kv"; done

PARALLEL_ARGS=(--tp-size "$TP_SIZE" --attn-dp-size "$DP_SIZE")
[ "$DP_SIZE" -gt 1 ] && PARALLEL_ARGS+=(--enable-dp-lm-head --load-balance-method round_robin)

MOE_ARGS=(--moe-a2a-backend "$MOE_BACKEND")
[ "$MOE_BACKEND" = "deepep" ] && MOE_ARGS+=(--deepep-mode "$DEEPEP_MODE")

SPEC_ARGS=()
if [ "$DISABLE_SPEC" != "1" ]; then
  SPEC_ARGS=(
    --speculative-algorithm DSPARK
    --speculative-draft-model-path "$MODEL_PATH"
    --speculative-draft-kv-cache-dtype bf16
    --speculative-dspark-block-size "$DSPARK_BLOCK_SIZE"
  )
  [ "$DRAFT_QUANT" != "none" ] && SPEC_ARGS+=(--speculative-draft-model-quantization "$DRAFT_QUANT")
fi

GRAPH_ARGS=()
if [ "$DECODE_GRAPH" = "0" ]; then
  GRAPH_ARGS=(--disable-decode-cuda-graph --disable-prefill-cuda-graph)
else
  # shellcheck disable=SC2206
  BS_LIST=($DECODE_BS)
  GRAPH_ARGS=(--disable-prefill-cuda-graph --cuda-graph-bs-decode "${BS_LIST[@]}")
fi

MAX_TOK_ARGS=()
[ -n "$MAX_TOTAL_TOKENS" ] && [ "$MAX_TOTAL_TOKENS" != "0" ] && MAX_TOK_ARGS=(--max-total-tokens "$MAX_TOTAL_TOKENS")

cd "$REPO_DIR"
exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host 0.0.0.0 --port "${PORT}" \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attention-backend dsv4 \
  --watchdog-timeout 9000 \
  --mem-fraction-static "${MEM_FRACTION}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --swa-prefix-tails "${SWA_PREFIX_TAILS}" \
  --chunked-prefill-size "${CHUNKED_PREFILL}" \
  --max-prefill-tokens "${MAX_PREFILL_TOKENS}" \
  --kv-cache-dtype auto \
  --enable-metrics \
  --enable-cache-report \
  --language-model-only \
  --json-model-override-args '{"quantization_config": null}' \
  ${PARALLEL_ARGS[@]+"${PARALLEL_ARGS[@]}"} \
  ${MOE_ARGS[@]+"${MOE_ARGS[@]}"} \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  ${GRAPH_ARGS[@]+"${GRAPH_ARGS[@]}"} \
  ${MAX_TOK_ARGS[@]+"${MAX_TOK_ARGS[@]}"} \
  ${EXTRA_ARGS}
