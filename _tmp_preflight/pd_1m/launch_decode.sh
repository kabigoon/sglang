#!/bin/bash
# =============================================================================
# _tmp_preflight/pd_1m/launch_decode.sh
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1-Flash W4A8 — 1P1D Decode 节点启动脚本
#
# 默认运行节点: 61.47.19.67 (Decode)
# 用法:
#   bash _tmp_preflight/pd_1m/launch_decode.sh
#   # 常用覆盖:
#   PREFILL_IP=61.47.19.66 DECODE_IP=61.47.19.67 DP_SIZE=16 DECODE_RADIX_CACHE=1 \
#     DECODE_BS="1 2 3 4 6 8" bash _tmp_preflight/pd_1m/launch_decode.sh
#   # 若 Phase 1 需对照关 Decode Radix Cache 或关图排障:
#   DECODE_RADIX_CACHE=0 bash _tmp_preflight/pd_1m/launch_decode.sh
#   DECODE_GRAPH=0 bash _tmp_preflight/pd_1m/launch_decode.sh
#   # 后台起并写日志:
#   nohup bash _tmp_preflight/pd_1m/launch_decode.sh > /tmp/pd1m_decode.log 2>&1 &
#
# 注意: 刻意不设 set -u / set -e (CANN set_env.sh 会引用未定义变量)。
# =============================================================================

REPO_DIR=$(cd "$(dirname "$0")/../.." && pwd)

# ---- 角色与网络配置 ----
PREFILL_IP=${PREFILL_IP:-61.47.19.66}
DECODE_IP=${DECODE_IP:-61.47.19.67}
PORT=${PORT:-8000}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
MOONCAKE_RPC_PORT=${MOONCAKE_RPC_PORT:-50051}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}

# ---- 模型与并行配置 ----
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}
[ -d "$MODEL_PATH" ] || { echo "[ERROR] 权重目录不存在: $MODEL_PATH"; exit 2; }

TP_SIZE=${TP_SIZE:-16}
# 注意 conn.py:1795: DSV4.1 DSpark PD 要求 P/D 两端 attn_tp_size 相等!
#   配对 A (默认): P(DP=1,CP=16 -> attn_tp=1) <-> D(DP=16 -> attn_tp=1)
#   配对 B (对照): P(DP=8,CP=0  -> attn_tp=2) <-> D(DP=8  -> attn_tp=2)
DP_SIZE=${DP_SIZE:-16}
MEM_FRACTION=${MEM_FRACTION:-0.88}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-1500000} # 1.5M tok/rank (~4.6GB KV); DP=16(attn_tp=1) 下先留足图捕获余量, 跑通后再拉高
MOE_BACKEND=${MOE_BACKEND:-deepep}            # deepep (low_latency) | ascend_ops
DEEPEP_MODE=${DEEPEP_MODE:-low_latency}
HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-200}           # 普通 HCCL 域用 200MB 省出 ~2GB HBM; DeepEP LL 走 DEEPEP_HCCL_BUFFSIZE=576

# ---- Decode Radix Cache ----
# 注意: 当前 kv_cache_builder.py:401 限制 DSV4 必须走 CUDA unified_kv_triton 才允许开 Decode Radix Cache;
# Phase 1 先默认设为 0 跑通链路, 后续评估在 NPU DSV4.1 上解锁它以突破单 rank 1.5M KV 的 bs=1 并发上限
DECODE_RADIX_CACHE=${DECODE_RADIX_CACHE:-0}
DECODE_RADIX_PROMPT_ONLY=${DECODE_RADIX_PROMPT_ONLY:-1}

# ---- Decode CUDA/NPU Graph & 1M 序列上限 ----
DECODE_GRAPH=${DECODE_GRAPH:-1}
DECODE_BS=${DECODE_BS:-"1 2 3 4"}
GRAPH_MAX_SEQ=${GRAPH_MAX_SEQ:-1052672}       # 1,048,576 + 4096 (确保 1M+1K 命中 Decode 图)

# ---- DSPARK 投机配置 (必须与 Prefill 端对齐!) ----
DISABLE_SPEC=${DISABLE_SPEC:-0}
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-5}
DRAFT_QUANT=${DRAFT_QUANT:-modelslim}         # 对齐 PR #54661 A3: 显式指定 modelslim 防止 draft 回退 BF16 吃显存; 设 none 关闭
FORCE_DRAFT_NON_QUANT=${FORCE_DRAFT_NON_QUANT:-0}

# ---- MemFabric / Mooncake 传输配置 ----
MF_PROTOCOL=${MF_PROTOCOL:-device_sdma}
MF_TRANSFER_TIMEOUT=${MF_TRANSFER_TIMEOUT:-30000}
ALL_CP_TRANSFER=${ALL_CP_TRANSFER:-1}

EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

echo "==================== 1P1D Decode 启动配置 ===================="
echo "  DECODE_IP / PORT  : $DECODE_IP:$PORT (Bootstrap:$BOOTSTRAP_PORT)"
echo "  MOONCAKE_MASTER   : ${PREFILL_IP}:${MOONCAKE_RPC_PORT}"
echo "  REPO_DIR / COMMIT : $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "  MODEL_PATH        : $MODEL_PATH (served=$SERVED_MODEL_NAME)"
echo "  TP / DP / ATTN_TP : $TP_SIZE / $DP_SIZE / $((TP_SIZE / DP_SIZE))"
echo "  MOE_BACKEND       : $MOE_BACKEND (deepep=$DEEPEP_MODE, HCCL_BUFFSIZE=$HCCL_BUFFSIZE)"
echo "  MEM_FRAC / MAXTOK : $MEM_FRACTION / $MAX_TOTAL_TOKENS"
echo "  DECODE_RADIX      : $DECODE_RADIX_CACHE (prompt_only=$DECODE_RADIX_PROMPT_ONLY)"
echo "  DECODE_GRAPH      : $DECODE_GRAPH (bs=[$DECODE_BS], GRAPH_MAX_SEQ=$GRAPH_MAX_SEQ)"
echo "  DSPARK            : $([ "$DISABLE_SPEC" = "1" ] && echo OFF || echo "ON(block=$DSPARK_BLOCK_SIZE, non_quant=$FORCE_DRAFT_NON_QUANT)")"
echo "  MF_PROTOCOL       : $MF_PROTOCOL (timeout=${MF_TRANSFER_TIMEOUT}ms, all_cp=$ALL_CP_TRANSFER)"
[ -n "$EXTRA_ENV" ]  && echo "  EXTRA_ENV         : $EXTRA_ENV"
[ -n "$EXTRA_ARGS" ] && echo "  EXTRA_ARGS        : $EXTRA_ARGS"
echo "=============================================================="

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
unset HCCL_IF_IP HCCL_SOCKET_FAMILY RANK_TABLE_FILE 2>/dev/null || true

if [ "${SKIP_PKILL:-0}" != "1" ]; then
  pkill -9 -f "sglang\.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
  sleep 2
fi

# ---- 1. Source Ascend CANN & vendor 算子环境 ----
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

# ---- 2. MemFabric / Mooncake 动态库与 TENT 配置 ----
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
export LD_LIBRARY_PATH="${_MF_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export MOONCAKE_MASTER="${PREFILL_IP}:${MOONCAKE_RPC_PORT}"
export MC_USE_TENT=1
export MF_PROTOCOL="$MF_PROTOCOL"
export MF_TRANSFER_TIMEOUT="$MF_TRANSFER_TIMEOUT"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
export MC_TENT_CONF="${MC_TENT_CONF:-/tmp/memfabric_tent_decode.json}"
cat > "$MC_TENT_CONF" <<JSON
{"metadata_type":"p2p","rpc_server_hostname":"${DECODE_IP}","rpc_server_port":0,"log_level":"info","transports":{"memfabric":{"enable":true},"ascend_direct":{"enable":false},"rdma":{"enable":false},"tcp":{"enable":false},"shm":{"enable":false},"gds":{"enable":false},"hp_tcp":{"enable":false},"fabric":{"enable":false},"mnnvl":{"enable":false},"nvlink":{"enable":false}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}
JSON

# ---- 3. A3 DSV4.1 W4A8 + Decode 运行时环境变量 ----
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
# 实测精确需求: DispatchV2 需 ~4.25MB*maxBs (64->272MB), CombineV2 需 8MB*maxBs (64->512MB); 给 576MB 留余量
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-576}
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=${DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS:-2048}
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1

# DSV4.1 W4A8 必设项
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

# DSPARK & 调度稳态项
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

# PD 传输超时
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-1800}
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-1800}
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER="$ALL_CP_TRANSFER"

for kv in $EXTRA_ENV; do export "$kv"; done

# ---- 4. 组装启动参数 ----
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

RADIX_ARGS=()
if [ "$DECODE_RADIX_CACHE" = "1" ]; then
  RADIX_ARGS+=(--disaggregation-decode-enable-radix-cache)
  [ "$DECODE_RADIX_PROMPT_ONLY" = "1" ] && RADIX_ARGS+=(--disaggregation-decode-radix-cache-prompt-only)
fi

MAX_TOK_ARGS=()
[ -n "$MAX_TOTAL_TOKENS" ] && [ "$MAX_TOTAL_TOKENS" != "0" ] && MAX_TOK_ARGS=(--max-total-tokens "$MAX_TOTAL_TOKENS")

echo "启动 SGLang Decode Server..."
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
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --mem-fraction-static "${MEM_FRACTION}" \
  --kv-cache-dtype auto \
  --enable-metrics \
  --enable-cache-report \
  --language-model-only \
  --json-model-override-args '{"quantization_config": null}' \
  ${PARALLEL_ARGS[@]+"${PARALLEL_ARGS[@]}"} \
  ${MOE_ARGS[@]+"${MOE_ARGS[@]}"} \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  ${GRAPH_ARGS[@]+"${GRAPH_ARGS[@]}"} \
  ${RADIX_ARGS[@]+"${RADIX_ARGS[@]}"} \
  ${MAX_TOK_ARGS[@]+"${MAX_TOK_ARGS[@]}"} \
  ${EXTRA_ARGS}
