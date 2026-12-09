#!/bin/bash
# =============================================================================
# _tmp_preflight/pd_1m/launch_prefill.sh
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1-Flash W4A8 — 1P1D Prefill 节点启动脚本
#
# 默认运行节点: 61.47.19.66 (Prefill + mooncake_master)
# 用法:
#   bash _tmp_preflight/pd_1m/launch_prefill.sh
#   # 常用覆盖:
#   PREFILL_IP=61.47.19.66 DP_SIZE=1 USE_CP=1 CHUNKED_PREFILL=36864 \
#     MEM_FRACTION=0.90 MAX_TOTAL_TOKENS=1600000 bash _tmp_preflight/pd_1m/launch_prefill.sh
#   # 若想在 Phase 1 先不带 DSPARK 排障:
#   DISABLE_SPEC=1 bash _tmp_preflight/pd_1m/launch_prefill.sh
#   # 后台起并写日志:
#   nohup bash _tmp_preflight/pd_1m/launch_prefill.sh > /tmp/pd1m_prefill.log 2>&1 &
#
# 注意: 刻意不设 set -u / set -e (CANN set_env.sh 会引用未定义变量)。
# =============================================================================

REPO_DIR=$(cd "$(dirname "$0")/../.." && pwd)

# ---- 角色与网络配置 ----
PREFILL_IP=${PREFILL_IP:-61.47.19.66}
PORT=${PORT:-30001}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
MOONCAKE_RPC_PORT=${MOONCAKE_RPC_PORT:-50051}
MOONCAKE_METRICS_PORT=${MOONCAKE_METRICS_PORT:-50052}
START_MOONCAKE_MASTER=${START_MOONCAKE_MASTER:-0}  # P2P MemFabric 传输无需 master; 开 L3 HiCache 时再设 1
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
LOG_DIR=${LOG_DIR:-/tmp/pd1m_logs}
mkdir -p "$LOG_DIR"

# ---- 模型与并行配置 ----
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}
[ -d "$MODEL_PATH" ] || { echo "[ERROR] 权重目录不存在: $MODEL_PATH"; exit 2; }

TP_SIZE=${TP_SIZE:-16}
PP_SIZE=${PP_SIZE:-1}
DP_SIZE=${DP_SIZE:-1}                         # 默认 DP=1, CP=16: 整机只存 1 份 990K 前缀 + 1M 冷启动极稳
USE_CP=${USE_CP:-1}                           # DP=1 时必须开 CP (o_groups=8)
CP_STRATEGY=${CP_STRATEGY:-interleave}        # deepseek_v4_hook.py:421 要求 DSV4.1+DSPARK+PD Prefill CP 必须用 interleave
CHUNKED_PREFILL=${CHUNKED_PREFILL:-16384}     # 10K 增量 1 步算完; 相比 36K 可把 SWA cap 与激活显存都砍半
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-16384}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-16}  # 对齐 PR #54661 A3; 避免默认 256 把 SWA pool cap 撑到 26GB
SWA_PREFIX_TAILS=${SWA_PREFIX_TAILS:-2}       # 单前缀 (--prefix_num 1) 场景 2 个 tail 足够, 省出数 GB 给 1M full KV
MEM_FRACTION=${MEM_FRACTION:-0.92}            # P 端无 CUDA Graph, 16K chunk 激活低, 0.92 可为 1M full KV 留足余量
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-0}       # 0 = 让 configurator 把剩余预算全部分给 full KV (实测 ~1.25M-1.35M)
MOE_BACKEND=${MOE_BACKEND:-ascend_ops}        # ascend_ops | deepep
DEEPEP_MODE=${DEEPEP_MODE:-normal}
DISABLE_OVERLAP=${DISABLE_OVERLAP:-0}         # 1 = --disable-overlap-schedule

# ---- DSPARK 投机配置 (1P1D 两端必须对齐) ----
DISABLE_SPEC=${DISABLE_SPEC:-0}
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-5}
DRAFT_QUANT=${DRAFT_QUANT:-modelslim}         # 对齐 PR #54661 A3: 显式指定 modelslim 防止 draft 回退 BF16 吃显存; 设 none 关闭
FORCE_DRAFT_NON_QUANT=${FORCE_DRAFT_NON_QUANT:-0}

# ---- HiCache L2/L3 (默认关: 单前缀 990K 仅 7.7 GiB, L1 HBM 直接装下) ----
ENABLE_HICACHE=${ENABLE_HICACHE:-0}
HICACHE_RATIO=${HICACHE_RATIO:-1.5}

# ---- MemFabric / Mooncake 传输配置 ----
MF_PROTOCOL=${MF_PROTOCOL:-device_sdma}
MF_TRANSFER_TIMEOUT=${MF_TRANSFER_TIMEOUT:-30000}
ALL_CP_TRANSFER=${ALL_CP_TRANSFER:-1}
EARLY_SEND_CACHED=${EARLY_SEND_CACHED:-1}

EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

ATTN_TP=$((TP_SIZE / DP_SIZE))
if [ "$ATTN_TP" -gt 8 ] && [ "$USE_CP" != "1" ]; then
  echo "[ERROR] DSV4.1 o_groups=8 要求非 CP 时 attn_tp<=8; 当前 TP=$TP_SIZE DP=$DP_SIZE, 请设 USE_CP=1 或 DP_SIZE>=2。"
  exit 2
fi

echo "==================== 1P1D Prefill 启动配置 ===================="
echo "  PREFILL_IP        : $PREFILL_IP (HTTP:$PORT, Bootstrap:$BOOTSTRAP_PORT)"
echo "  MOONCAKE_MASTER   : ${PREFILL_IP}:${MOONCAKE_RPC_PORT} (start=$START_MOONCAKE_MASTER)"
echo "  REPO_DIR / COMMIT : $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "  MODEL_PATH        : $MODEL_PATH (served=$SERVED_MODEL_NAME)"
echo "  TP / PP / DP / CP : $TP_SIZE / $PP_SIZE / $DP_SIZE / $([ "$USE_CP" = "1" ] && echo "ON($CP_STRATEGY)" || echo "OFF")"
echo "  MOE_BACKEND       : $MOE_BACKEND (deepep=$DEEPEP_MODE)"
echo "  CHUNK / MAX_PREF  : $CHUNKED_PREFILL / $MAX_PREFILL_TOKENS"
echo "  MEM_FRAC / MAXTOK : $MEM_FRACTION / $MAX_TOTAL_TOKENS"
echo "  DSPARK            : $([ "$DISABLE_SPEC" = "1" ] && echo OFF || echo "ON(block=$DSPARK_BLOCK_SIZE, non_quant=$FORCE_DRAFT_NON_QUANT)")"
echo "  HICACHE           : $([ "$ENABLE_HICACHE" = "1" ] && echo "ON(ratio=$HICACHE_RATIO)" || echo "OFF(pure L1 HBM)")"
echo "  MF_PROTOCOL       : $MF_PROTOCOL (timeout=${MF_TRANSFER_TIMEOUT}ms, all_cp=$ALL_CP_TRANSFER, early_send=$EARLY_SEND_CACHED)"
[ -n "$EXTRA_ENV" ]  && echo "  EXTRA_ENV         : $EXTRA_ENV"
[ -n "$EXTRA_ARGS" ] && echo "  EXTRA_ARGS        : $EXTRA_ARGS"
echo "==============================================================="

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
export MC_TENT_CONF="${MC_TENT_CONF:-/tmp/memfabric_tent_prefill.json}"
cat > "$MC_TENT_CONF" <<JSON
{"metadata_type":"p2p","rpc_server_hostname":"${PREFILL_IP}","rpc_server_port":0,"log_level":"info","transports":{"memfabric":{"enable":true},"ascend_direct":{"enable":false},"rdma":{"enable":false},"tcp":{"enable":false},"shm":{"enable":false},"gds":{"enable":false},"hp_tcp":{"enable":false},"fabric":{"enable":false},"mnnvl":{"enable":false},"nvlink":{"enable":false}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}
JSON

if [ "$START_MOONCAKE_MASTER" = "1" ]; then
  echo "[1/2] 启动 mooncake_master (${PREFILL_IP}:${MOONCAKE_RPC_PORT})..."
  pkill -f mooncake_master 2>/dev/null || true
  sleep 1
  nohup mooncake_master \
    --rpc_address=0.0.0.0 \
    --rpc_port="${MOONCAKE_RPC_PORT}" \
    --metrics_host=127.0.0.1 \
    --metrics_port="${MOONCAKE_METRICS_PORT}" \
    --eviction_high_watermark_ratio=0.95 \
    > "${LOG_DIR}/mooncake_master.log" 2>&1 &
  sleep 3
  if ! pgrep -f mooncake_master >/dev/null 2>&1; then
    echo "[ERROR] mooncake_master 启动失败，请查看 ${LOG_DIR}/mooncake_master.log"
    cat "${LOG_DIR}/mooncake_master.log"
    exit 1
  fi
fi

# ---- 3. A3 DSV4.1 W4A8 + 1P1D 运行时环境变量 ----
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1

export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-640}
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-61000}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export HCCL_SOCKET_IFNAME=${HCCL_IFNAME:-lo}
export GLOO_SOCKET_IFNAME=${GLOO_IFNAME:-lo}

export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-16}
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-384}
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=${DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS:-4096}
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1

# DSV4.1 W4A8 必设项 (注意: W4A8 必须 SGLANG_DSV4_FP4_EXPERTS=True!)
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export SGLANG_NPU_USE_MULTI_STREAM=1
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

# PD 传输超时与加速项
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-1800}
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-1800}
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER="$ALL_CP_TRANSFER"
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX="$EARLY_SEND_CACHED"

for kv in $EXTRA_ENV; do export "$kv"; done

# ---- 4. 组装启动参数 ----
PARALLEL_ARGS=(--tp-size "$TP_SIZE" --pp-size "$PP_SIZE" --attn-dp-size "$DP_SIZE")
[ "$DP_SIZE" -gt 1 ] && PARALLEL_ARGS+=(--enable-dp-lm-head --load-balance-method round_robin)
[ "$USE_CP" = "1" ] && PARALLEL_ARGS+=(--enable-prefill-cp --cp-strategy "$CP_STRATEGY")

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

HICACHE_ARGS=()
if [ "$ENABLE_HICACHE" = "1" ]; then
  HICACHE_ARGS=(
    --enable-hierarchical-cache
    --hicache-io-backend kernel_ascend
    --hicache-ratio "$HICACHE_RATIO"
    --hicache-write-policy write_through
  )
fi

MAX_TOK_ARGS=()
[ -n "$MAX_TOTAL_TOKENS" ] && [ "$MAX_TOTAL_TOKENS" != "0" ] && MAX_TOK_ARGS=(--max-total-tokens "$MAX_TOTAL_TOKENS")

OVL_ARGS=()
[ "$DISABLE_OVERLAP" = "1" ] && OVL_ARGS=(--disable-overlap-schedule)

echo "[2/2] 启动 SGLang Prefill Server..."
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
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}" \
  --mem-fraction-static "${MEM_FRACTION}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --swa-prefix-tails "${SWA_PREFIX_TAILS}" \
  --chunked-prefill-size "${CHUNKED_PREFILL}" \
  --max-prefill-tokens "${MAX_PREFILL_TOKENS}" \
  --kv-cache-dtype auto \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  --enable-metrics \
  --enable-cache-report \
  --language-model-only \
  --json-model-override-args '{"quantization_config": null}' \
  ${PARALLEL_ARGS[@]+"${PARALLEL_ARGS[@]}"} \
  ${MOE_ARGS[@]+"${MOE_ARGS[@]}"} \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  ${HICACHE_ARGS[@]+"${HICACHE_ARGS[@]}"} \
  ${MAX_TOK_ARGS[@]+"${MAX_TOK_ARGS[@]}"} \
  ${OVL_ARGS[@]+"${OVL_ARGS[@]}"} \
  ${EXTRA_ARGS}
