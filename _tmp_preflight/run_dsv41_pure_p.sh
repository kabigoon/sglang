#!/bin/bash
# =============================================================================
# run_dsv41_pure_p.sh
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1 W4A8 — 纯P（Pure-Prefill, 16K/1, 0%命中）专用启动脚本
#
# 与纯D/混布脚本的核心区别：
#   1. 彻底关闭 DSpark 投机解码（纯P只出1个token，投机0收益且白占~10GB显存）
#   2. 关闭 Decode/Prefill CUDA/NPU Graph（--disable-decode-cuda-graph --disable-prefill-cuda-graph，启动省~80s且省显存）
#   3. 默认关闭 Radix Cache（--disable-radix-cache，确保严格0%命中且无树维护开销）
#   4. 仅在 DP_SIZE>1 时传 --enable-dp-lm-head，原生支持 DP=1/2/4/8 与 Prefill CP Zigzag
#   5. 默认开启已验证的 A3 加速项：HCCL AIV + NPU 多流 + #1120/#53727 W4A8 融合 GMM
#
# 注意：刻意不设 set -u / set -e（CANN set_env.sh 会引用未定义变量）。
# =============================================================================

VARIANT=${VARIANT:-w4a8}
case "$VARIANT" in
  w4a8) DEFAULT_W=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8 ;;
  w8a8) DEFAULT_W=/home/weights/DeepSeek-V4.1-Flash-1017-w8a8 ;;
  *) echo "VARIANT 只能是 w4a8 或 w8a8"; exit 2 ;;
esac
export MODEL_PATH=${MODEL_PATH:-$DEFAULT_W}
if [ ! -d "$MODEL_PATH" ]; then
  ALT="/mnt/paas/weights/$(basename "$MODEL_PATH")"
  [ -d "$ALT" ] && MODEL_PATH="$ALT"
fi
[ -d "$MODEL_PATH" ] || { echo "权重目录不存在: ${MODEL_PATH}"; exit 2; }

PORT=${PORT:-5684}
TP_SIZE=${TP_SIZE:-16}
DP_SIZE=${DP_SIZE:-4}
CHUNKED_PREFILL=${CHUNKED_PREFILL:-$((16384 * DP_SIZE))}  # 默认每 DP rank 16384（1步算完16K）
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-16384}           # 每 DP rank 单步 token 上限
MEM_FRACTION=${MEM_FRACTION:-0.88}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-200000}              # 纯P 16K/1 不需要超大KV池，留足激活余量
RADIX_OFF=${RADIX_OFF:-1}                                 # 纯P 0% 默认关闭 radix cache
GRAPH_MAX_SEQ=${GRAPH_MAX_SEQ:-32768}                     # 16K/1 场景 32K 足够
MOE_BACKEND=${MOE_BACKEND:-ascend_ops}                    # ascend_ops | none | deepep
ASCEND_OPS_PREFILL=${ASCEND_OPS_PREFILL:-}                # ascend_ops 可选: alltoallv(默认) | allgather
DEEPEP_MODE=${DEEPEP_MODE:-normal}                        # 纯P 下 deepep 用 normal 即可，无需 LL 窗口
EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
ATTN_TP=$((TP_SIZE / DP_SIZE))

# DeepSeek-V4.1 o_groups=8：非 Prefill CP 下 n_local_groups = 8 // attn_tp_size，attn_tp>8 会触发 view([T, 0, -1]) 崩溃
if [ "$ATTN_TP" -gt 8 ] && [[ " $EXTRA_ARGS " != *" --enable-prefill-cp "* ]]; then
  echo "[ERROR] DeepSeek-V4.1 o_groups=8 要求非 CP 模式下 attn_tp<=8 (16 die 下需 DP_SIZE>=2)，当前 TP=${TP_SIZE} DP=${DP_SIZE} -> attn_tp=${ATTN_TP}。"
  echo "        若要用全 16 die 算单条请求，请开启 --enable-prefill-cp --cp-strategy zigzag。"
  exit 2
fi

# DeepSeek-V4.1 W4A8 moe_intermediate_size=2304：MOE_BACKEND=none(TP16) 下 w2 K=2304/16=144，违反 GMM_tiling K%64==0 (EZ0026)
if [ "$VARIANT" = "w4a8" ] && [ "$MOE_BACKEND" = "none" ] && [ "$TP_SIZE" -eq 16 ]; then
  echo "[ERROR] DeepSeek-V4.1 W4A8 在 TP=16 下 MOE_BACKEND=none 会使 w2 K=2304/16=144 (不满足 GMM K%64==0, EZ0026)，请改用 ascend_ops 或 deepep。"
  exit 2
fi

echo "==================== 纯P 启动配置 ===================="
echo "  MODEL_PATH       : $MODEL_PATH"
echo "  PORT             : $PORT"
echo "  TP / DP          : $TP_SIZE / $DP_SIZE  (每组 attn_tp=$ATTN_TP)"
echo "  MOE_BACKEND      : $MOE_BACKEND (ascend_prefill=${ASCEND_OPS_PREFILL:-default}, deepep_mode=$DEEPEP_MODE)"
echo "  CHUNKED_PREFILL  : $CHUNKED_PREFILL (全局) / $([ "$CHUNKED_PREFILL" = "-1" ] && echo "关闭" || echo "$((CHUNKED_PREFILL / DP_SIZE)) 每rank")"
echo "  MAX_PREFILL_TOK  : $MAX_PREFILL_TOKENS (每rank)"
echo "  MEM_FRACTION     : $MEM_FRACTION | MAX_TOTAL_TOKENS=$MAX_TOTAL_TOKENS"
echo "  RADIX_OFF        : $RADIX_OFF (1=关闭) | GRAPH_MAX_SEQ=$GRAPH_MAX_SEQ | SPEC=OFF | GRAPH=OFF"
[ -n "$EXTRA_ENV" ]  && echo "  EXTRA_ENV        : $EXTRA_ENV"
[ -n "$EXTRA_ARGS" ] && echo "  EXTRA_ARGS       : $EXTRA_ARGS"
echo "======================================================"

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

if [ "${SKIP_PKILL:-0}" != "1" ]; then
  pkill -9 -f "sglang\.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
  sleep 2
fi

export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/dsv41-jit-cache}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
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

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1

export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-640}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-32}
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-61000}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo

export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=${DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS:-2048}

export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_DSV4_FP4_EXPERTS=True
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

export SGLANG_DSV4_GRAPH_MAX_SEQ=$GRAPH_MAX_SEQ
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export PYTHONPATH="${REPO_DIR}/python:${PYTHONPATH:-}"

# 调用方 EXTRA_ENV 覆盖以上默认
for kv in $EXTRA_ENV; do export "$kv"; done

PARALLEL_ARGS=(--attn-dp-size "$DP_SIZE")
if [ "$DP_SIZE" -gt 1 ]; then
  PARALLEL_ARGS+=(--enable-dp-lm-head)
fi

MOE_ARGS=(--moe-a2a-backend "$MOE_BACKEND")
if [ "$MOE_BACKEND" = "ascend_ops" ] && [ -n "$ASCEND_OPS_PREFILL" ]; then
  MOE_ARGS+=(--moe-ascend-ops-config "{\"prefill\":\"${ASCEND_OPS_PREFILL}\"}")
elif [ "$MOE_BACKEND" = "deepep" ]; then
  MOE_ARGS+=(--deepep-mode "$DEEPEP_MODE")
fi

RADIX_ARGS=()
[ "$RADIX_OFF" = "1" ] && RADIX_ARGS=(--disable-radix-cache)

MAX_TOK_ARGS=()
[ -n "$MAX_TOTAL_TOKENS" ] && [ "$MAX_TOTAL_TOKENS" != "0" ] && MAX_TOK_ARGS=(--max-total-tokens "$MAX_TOTAL_TOKENS")

python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --page-size 128 \
  --tp-size "${TP_SIZE}" \
  --trust-remote-code \
  --attention-backend dsv4 \
  --device npu \
  --watchdog-timeout 9000 \
  --host 0.0.0.0 --port "${PORT}" \
  --mem-fraction-static "${MEM_FRACTION}" \
  --chunked-prefill-size "${CHUNKED_PREFILL}" \
  --max-prefill-tokens "${MAX_PREFILL_TOKENS}" \
  --kv-cache-dtype auto \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  --language-model-only \
  --json-model-override-args '{"quantization_config": null}' \
  ${PARALLEL_ARGS[@]+"${PARALLEL_ARGS[@]}"} \
  ${MOE_ARGS[@]+"${MOE_ARGS[@]}"} \
  ${RADIX_ARGS[@]+"${RADIX_ARGS[@]}"} \
  ${MAX_TOK_ARGS[@]+"${MAX_TOK_ARGS[@]}"} \
  ${EXTRA_ARGS}
