#!/usr/bin/env bash
# =============================================================================
# sweep_pure_p_16k.sh
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1 W4A8 — 纯P（16K/1, 0%命中, TTFT avg < 2s）自动调优脚本
#
# 目标：在 TTFT(mean) <= 2000ms 且 0% 缓存命中（HIT <= 5%）约束下，最大化 8 卡总输入吞吐 (Input tok/s) / QPS。
#
# 压测口径（与同事 bench_pp_16k.sh 完全对齐）：
#   --dataset-name generated-shared-prefix
#   --gsp-num-groups $N --gsp-prompts-per-group 1
#   --gsp-system-prompt-len 16384 --gsp-question-len 0 --gsp-output-len 1
#   --num-prompts $N --max-concurrency $C --request-rate 1000 --cache-report
#   （每组配置默认关闭 radix cache，首次压测前跑 1 次热身消掉首步 JIT/冷启动尖峰，不产生缓存命中）
#
# 完整留档产物（实时刷新，断 SSH 不丢）：
#   $OUT/report.md                          — 按 Input 吞吐降序的 SLA 排名 + 冠军一键复现命令
#   $OUT/results.csv                        — 机读全量指标表
#   $OUT/server_meta.csv                    — 每组启动耗时 / 显存 / 报错原因
#   $OUT/all_client_outputs.txt             — 所有测试点的【server命令 + client命令 + 原始完整输出】总归档
#   $OUT/client_outputs/<cfg>__C<C>_N<N>.txt   — 单次压测原始完整客户端输出
#   $OUT/client_outputs/<cfg>__C<C>_N<N>.jsonl — 单次压测原始 jsonl
#
# 常用用法：
#   # 1. 干跑检查全部 10 组配置命令（2 秒）
#   DRY_RUN=1 bash _tmp_preflight/sweep_pure_p_16k.sh
#
#   # 2. 后台跑完第一批 10 组基本数据（预计 40~60 分钟，跑完自动释放卡）
#   nohup bash _tmp_preflight/sweep_pure_p_16k.sh > /tmp/sweep_pure_p.log 2>&1 &
#   tail -f /tmp/sweep_pure_p.log
#
#   # 3. 与同事单波口径完全一致（N=C，默认 WAVES=2 测稳态持续吞吐）
#   WAVES=1 nohup bash _tmp_preflight/sweep_pure_p_16k.sh > /tmp/sweep_pure_p_w1.log 2>&1 &
# =============================================================================
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-5684}
VARIANT=${VARIANT:-w4a8}
MODEL_DEFAULT="/home/weights/DeepSeek-V4.1-Flash-1017-${VARIANT}"
if [ -z "${MODEL:-}" ]; then
  if [ -d "$MODEL_DEFAULT" ]; then
    MODEL="$MODEL_DEFAULT"
  elif [ -d "/mnt/paas/weights/$(basename "$MODEL_DEFAULT")" ]; then
    MODEL="/mnt/paas/weights/$(basename "$MODEL_DEFAULT")"
  else
    MODEL="$MODEL_DEFAULT"
  fi
fi

# 纯 P 压测口径
IN_LEN=${IN_LEN:-16384}
OUT_LEN=${OUT_LEN:-1}
if [ -z "${GRAPH_MAX_SEQ:-}" ]; then
  if [ "$IN_LEN" -le 24576 ]; then GRAPH_MAX_SEQ=32768; else GRAPH_MAX_SEQ=81920; fi
fi
REQ_RATE=${REQ_RATE:-1000}
CONC_LIST=${CONC_LIST:-"1 2 3 4 6 8 12"}
MATRIX=${MATRIX:-r2}                         # r2 | r1 | 16k_overnight | 64k_overnight | 16k_cp16 | 64k_cp16
C1_PROMPTS=${C1_PROMPTS:-5}                  # C=1 样本数
WAVES=${WAVES:-2}                            # C>1 默认跑 2 波稳态；设 WAVES=1 即同事单波口径
MAX_PROMPTS=${MAX_PROMPTS:-32}
SEED=${SEED:-42}

# SLA 判据与早停阈值
SLO_STAT=${SLO_STAT:-mean}                   # mean | median | p90
SLO_TTFT_MS=${SLO_TTFT_MS:-2000}             # 纯P硬目标（16K=2000ms, 64K=8000ms）
MAX_HIT_PCT=${MAX_HIT_PCT:-5}                # 严格 0% 命中守卫
C1_GATE_TTFT_MS=${C1_GATE_TTFT_MS:-4500}     # C=1 超此阈值跳过高并发省时
EARLY_STOP_TTFT_MS=${EARLY_STOP_TTFT_MS:-5000}

READY_TIMEOUT=${READY_TIMEOUT:-600}
WARMUP_TIMEOUT=${WARMUP_TIMEOUT:-240}        # 热身卡死最多等 4 分钟，防止过夜脚本挂死
BENCH_TIMEOUT=${BENCH_TIMEOUT:-600}
HB=${HB:-20}
GLOBAL_EXTRA_ENV=${GLOBAL_EXTRA_ENV:-""}
KEEP_LAST_SERVER=${KEEP_LAST_SERVER:-0}
DRY_RUN=${DRY_RUN:-0}
CONFIG_FILTER=${CONFIG_FILTER:-""}
RESUME_FROM=${RESUME_FROM:-""}

OUT=${OUT:-/tmp/sweep_pure_p_16k_$(date +%m%d_%H%M%S)}
CSV="$OUT/results.csv"
META_CSV="$OUT/server_meta.csv"
REPORT="$OUT/report.md"
STAGE="$OUT/stage.txt"
CLIENT_DIR="$OUT/client_outputs"
ALL_CLIENT_OUT="$OUT/all_client_outputs.txt"

# ---------------- 纯P调优矩阵 ----------------
# 注：
#   - DeepSeek-V4.1 config.o_groups=8：非 CP 需 DP>=2 (attn_tp<=8)；DP=1 全16die必须走 Prefill CP Zigzag。
#   - generated-shared-prefix --gsp-system-prompt-len 16384 实际含模板共 ~16760 tok；
#     设 CHUNK=24576/rank 可真正 1 步算完，彻底消除 377-token 尾 chunk（单步省 ~300ms、C=2 消除 2.38s 错峰气泡）。
# 1:NAME | 2:DP_SIZE | 3:CHUNK_PER_RANK | 4:MAX_PREFILL_TOKENS | 5:MEM_FRACTION
# 6:MAX_TOTAL_TOKENS | 7:MOE_BACKEND | 8:EXTRA_ENV | 9:EXTRA_ARGS | 10:HYPOTHESIS
if [ "$MATRIX" = "r1" ]; then
  CONFIG_SPECS=(
    "P01_dp2_tp8_ascend_16k|2|16384|32768|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|非CP最低TTFT锚点：DP=2(attn_tp=8) + ascend_ops(alltoallv) + 16K"
    "P02_dp2_tp8_ascend_8k|2|8192|16384|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|DP=2(attn_tp=8) + ascend_ops + 8192/rank"
    "P04_dp2_tp8_ascend_ovl_16k|2|16384|32768|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640||DP=2(attn_tp=8) + ascend_ops + 开overlap"
    "P05_dp4_tp4_ascend_16k|4|16384|16384|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|DP=4(attn_tp=4) + ascend_ops + 16K"
    "P06_dp4_tp4_ascend_8k|4|8192|8192|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|DP=4 + ascend_ops + 8192/rank"
    "P07_dp4_tp4_deepep_16k|4|16384|16384|0.88|200000|deepep|HCCL_BUFFSIZE=640 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--disable-overlap-schedule|DP=4 + deepep(normal) + 16K"
  )
elif [ "$MATRIX" = "16k_overnight" ]; then
  # 16K/1 (实际~16760 tok) 过夜10组（全部为已验证合法的非CP配置；DSV4.1 A3 win/c2 CP尚未在上游实现）
  CONFIG_SPECS=(
    "A01_dp2_tp8_24k|2|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|16K锚点：DP=2(attn_tp=8)+24K真单步（彻底消除R1 P01的377尾chunk与C=2错峰气泡）"
    "A02_dp2_tp8_24k_ovl|2|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640||DP=2+24K真单步+开overlap调度（无尾chunk下验证多波流水重叠）"
    "A03_dp2_tp8_24k_lb|2|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule --load-balance-method total_tokens|DP=2+24K真单步+total_tokens均衡（高并发防DP偏斜）"
    "A04_dp2_tp8_9k|2|9216|9216|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|DP=2+9216/r干净2步（消除R1 P02的377尾chunk，对照24K单步）"
    "A05_dp2_tp8_24k_shmsync|2|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640 SGLANG_OPT_SCHEDULER_SHM_SYNC=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1|--disable-overlap-schedule|DP=2+24K+SHM同步+计划流重叠（压低调度开销）"
    "A06_dp2_tp8_24k_hosthccl|2|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640 HCCL_OP_EXPANSION_MODE=HOST|--disable-overlap-schedule|DP=2+24K+HCCL HOST模式（对照AIV通信延迟）"
    "A07_dp2_tp8_24k_fusedop|2|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640 ASCEND_OPS_PREFILL=fused_op|--disable-overlap-schedule|探索：DP=2+ascend_ops(prefill=fused_op MegaMoE，每die~2095<=4096)"
    "A08_dp4_tp4_24k_lb|4|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule --load-balance-method total_tokens|DP=4(attn_tp=4)+24K真单步+total_tokens均衡（4组并发高吞吐主力）"
    "A09_dp4_tp4_9k_lb|4|9216|9216|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule --load-balance-method total_tokens|DP=4+9216/r干净2步+total_tokens均衡（消除R1 P06尾chunk，冲高吞吐）"
    "A10_dp8_tp2_24k_lb|8|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule --load-balance-method total_tokens|DP=8(attn_tp=2)+24K真单步+total_tokens均衡（8组极限吞吐对照）"
  )
elif [ "$MATRIX" = "64k_overnight" ]; then
  # 64K/1 (实际~66200 tok, GRAPH_MAX_SEQ=81920, TTFT < 8s) 过夜10组（全部合法非CP配置）
  # 干净步数切分：73728(真1步) / 36864(真2步) / 24576(真3步) / 18432(真4步)，全部避免小尾chunk！
  CONFIG_SPECS=(
    "B01_dp2_tp8_72k|2|73728|73728|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|64K最低TTFT锚点：DP=2(attn_tp=8)+72K真1步（若显存够则单条延迟最低）"
    "B02_dp2_tp8_36k|2|36864|36864|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|64K主力#1：DP=2(attn_tp=8)+36K干净2步（峰值激活减半，防OOM且无尾chunk）"
    "B03_dp2_tp8_36k_ovl_lb|2|36864|36864|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--load-balance-method total_tokens|DP=2+36K干净2步+开overlap+total_tokens均衡"
    "B04_dp2_tp8_24k|2|24576|24576|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|DP=2+24K干净3步（稳健激活显存对照）"
    "B05_dp2_tp8_18k|2|18432|18432|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|DP=2+18K干净4步（最稳显存+细粒度并发）"
    "B06_dp2_tp8_36k_shmsync|2|36864|36864|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640 SGLANG_OPT_SCHEDULER_SHM_SYNC=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1|--disable-overlap-schedule|DP=2+36K+SHM同步+计划流重叠"
    "B07_dp4_tp4_36k_lb|4|36864|36864|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule --load-balance-method total_tokens|64K高并发#1：DP=4(attn_tp=4)+36K干净2步+total_tokens均衡"
    "B08_dp4_tp4_24k_lb|4|24576|24576|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule --load-balance-method total_tokens|64K高并发#2：DP=4+24K干净3步+total_tokens均衡"
    "B09_dp4_tp4_18k_lb|4|18432|18432|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule --load-balance-method total_tokens|64K高并发#3：DP=4+18K干净4步+total_tokens均衡（最稳显存+高并发吞吐）"
    "B10_dp4_tp4_18k_ovl_lb|4|18432|18432|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--load-balance-method total_tokens|DP=4+18K干净4步+开overlap+total_tokens均衡"
  )
elif [ "$MATRIX" = "16k_cp16" ]; then
  # 16K/1 (实际~16752 tok, TTFT < 2s) DP=1 CP=16 Zigzag 冲顶矩阵（4档Chunk × overlap关/开 = 8组）
  # 注：3×16752=50256，用 53248(52K) 可正好无尾 chunk 一步吞 3 条 16K；73728(72K) 一步吞 4 条 16K。
  CONFIG_SPECS=(
    "C16_24k_noovl|1|24576|24576|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16基准(已验749ms@C1/1198ms@C2)：24K单步1条16K，关overlap"
    "C16_24k_ovl|1|24576|24576|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 24K + 开overlap（隐藏多并发步间调度开销）"
    "C16_36k_noovl|1|36864|36864|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16 36K（单步合批2条16K=33.5K，每die仅2304 tok），关overlap"
    "C16_36k_ovl|1|36864|36864|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 36K（单步合批2条16K）+ 开overlap"
    "C16_48k_noovl|1|53248|53248|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16 52K（单步合批3条16K=50.3K无尾chunk，每die 3328 tok），关overlap"
    "C16_48k_ovl|1|53248|53248|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 52K（单步合批3条16K）+ 开overlap"
    "C16_72k_noovl|1|73728|73728|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16 72K（单步合批4条16K=67.0K，每die 4608 tok），关overlap"
    "C16_72k_ovl|1|73728|73728|0.88|240000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 72K（单步合批4条16K）+ 开overlap"
  )
elif [ "$MATRIX" = "64k_cp16" ]; then
  # 64K/1 (实际~66200 tok, TTFT < 8s) DP=1 CP=16 Zigzag 冲顶矩阵（4档Chunk × overlap关/开 = 8组）
  CONFIG_SPECS=(
    "L64_24k_noovl|1|24576|24576|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16基准(已验3078ms@C1)：24K 3步64K，关overlap"
    "L64_24k_ovl|1|24576|24576|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 24K 3步64K + 开overlap"
    "L64_36k_noovl|1|36864|36864|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16 36K干净2步64K（每die 2304 tok），关overlap"
    "L64_36k_ovl|1|36864|36864|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 36K干净2步64K + 开overlap"
    "L64_48k_noovl|1|49152|49152|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16 48K 2步(48K+18K，每die 3072 tok)，关overlap"
    "L64_48k_ovl|1|49152|49152|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 48K 2步 + 开overlap"
    "L64_72k_noovl|1|73728|73728|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|CP16 72K真1-shot 64K（0切块开销，每die 4608 tok），关overlap"
    "L64_72k_ovl|1|73728|73728|0.88|280000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|CP16 72K真1-shot 64K + 开overlap"
  )
else
  CONFIG_SPECS=(
    # ===== 第二轮主力一：修复 Engram CP positions + Zigzag 切片后的 Prefill CP（主攻砸破 TTFT < 2s！）=====
    "R2_P1_dp1_cp16_24k|1|24576|24576|0.88|160000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|全16die算单条16K(每die仅~1047 tok) + 24K真单步无尾chunk（砸破2s头号种子，胜出需过精度）"

    "R2_P2_dp2_cp8_24k|2|24576|24576|0.88|160000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|双DP+CP8(每die~2095 tok) + 24K真单步（2s内高并发吞吐头号种子，胜出需过精度）"

    "R2_P3_dp4_cp4_24k|4|24576|24576|0.88|160000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|四DP+CP4(每die~4190 tok) + 24K真单步（若进2s则4组并发吞吐最高，胜出需过精度）"

    "R2_P4_dp1_cp16_ovl_24k|1|24576|24576|0.88|160000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag|全16die CP16 + 开overlap调度（测多波流水重叠吞吐收益）"

    "R2_P5_dp2_cp8_8k|2|8192|8192|0.88|160000|ascend_ops|HCCL_BUFFSIZE=640|--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule|双DP+CP8 + 8K chunk对照（验证CP下多步chunk是否更利于高并发）"

    # ===== 第二轮主力二：非CP 24K 真单步对照（彻底消除 377-token 尾 chunk 及其 C=2 2.38s 错峰气泡）=====
    "R2_P6_dp2_tp8_24k|2|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|非CP DP=2(attn_tp=8) + 24K真单步（对照R1 P01，消掉377尾chunk看能降多少ms）"

    "R2_P7_dp4_tp4_24k|4|24576|24576|0.88|200000|ascend_ops|HCCL_BUFFSIZE=640|--disable-overlap-schedule|非CP DP=4(attn_tp=4) + 24K真单步（对照R1 P05/P06，消掉377尾chunk看C=2/4吞吐）"
  )
fi

# ---------------- 工具函数 ----------------
stage() { printf '%s | %s\n' "$(date '+%F %T')" "$*" >> "$STAGE" 2>/dev/null || true; }
log()   { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

LAUNCH_PID=""

cleanup_server() {
  if [ -n "${LAUNCH_PID:-}" ]; then
    command -v pkill >/dev/null 2>&1 && pkill -9 -P "$LAUNCH_PID" 2>/dev/null || true
    kill -9 "$LAUNCH_PID" 2>/dev/null || true
    LAUNCH_PID=""
  fi
  if command -v pkill >/dev/null 2>&1; then
    pkill -9 -f "sglang\.launch_server" 2>/dev/null || true
    pkill -9 -f "sglang::" 2>/dev/null || true
  elif command -v pgrep >/dev/null 2>&1; then
    for _p in $(pgrep -f "sglang\.launch_server|sglang::" 2>/dev/null); do
      kill -9 "$_p" 2>/dev/null || true
    done
  fi
}

on_exit() {
  if [ "$DRY_RUN" != "1" ] && [ "$KEEP_LAST_SERVER" != "1" ]; then
    log "清理残留 server 进程..."
    cleanup_server
  fi
}
trap on_exit EXIT INT TERM

ready_probe() {
  python3 - "$HOST" "$PORT" <<'PY'
import http.client, sys
try:
    c = http.client.HTTPConnection(sys.argv[1], int(sys.argv[2]), timeout=5)
    c.request("GET", "/v1/models")
    r = c.getresponse(); r.read()
    print(r.status)
except Exception as e:
    print("ERR:%s" % type(e).__name__)
PY
}

server_is_alive() {
  if [ -n "${LAUNCH_PID:-}" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    return 0
  fi
  pgrep -f "sglang\.launch_server" >/dev/null 2>&1
}

match_filter() {
  local name="$1"
  [ -z "$CONFIG_FILTER" ] && return 0
  local g
  for g in $CONFIG_FILTER; do [ "$g" = "$name" ] && return 0; done
  return 1
}

archive_client_output() {
  local cfg="$1" tag="$2" srv_cmd="$3" cli_cmd="$4" raw_log="$5" jsonl_src="$6" summary="$7"
  local out_txt="$CLIENT_DIR/${cfg}__${tag}.txt"
  {
    echo "================================================================================"
    echo "Config   : ${cfg}  |  Tag: ${tag}  |  Time: $(date '+%F %T')"
    echo "Summary  : ${summary}"
    echo "ServerCmd: ${srv_cmd}"
    echo "ClientCmd: ${cli_cmd}"
    echo "================================================================================"
    echo
    cat "$raw_log" 2>/dev/null || echo "(raw log missing: $raw_log)"
    echo
  } > "$out_txt"

  if [ -n "${jsonl_src:-}" ] && [ -f "$jsonl_src" ]; then
    cp -f "$jsonl_src" "$CLIENT_DIR/${cfg}__${tag}.jsonl" 2>/dev/null || true
  fi

  {
    echo "################################################################################"
    echo "# Config: ${cfg}  |  Tag: ${tag}  |  Time: $(date '+%F %T')"
    echo "# Summary: ${summary}"
    echo "# RawFile: ${out_txt}"
    echo "# ServerCmd:"
    echo "  ${srv_cmd}"
    echo "# ClientCmd:"
    echo "  ${cli_cmd}"
    echo "################################################################################"
    python3 - "$raw_log" <<'PY'
import sys
txt = open(sys.argv[1], errors="replace").read()
marker = "============ Serving Benchmark Result ============"
idx = txt.rfind(marker)
print(txt[idx:].rstrip() if idx != -1 else "\n".join(txt.splitlines()[-60:]))
PY
    echo
    echo
  } >> "$ALL_CLIENT_OUT"
}

render_report() {
  python3 - "$CSV" "$META_CSV" "$REPORT" "$SLO_STAT" "$SLO_TTFT_MS" "$MAX_HIT_PCT" "$ALL_CLIENT_OUT" "$CLIENT_DIR" "$IN_LEN" "$OUT_LEN" <<'PY'
import csv, math, os, sys, time

csv_path, meta_path, report_path, stat, slo_ttft, max_hit, all_cli, cli_dir, in_len, out_len = sys.argv[1:11]
slo_ttft, max_hit, in_len_i = float(slo_ttft), float(max_hit), int(in_len)
in_label = f"{in_len_i // 1024}K" if in_len_i % 1024 == 0 else str(in_len_i)
slo_sec = f"{slo_ttft / 1000.0:g}s"

rows = list(csv.DictReader(open(csv_path, newline=""))) if os.path.exists(csv_path) else []
metas = list(csv.DictReader(open(meta_path, newline=""))) if os.path.exists(meta_path) else []
meta_by_cfg = {m["config"]: m for m in metas}

def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None

passing = [r for r in rows if r.get("sla_pass") == "PASS"]
passing_by_in = sorted(passing, key=lambda r: fnum(r.get("in_tput")) or -1.0, reverse=True)

lines = [
    f"# DeepSeek-V4.1 W4A8 纯P（{in_label}/{out_len}, 0% 命中, TTFT < {slo_sec}）自动调优报告",
    "",
    f"- 生成时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- SLA 口径: `{stat}` TTFT <= `{slo_ttft:.0f} ms` 且 完整性=OK 且 `HIT <= {max_hit:.0f}%`（纯 0% 命中）",
    f"- 已完成测试点: `{len(rows)}` 个，其中 SLA 达标: **`{len(passing)}`** 个",
    f"- 客户端原始输出总归档: `{all_cli}`",
    f"- 单点客户端原始输出目录: `{cli_dir}/`",
    "",
    "## 1. SLA 达标排名（按 Input 吞吐 tok/s 降序）",
    "",
]

if passing_by_in:
    lines.append(f"| 排名 | 配置 | DP | Chunk/r | MoE | 并发 C | N | HIT% | TTFT({stat}) ms | TTFT_p90 ms | **Input TPUT (tok/s)** | **Req/s** | 原始输出文件 |")
    lines.append("|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for idx, r in enumerate(passing_by_in, 1):
        lines.append(
            f"| {idx} | `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['moe']} | {r['conc']} | {r['num_prompts']} | "
            f"{r['hit_pct']} | {r['ttft_slo_ms']} | {r['ttft_p90_ms']} | "
            f"**{r['in_tput']}** | **{r['req_tput']}** | `{r['raw_file']}` |"
        )
    best = passing_by_in[0]
    lines.append("")
    lines.append(f"- **纯P 最高吞吐冠军**: `{best['config']}` @ `C={best['conc']}` → Input **`{best['in_tput']} tok/s`** (`{best['req_tput']} req/s`), TTFT({stat}) **`{best['ttft_slo_ms']} ms`**, HIT `{best['hit_pct']}%`")

    m = meta_by_cfg.get(best["config"])
    if m and m.get("server_cmd"):
        lines += [
            "",
            "### 冠军配置一键复现命令",
            "",
            "```bash",
            f"# 1. 启动纯P Server ({best['config']}):",
            m["server_cmd"],
            "",
            f"# 2. 正式纯P压测 (C={best['conc']}, N={best['num_prompts']}):",
            best.get("client_cmd", ""),
            "```",
        ]
else:
    lines.append(f"> 暂无满足 TTFT <= {slo_ttft:.0f}ms 的测试点；请查看下表按 TTFT 排序最接近 {slo_sec} 的配置。")
    valid = [r for r in rows if fnum(r.get("ttft_slo_ms")) is not None]
    if valid:
        fastest = sorted(valid, key=lambda r: fnum(r.get("ttft_slo_ms")))[0]
        lines.append(f"> 当前最快单点: `{fastest['config']}` @ `C={fastest['conc']}` → TTFT({stat}) **`{fastest['ttft_slo_ms']} ms`**, Input `{fastest['in_tput']} tok/s`")

lines += [
    "",
    "## 2. 全部测试点明细",
    "",
    "| 配置 | DP | Chunk/r | MoE | C | N | HIT% | TTFT_mean | TTFT_med | TTFT_p90 | Input_TPUT | Req/s | E2E_mean | SLA | 备注 | 原始输出 |",
    "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
]
for r in rows:
    lines.append(
        f"| `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['moe']} | {r['conc']} | {r['num_prompts']} | "
        f"{r['hit_pct']} | {r['ttft_mean_ms']} | {r['ttft_med_ms']} | {r['ttft_p90_ms']} | "
        f"{r['in_tput']} | {r['req_tput']} | {r['e2e_mean_ms']} | **{r['sla_pass']}** | {r['note']} | `{r['raw_file']}` |"
    )

lines += [
    "",
    "## 3. 服务端启动与显存元信息",
    "",
    "| 配置 | 状态 | Ready(s) | max_total_tokens | avail_mem(GB) | 假设/说明 |",
    "|---|---|---:|---:|---:|---|",
]
for m in metas:
    lines.append(
        f"| `{m['config']}` | {m['status']} | {m['ready_s']} | "
        f"{m['max_total_tokens']} | {m['avail_gb']} | {m['hypothesis']} |"
    )

open(report_path, "w").write("\n".join(lines) + "\n")
PY
}

# ---------------- 初始化输出目录 ----------------
if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$OUT" "$CLIENT_DIR"
  echo "config,dp,chunk_per_rank,moe,conc,num_prompts,hit_pct,ttft_mean_ms,ttft_med_ms,ttft_p90_ms,e2e_mean_ms,in_tput,tot_tput,req_tput,ttft_slo_ms,complete,sla_pass,note,raw_file,client_cmd" > "$CSV"
  echo "config,status,ready_s,max_total_tokens,avail_gb,hypothesis,server_cmd" > "$META_CSV"
  {
    echo "# DeepSeek-V4.1 W4A8 纯P（16K/1, 0% 命中）客户端原始输出全量归档"
    echo "# 启动时间: $(date '+%F %T')  脚本版本: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo
  } > "$ALL_CLIENT_OUT"
fi

log "============================================================"
log "DeepSeek-V4.1 W4A8 纯P（16K/1, 0% 命中）自动调优启动"
log "  脚本版本 : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "  模型路径 : $MODEL"
log "  压测口径 : IN=${IN_LEN}, OUT=${OUT_LEN}, 0%命中, rate=${REQ_RATE}, CONC=[${CONC_LIST}], WAVES=${WAVES}"
log "  SLA 判据 : ${SLO_STAT} TTFT <= ${SLO_TTFT_MS}ms, HIT <= ${MAX_HIT_PCT}%"
log "  早停阈值 : C1_GATE=${C1_GATE_TTFT_MS}ms | 高并发 TTFT>${EARLY_STOP_TTFT_MS}ms"
log "  输出目录 : $OUT"
log "============================================================"
[ "$DRY_RUN" != "1" ] && stage "pure_p_sweep start pid=$$ in=$IN_LEN out=$OUT_LEN conc=[$CONC_LIST]"

TOTAL_RUN=0
RESUME_REACHED=1
[ -n "$RESUME_FROM" ] && RESUME_REACHED=0

for spec in "${CONFIG_SPECS[@]}"; do
  IFS='|' read -r CFG_NAME DP_SIZE CHUNK_PER_RANK MAX_PREFILL_TOKENS MEM_FRACTION MAX_TOTAL_TOKENS MOE_BACKEND CFG_ENV CFG_ARGS HYPOTHESIS <<< "$spec"
  if [ "$RESUME_REACHED" = "0" ]; then
    [ "$CFG_NAME" = "$RESUME_FROM" ] && RESUME_REACHED=1 || continue
  fi
  match_filter "$CFG_NAME" || continue
  TOTAL_RUN=$((TOTAL_RUN + 1))

  if [ "$CHUNK_PER_RANK" = "-1" ]; then
    CHUNKED_PREFILL="-1"
  else
    CHUNKED_PREFILL=$((CHUNK_PER_RANK * DP_SIZE))
  fi
  FULL_ENV="${CFG_ENV}${GLOBAL_EXTRA_ENV:+ ${GLOBAL_EXTRA_ENV}}"
  SRV_CMD_STR="EXTRA_ENV=\"${FULL_ENV}\" EXTRA_ARGS=\"${CFG_ARGS}\" MOE_BACKEND=${MOE_BACKEND} DP_SIZE=${DP_SIZE} CHUNKED_PREFILL=${CHUNKED_PREFILL} MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS} MEM_FRACTION=${MEM_FRACTION} MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS} GRAPH_MAX_SEQ=${GRAPH_MAX_SEQ} PORT=${PORT} MODEL_PATH=${MODEL} bash _tmp_preflight/run_dsv41_pure_p.sh"

  echo
  log "------------------------------------------------------------"
  log "[$TOTAL_RUN] 配置: $CFG_NAME"
  log "  假设: $HYPOTHESIS"
  log "  参数: DP=$DP_SIZE CHUNK=$CHUNKED_PREFILL(${CHUNK_PER_RANK}/rank) MAX_PREFILL=$MAX_PREFILL_TOKENS MOE=$MOE_BACKEND MEM=$MEM_FRACTION KV=$MAX_TOTAL_TOKENS"
  log "  ENV : $FULL_ENV"
  log "  ARGS: $CFG_ARGS"

  if [ "$DRY_RUN" = "1" ]; then
    echo "  [DRY] server: $SRV_CMD_STR"
    for C in $CONC_LIST; do
      if [ "$C" -eq 1 ]; then NP="$C1_PROMPTS"; else
        NP=$((C * WAVES))
        [ "$NP" -lt "$C" ] && NP="$C"
        [ "$NP" -gt "$MAX_PROMPTS" ] && NP="$MAX_PROMPTS"
      fi
      echo "  [DRY] bench C=$C N=$NP : python3 -m sglang.benchmark.serving --backend sglang --host $HOST --port $PORT --model $MODEL --dataset-name generated-shared-prefix --gsp-num-groups $NP --gsp-prompts-per-group 1 --gsp-system-prompt-len $IN_LEN --gsp-question-len 0 --gsp-output-len $OUT_LEN --num-prompts $NP --max-concurrency $C --request-rate $REQ_RATE --warmup-requests 0 --cache-report"
    done
    continue
  fi

  CFG_DIR="$OUT/$CFG_NAME"
  mkdir -p "$CFG_DIR"
  SLOG="$CFG_DIR/server.log"
  stage "config=$CFG_NAME start dp=$DP_SIZE moe=$MOE_BACKEND chunk=$CHUNK_PER_RANK"

  cleanup_server
  sleep 2

  log "  [1/3] 启动纯P server（日志: $SLOG）..."
  (
    cd "$REPO" && env \
      SKIP_PKILL=1 PORT="$PORT" VARIANT="$VARIANT" MODEL_PATH="$MODEL" \
      DP_SIZE="$DP_SIZE" CHUNKED_PREFILL="$CHUNKED_PREFILL" MAX_PREFILL_TOKENS="$MAX_PREFILL_TOKENS" \
      MEM_FRACTION="$MEM_FRACTION" MAX_TOTAL_TOKENS="$MAX_TOTAL_TOKENS" \
      GRAPH_MAX_SEQ="$GRAPH_MAX_SEQ" \
      MOE_BACKEND="$MOE_BACKEND" EXTRA_ENV="$FULL_ENV" EXTRA_ARGS="$CFG_ARGS" \
      bash "$HERE/run_dsv41_pure_p.sh"
  ) > "$SLOG" 2>&1 &
  LAUNCH_PID=$!
  disown "$LAUNCH_PID" 2>/dev/null || true

  wait_s=0; last_rep=0; RES=""; SRV_OK=0
  while true; do
    RES=$(ready_probe)
    if [ "$RES" = "200" ]; then SRV_OK=1; break; fi
    launch_alive=1; kill -0 "$LAUNCH_PID" 2>/dev/null || launch_alive=0
    if [ "$launch_alive" = "0" ] && ! pgrep -f "sglang\.launch_server" >/dev/null 2>&1; then
      log "  [FAIL] server 进程提前退出（${wait_s}s，探测=${RES}）。日志尾部："
      tail -25 "$SLOG" | sed 's/^/    | /'
      break
    fi
    if [ "$wait_s" -ge "$READY_TIMEOUT" ]; then
      log "  [FAIL] 等待 ready 超时（${READY_TIMEOUT}s，探测=${RES}）。"
      break
    fi
    sleep 5; wait_s=$((wait_s + 5))
    if [ $((wait_s - last_rep)) -ge "$HB" ]; then
      tail_line=$(tr '\r' '\n' < "$SLOG" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-90)
      log "    [${wait_s}s] 等 ready... 探测=${RES}  末行: ${tail_line}"
      last_rep=$wait_s
    fi
  done

  if [ "$SRV_OK" != "1" ]; then
    ERR_REASON=$(grep -oE "sglang serve: error:.*|OutOfMemoryError|ValueError:.*|AssertionError:.*|RuntimeError:.*|EZ1008.*|EL0019.*|EI0019.*" "$SLOG" | tail -1 | tr ',' ';' | cut -c1-120)
    [ -z "$ERR_REASON" ] && ERR_REASON="startup_fail(${RES})"
    python3 - "$META_CSV" "$CFG_NAME" "FAIL:${ERR_REASON}" "$wait_s" "-" "-" "$HYPOTHESIS" "$SRV_CMD_STR" <<'PY'
import csv, sys
csv.writer(open(sys.argv[1], "a", newline="")).writerow(sys.argv[2:])
PY
    stage "config=$CFG_NAME FAIL startup reason=$ERR_REASON"
    cleanup_server; render_report; continue
  fi

  MAX_TOK_LOG=$(grep -oE "max_total_num_tokens=[0-9]+" "$SLOG" | head -1 | cut -d= -f2)
  AVAIL_GB_LOG=$(grep -oE "available_gpu_mem=[0-9.]+" "$SLOG" | head -1 | cut -d= -f2)
  [ -z "$MAX_TOK_LOG" ] && MAX_TOK_LOG="-"
  [ -z "$AVAIL_GB_LOG" ] && AVAIL_GB_LOG="-"
  log "  server ready (${wait_s}s): max_total_num_tokens=${MAX_TOK_LOG}  avail_mem=${AVAIL_GB_LOG}GB"
  stage "config=$CFG_NAME ready ${wait_s}s max_tok=$MAX_TOK_LOG avail=$AVAIL_GB_LOG"

  python3 - "$META_CSV" "$CFG_NAME" "READY" "$wait_s" "$MAX_TOK_LOG" "$AVAIL_GB_LOG" "$HYPOTHESIS" "$SRV_CMD_STR" <<'PY'
import csv, sys
csv.writer(open(sys.argv[1], "a", newline="")).writerow(sys.argv[2:])
PY

  # 2) 轻量热身（消掉首步编译/冷启动尖峰；radix 已关，不留任何缓存）
  WLOG="$CFG_DIR/warmup.log"
  log "  [2/3] 轻量热身（${DP_SIZE} 条 ${IN_LEN}/${OUT_LEN} 消首步抖动，超时=${WARMUP_TIMEOUT}s，radix=OFF 不留缓存）..."
  PYTHONPATH="${REPO}/python:${PYTHONPATH:-}" python3 -m sglang.benchmark.serving \
    --backend sglang --host "$HOST" --port "$PORT" --model "$MODEL" \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups "$DP_SIZE" --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len "$IN_LEN" --gsp-question-len 0 --gsp-output-len "$OUT_LEN" \
    --num-prompts "$DP_SIZE" --max-concurrency "$DP_SIZE" --request-rate "$REQ_RATE" \
    --seed 999 --warmup-requests 0 --cache-report > "$WLOG" 2>&1 &
  WPID=$!; wel=0; W_TIMEOUT=0
  while kill -0 "$WPID" 2>/dev/null; do
    sleep "$HB"; wel=$((wel + HB))
    if ! server_is_alive; then kill -9 "$WPID" 2>/dev/null || true; break; fi
    if [ "$wel" -ge "$WARMUP_TIMEOUT" ]; then kill -9 "$WPID" 2>/dev/null || true; W_TIMEOUT=1; break; fi
  done
  wait "$WPID"; WRC=$?
  if [ "$WRC" -ne 0 ] || [ "$W_TIMEOUT" = "1" ] || ! server_is_alive; then
    W_ERR=$(grep -oE "HCCL_BUFFSIZE.*|Assertion '[^']*' failed.*|OutOfMemoryError|RuntimeError:.*|ValueError:.*|EZ[0-9]+.*|EL[0-9]+.*" "$SLOG" | tail -1 | tr ',' ';' | cut -c1-120)
    [ "$W_TIMEOUT" = "1" ] && [ -z "$W_ERR" ] && W_ERR="warmup_timeout(${WARMUP_TIMEOUT}s)"
    [ -z "$W_ERR" ] && W_ERR="warmup_failed(rc=${WRC})"
    log "  [FAIL] 热身失败: ${W_ERR}"
    archive_client_output "$CFG_NAME" "warmup" "$SRV_CMD_STR" "warmup" "$WLOG" "" "FAIL:$W_ERR"
    python3 - "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "$MOE_BACKEND" "warmup" "$DP_SIZE" "-" "-" "-" "-" "-" "-" "-" "-" "-" "False" "FAIL" "$W_ERR" "${CFG_NAME}__warmup.txt" "warmup" <<'PY'
import csv, sys
csv.writer(open(sys.argv[1], "a", newline="")).writerow(sys.argv[2:])
PY
    cleanup_server; render_report; continue
  fi
  log "  热身完成（${wel}s）"

  # 3) 并发阶梯压测
  log "  [3/3] 开始纯P并发阶梯: CONC_LIST=[${CONC_LIST}]"
  for C in $CONC_LIST; do
    if [ "$C" -eq 1 ]; then
      NP="$C1_PROMPTS"
    else
      NP=$((C * WAVES))
      [ "$NP" -lt "$C" ] && NP="$C"
      [ "$NP" -gt "$MAX_PROMPTS" ] && NP="$MAX_PROMPTS"
    fi
    TAG="C${C}_N${NP}"
    RAW_BASENAME="${CFG_NAME}__${TAG}.txt"
    BLOG="$CFG_DIR/bench_c${C}.log"
    JFILE="$CFG_DIR/bench_c${C}.jsonl"
    CLI_CMD_STR="PYTHONPATH=${REPO}/python python3 -m sglang.benchmark.serving --backend sglang --host ${HOST} --port ${PORT} --model ${MODEL} --dataset-name generated-shared-prefix --gsp-num-groups ${NP} --gsp-prompts-per-group 1 --gsp-system-prompt-len ${IN_LEN} --gsp-question-len 0 --gsp-output-len ${OUT_LEN} --num-prompts ${NP} --max-concurrency ${C} --request-rate ${REQ_RATE} --seed ${SEED} --warmup-requests 0 --cache-report --output-details --output-file ${JFILE}"

    log "    --> [C=${C}, N=${NP}] 压测中..."
    stage "config=$CFG_NAME bench C=$C N=$NP start"

    PYTHONPATH="${REPO}/python:${PYTHONPATH:-}" python3 -m sglang.benchmark.serving \
      --backend sglang --host "$HOST" --port "$PORT" --model "$MODEL" \
      --dataset-name generated-shared-prefix \
      --gsp-num-groups "$NP" --gsp-prompts-per-group 1 \
      --gsp-system-prompt-len "$IN_LEN" --gsp-question-len 0 --gsp-output-len "$OUT_LEN" \
      --num-prompts "$NP" --max-concurrency "$C" --request-rate "$REQ_RATE" \
      --seed "$SEED" --warmup-requests 0 --cache-report \
      --output-details --output-file "$JFILE" > "$BLOG" 2>&1 &
    BPID=$!; bel=0; BTIMEOUT=0
    while kill -0 "$BPID" 2>/dev/null; do
      sleep "$HB"; bel=$((bel + HB))
      last_b=$(tr '\r' '\n' < "$BLOG" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-85)
      log "      [C=${C} ${bel}s] ${last_b:-...}"
      if ! server_is_alive; then kill -9 "$BPID" 2>/dev/null || true; break; fi
      if [ "$bel" -ge "$BENCH_TIMEOUT" ]; then kill -9 "$BPID" 2>/dev/null || true; BTIMEOUT=1; break; fi
    done
    wait "$BPID"; BRC=$?

    SRV_ALIVE_AFTER=1; server_is_alive || SRV_ALIVE_AFTER=0

    STOP_DECISION=$(python3 - "$JFILE" "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "$MOE_BACKEND" "$C" "$NP" \
      "$SLO_STAT" "$SLO_TTFT_MS" "$MAX_HIT_PCT" "$C1_GATE_TTFT_MS" "$EARLY_STOP_TTFT_MS" \
      "$BRC" "$BTIMEOUT" "$SRV_ALIVE_AFTER" "$SLOG" "$RAW_BASENAME" "$CLI_CMD_STR" <<'PY'
import csv, json, math, os, re, sys

(jfile, csv_path, cfg, dp, chunk_r, moe, conc, np_str,
 stat, slo_ttft, max_hit, c1_gate, es_ttft,
 brc, btimeout, srv_alive, slog, raw_file, cli_cmd) = sys.argv[1:20]

conc_i = int(conc)
slo_ttft, max_hit, c1_gate, es_ttft = float(slo_ttft), float(max_hit), float(c1_gate), float(es_ttft)

def fmt(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) and math.isfinite(v) else "-"

row = {
    "config": cfg, "dp": dp, "chunk_per_rank": chunk_r, "moe": moe, "conc": conc, "num_prompts": np_str,
    "hit_pct": "-", "ttft_mean_ms": "-", "ttft_med_ms": "-", "ttft_p90_ms": "-", "e2e_mean_ms": "-",
    "in_tput": "-", "tot_tput": "-", "req_tput": "-", "ttft_slo_ms": "-",
    "complete": "False", "sla_pass": "FAIL", "note": "", "raw_file": raw_file, "client_cmd": cli_cmd
}

stop_reason = ""
if srv_alive != "1":
    err = ""
    if os.path.exists(slog):
        m = re.findall(r"(OutOfMemoryError|RuntimeError:[^\n]{0,80}|EZ1008[^\n]{0,60}|EL0019[^\n]{0,60})", open(slog, errors="replace").read())
        if m: err = m[-1].replace(",", ";")
    row["note"] = f"server_crashed({err or 'unknown'})"
    stop_reason = "STOP:server_crashed"
elif btimeout == "1":
    row["note"] = "bench_timeout"
    stop_reason = "STOP:timeout"
elif not os.path.exists(jfile):
    row["note"] = f"no_jsonl(rc={brc})"
    stop_reason = "STOP:no_jsonl"
else:
    try:
        r = json.loads([l for l in open(jfile) if l.strip()][-1])
        cr = r.get("cache_report") or {}
        hit = cr.get("cache_hit_rate_pct", 0.0)
        ttft_mean, ttft_med, ttft_p90 = r.get("mean_ttft_ms"), r.get("median_ttft_ms"), r.get("p90_ttft_ms")
        e2e_mean = r.get("mean_e2e_latency_ms")
        in_tput = r.get("input_throughput")
        tot_tput = r.get("total_token_throughput")
        req_tput = r.get("request_throughput")
        ttft_slo = r.get(f"{stat}_ttft_ms")

        olens = r.get("output_lens") or []
        errs = [e for e in (r.get("errors") or []) if e]
        completed = r.get("completed", len(olens))
        ok_complete = (completed == int(np_str) and len(errs) == 0 and int(brc) == 0)

        hit_ok = isinstance(hit, (int, float)) and hit <= max_hit
        ttft_ok = isinstance(ttft_slo, (int, float)) and ttft_slo <= slo_ttft
        sla_ok = ok_complete and hit_ok and ttft_ok

        notes = []
        if not ok_complete: notes.append(f"incomplete({completed}/{np_str},rc={brc},err={len(errs)})")
        if not hit_ok: notes.append(f"cache_hit({fmt(hit,1)}%)")
        if isinstance(ttft_slo, (int, float)) and not ttft_ok: notes.append("TTFT_over")

        row.update({
            "hit_pct": fmt(hit, 1),
            "ttft_mean_ms": fmt(ttft_mean, 1), "ttft_med_ms": fmt(ttft_med, 1), "ttft_p90_ms": fmt(ttft_p90, 1),
            "e2e_mean_ms": fmt(e2e_mean, 1),
            "in_tput": fmt(in_tput, 1), "tot_tput": fmt(tot_tput, 1), "req_tput": fmt(req_tput, 3),
            "ttft_slo_ms": fmt(ttft_slo, 1),
            "complete": str(ok_complete), "sla_pass": "PASS" if sla_ok else "FAIL",
            "note": ";".join(notes) if notes else "OK",
        })

        if not ok_complete: stop_reason = "STOP:incomplete"
        elif conc_i == 1 and isinstance(ttft_slo, (int, float)) and ttft_slo > c1_gate:
            stop_reason = f"STOP:c1_ttft({ttft_slo:.0f}>{c1_gate:.0f})"
        elif conc_i > 1 and isinstance(ttft_slo, (int, float)) and ttft_slo > es_ttft:
            stop_reason = f"STOP:ttft_over({ttft_slo:.0f}>{es_ttft:.0f})"
        else:
            stop_reason = "CONTINUE"
    except Exception as e:
        row["note"] = f"parse_err:{type(e).__name__}"
        stop_reason = "STOP:parse_err"

fieldnames = ["config","dp","chunk_per_rank","moe","conc","num_prompts","hit_pct",
              "ttft_mean_ms","ttft_med_ms","ttft_p90_ms","e2e_mean_ms","in_tput","tot_tput","req_tput",
              "ttft_slo_ms","complete","sla_pass","note","raw_file","client_cmd"]
csv.DictWriter(open(csv_path, "a", newline=""), fieldnames=fieldnames).writerow(row)
print(
    f"{stop_reason}|HIT={row['hit_pct']}% TTFT({stat})={row['ttft_slo_ms']}ms "
    f"InTPUT={row['in_tput']}tok/s Req/s={row['req_tput']} SLA={row['sla_pass']} ({row['note']})"
)
PY
)

    DECISION="${STOP_DECISION%%|*}"
    SUMMARY_LINE="${STOP_DECISION#*|}"
    archive_client_output "$CFG_NAME" "$TAG" "$SRV_CMD_STR" "$CLI_CMD_STR" "$BLOG" "$JFILE" "$SUMMARY_LINE"

    log "    <-- C=${C} 完成（${bel}s）: ${SUMMARY_LINE}"
    stage "config=$CFG_NAME bench C=$C end ${bel}s $SUMMARY_LINE"
    render_report

    if [ "$DECISION" != "CONTINUE" ]; then
      log "    [早停] ${DECISION}，切换下一配置。"
      break
    fi
  done

  cleanup_server
  sleep 2
done

echo
if [ "$DRY_RUN" = "1" ]; then
  log "[DRY_RUN] 检查完毕，共列出 ${TOTAL_RUN} 组纯P配置。去掉 DRY_RUN=1 即可在 NPU 机器上运行。"
else
  render_report
  stage "pure_p_sweep complete total_configs=$TOTAL_RUN"
  log "============================================================"
  log "纯P（16K/1, 0% 命中）全部 ${TOTAL_RUN} 组压测完成！"
  log "  可读排名报告 MD   : $REPORT"
  log "  原始汇总 CSV      : $CSV"
  log "  客户端原始总归档  : $ALL_CLIENT_OUT"
  log "  单点原始输出目录  : $CLIENT_DIR"
  log "============================================================"
  echo
  cat "$REPORT"
fi
