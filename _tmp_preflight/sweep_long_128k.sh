#!/usr/bin/env bash
# =============================================================================
# sweep_long_128k.sh
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1 W4A8 — 长时间全维度自动调优脚本
#
# 基于最新环境（已合入 SLI 修复 + sgl-kernel-npu#1120 + sglang#53727 W4A8 融合 GMM + HDK 26.1.1），
# 在 TTFT <= 30s & TPOT <= 50ms 约束下，系统性扫 17 组正交配置 × 细粒度并发阶梯（1 2 3 4 6 8 12 16）。
#
# 完整记录产物（每跑完 1 个点就实时落盘，断 SSH / Ctrl-C 不丢任何数据）：
#   $OUT/report.md                          — 实时排名报告 + 冠军一键复现命令
#   $OUT/results.csv                        — 机器可读全量汇总表
#   $OUT/server_meta.csv                    — 每组配置启动耗时 / 显存 / 失败原因
#   $OUT/all_client_outputs.txt             — 所有测试点的【server命令 + client命令 + 原始完整输出】总归档
#   $OUT/client_outputs/<cfg>__C<C>_N<N>.txt   — 单次压测完整原始客户端输出（含 Serving Benchmark Result）
#   $OUT/client_outputs/<cfg>__C<C>_N<N>.jsonl — 单次压测原始 jsonl 数据
#   $OUT/client_outputs/<cfg>__warmup.txt      — 预热原始客户端输出
#   $OUT/<cfg>/server.log                   — 服务端完整日志
#   $OUT/stage.txt                          — 全程阶段轨迹
#
# 常用用法：
#   # 1. 干跑检查全部 17 组命令（2 秒，不起服务）
#   DRY_RUN=1 bash _tmp_preflight/sweep_long_128k.sh
#
#   # 2. 长时间无人值守全量跑（预计 4~7 小时，自动早停无效档，跑完自动释放 NPU）
#   nohup bash _tmp_preflight/sweep_long_128k.sh > /tmp/sweep_long_128k.log 2>&1 &
#   tail -f /tmp/sweep_long_128k.log
#
#   # 3. 断点续跑（从指定配置名开始往后跑）
#   RESUME_FROM="L08_cp4_none_4k" nohup bash _tmp_preflight/sweep_long_128k.sh > /tmp/sweep_resume.log 2>&1 &
#
#   # 4. 按需只跑指定几组
#   CONFIG_FILTER="L01_dp4_fused_aiv_base L06_dp4_chunk8k_int8 L08_cp4_none_4k" \
#     nohup bash _tmp_preflight/sweep_long_128k.sh > /tmp/sweep_pick.log 2>&1 &
# =============================================================================
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

# ---------------- 全局可覆盖参数 ----------------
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

# 压测口径（与 128K/1K 50% cache 口径完全一致）
CACHE_PCT=${CACHE_PCT:-50}
WARMUP_IN_LEN=${WARMUP_IN_LEN:-63125}           # 只预热共享前缀（OUT_LEN=1, CACHE_PCT=100）
WARMUP_MODE=${WARMUP_MODE:-auto}                # auto | serial | parallel
CONC_LIST=${CONC_LIST:-"1 2 3 4 6 8 12 16"}     # 细粒度并发阶梯
C1_PROMPTS=${C1_PROMPTS:-3}                     # C=1 请求数
WAVES=${WAVES:-2}                               # C>1 时每档跑几波稳态请求
MAX_PROMPTS=${MAX_PROMPTS:-32}                  # 单档最大请求数上限

# SLA 判据与早停阈值
SLO_STAT=${SLO_STAT:-mean}                      # mean | median | p90 | p95 | p99
SLO_TTFT_MS=${SLO_TTFT_MS:-30000}               # 30s
SLO_TPOT_MS=${SLO_TPOT_MS:-50}                  # 50ms
MIN_HIT_PCT=${MIN_HIT_PCT:-40}                  # 前缀命中率下限
C1_GATE_TTFT_MS=${C1_GATE_TTFT_MS:-33000}       # C=1 超过 33s 则跳过高并发
EARLY_STOP_TTFT_MS=${EARLY_STOP_TTFT_MS:-35000} # 高并发超过 35s 早停（给临界点留观察空间）
EARLY_STOP_TPOT_MS=${EARLY_STOP_TPOT_MS:-58}    # 高并发 TPOT 超过 58ms 早停

# 运维参数
READY_TIMEOUT=${READY_TIMEOUT:-900}             # server 启动超时（秒）
BENCH_TIMEOUT=${BENCH_TIMEOUT:-2400}            # 单档压测超时（秒）
HB=${HB:-30}                                    # 心跳间隔（秒）
BASE_HCCL_EXPANSION=${BASE_HCCL_EXPANSION:-AIV} # HDK 26.1.1 默认开 AIV
ENABLE_FUSED_GMM=${ENABLE_FUSED_GMM:-1}         # 默认全量开启 #1120+#53727 W4A8 融合 GMM
GLOBAL_EXTRA_ENV=${GLOBAL_EXTRA_ENV:-""}        # 额外追加到所有配置的环境变量
KEEP_LAST_SERVER=${KEEP_LAST_SERVER:-0}         # 0=跑完自动停 server 释放卡
DRY_RUN=${DRY_RUN:-0}
CONFIG_FILTER=${CONFIG_FILTER:-""}              # 空格分隔指定配置名
RESUME_FROM=${RESUME_FROM:-""}                  # 从该配置名开始（含）往后跑

OUT=${OUT:-/tmp/sweep_long_128k_$(date +%m%d_%H%M%S)}
CSV="$OUT/results.csv"
META_CSV="$OUT/server_meta.csv"
REPORT="$OUT/report.md"
STAGE="$OUT/stage.txt"
CLIENT_DIR="$OUT/client_outputs"
ALL_CLIENT_OUT="$OUT/all_client_outputs.txt"

# ---------------- 17 组长跑全维度候选矩阵 ----------------
# 字段（| 分隔，共 10 列）：
#   1:NAME | 2:DP_SIZE | 3:CHUNK_PER_RANK | 4:MAX_PREFILL_TOKENS | 5:MEM_FRACTION
#   6:DECODE_BS | 7:USE_OVERLAP(1/0) | 8:EXTRA_ENV | 9:EXTRA_ARGS | 10:HYPOTHESIS
CONFIG_SPECS=(
  # ===== 维度一：DP=4 + DeepEP 融合 GMM 逐项消融与 chunk 调优 =====
  "L01_dp4_fused_aiv_base|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|锚点：融合GMM + AIV + KV480K + maxBs=32保18ms TPOT + max_prefill=4096"

  "L02_dp4_fused_ms|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|单变量消融：在L01上加 SGLANG_NPU_USE_MULTI_STREAM=1（indexer+MoE多流重叠）"

  "L03_dp4_fused_int8|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} DEEP_NORMAL_MODE_USE_INT8_QUANT=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|单变量消融：在L01上加 DEEP_NORMAL_MODE_USE_INT8_QUANT=1（prefill A2A通信减半）"

  "L04_dp4_fused_full_opt|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|全套NPU加速：融合GMM + AIV + 多流 + INT8 dispatch + mirrorless去D2H同步"

  "L05_dp4_chunk6k_int8|4|6144|6144|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 440000|中chunk 6144/rank（16步→11步）+ per_round=1024防945MB报错"

  "L06_dp4_chunk8k_int8|4|8192|8192|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 400000|大chunk 8192/rank（16步减半到8步）砍固定chunk开销 + per_round=1024"

  "L07_dp4_chunk8k_maxbs64|4|8192|8192|0.88|1 2 4 6 8 12|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 520000|大chunk + maxBs=64 + BS12 + KV520K：利用18ms TPOT余量冲高并发C=8..16"

  # ===== 维度二：Prefill CP Zigzag（绕开 deep_ep.cpp:869，专砍 24.8s 固定开销） =====
  "L08_cp4_none_4k|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend none --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 480000|CP主力1：DP=4 + zigzag CP(attn_cp=4) + none，4 die序列并行压TTFT(胜出需过GSM8K)"

  "L09_cp4_none_8k|4|8192|8192|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend none --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 440000|CP主力2：DP=4 + zigzag CP(attn_cp=4) + 8192/rank(每die 2048，8步完成)(胜出需过GSM8K)"

  "L10_cp4_ascend_ops_4k|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 480000|CP+EP16组合：zigzag CP(4)压TTFT + ascend_ops原生EP16保高并发TPOT(胜出需过GSM8K)"

  "L11_cp8_none_8k|2|8192|8192|0.88|1 2 4 6 8 12|0|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend none --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 560000|极限CP：DP=2 + zigzag CP(attn_cp=8) + 8192/rank(每die 1024) + KV560K(胜出需过GSM8K)"

  "L12_cp8_ascend_ops_8k|2|8192|8192|0.88|1 2 4 6 8 12|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 560000|极限CP+原生EP16：DP=2 + zigzag CP(8) + ascend_ops + KV560K(胜出需过GSM8K)"

  # ===== 维度三：DP=8 高并行拓扑 & MoE 后端对照 =====
  "L13_dp8_deepep_int8_4k|8|4096|4096|0.88|1 2 4 6|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 400000|DP=8 DeepEP修复版（per_round=1024+INT8避开945MB报错）：8组独立DP，C=8零同组排队"

  "L14_dp8_ascend_ops_4k|8|4096|4096|0.88|1 2 4 6|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --max-total-tokens 440000|DP=8 + ascend_ops原生AllToAllV+MC2，无945MB限制"

  "L15_dp8_none_4k|8|4096|4096|0.88|1 2 4 6|0|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend none --max-total-tokens 520000|DP=8 + 关EP(TP16 allreduce) + 520K大池对照"

  # ===== 维度四：调度与算子融合补充探索 =====
  "L16_dp4_tpot_guard|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --load-balance-method total_tokens --prefill-decode-interval 2 --prefill-decode-interval-min-bs 1 --max-total-tokens 480000|高并发TPOT防饿死：token均衡路由 + 每chunk插2轮DSpark decode稳ITL"

  "L17_dp4_fuse_wqa_wkv|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 SGLANG_OPT_FUSE_WQA_WKV=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|实验项：打开 SGLANG_OPT_FUSE_WQA_WKV=1（合并Q/KV投影GEMM；胜出需过GSM8K）"
)

# ---------------- 工具函数 ----------------
stage() {
  printf '%s | %s\n' "$(date '+%F %T')" "$*" >> "$STAGE" 2>/dev/null || true
}

log() {
  printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

LAUNCH_PID=""

cleanup_server() {
  if [ -n "${LAUNCH_PID:-}" ]; then
    if command -v pkill >/dev/null 2>&1; then
      pkill -9 -P "$LAUNCH_PID" 2>/dev/null || true
    fi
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
host, port = sys.argv[1], int(sys.argv[2])
try:
    c = http.client.HTTPConnection(host, port, timeout=5)
    c.request("GET", "/v1/models")
    r = c.getresponse()
    r.read()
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
  if [ -z "$CONFIG_FILTER" ]; then
    return 0
  fi
  local g
  for g in $CONFIG_FILTER; do
    if [ "$g" = "$name" ]; then
      return 0
    fi
  done
  return 1
}

# 将单次客户端完整原始输出归档到 client_outputs/ 并追加到 all_client_outputs.txt
archive_client_output() {
  local cfg="$1"
  local tag="$2"
  local srv_cmd="$3"
  local cli_cmd="$4"
  local raw_log="$5"
  local summary="$6"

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

  # 如果有对应 jsonl，一并拷进 client_outputs/ 方便留档
  local jpath
  jpath=$(grep -oE "结果文件:[[:space:]]*[^[:space:]]+\.jsonl" "$raw_log" 2>/dev/null | tail -1 | awk '{print $2}')
  if [ -n "${jpath:-}" ] && [ -f "$jpath" ]; then
    cp -f "$jpath" "$CLIENT_DIR/${cfg}__${tag}.jsonl" 2>/dev/null || true
  fi

  # 追加一份精炼且保留完整 Serving Benchmark Result 原文的总归档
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
    # 提取 Serving Benchmark Result 到文件末尾（包含 SLO 判定与回传块）；若不存在则输出末尾 80 行
    python3 - "$raw_log" <<'PY'
import sys
txt = open(sys.argv[1], errors="replace").read()
marker = "============ Serving Benchmark Result ============"
idx = txt.rfind(marker)
if idx != -1:
    print(txt[idx:].rstrip())
else:
    lines = txt.splitlines()
    print("\n".join(lines[-80:]))
PY
    echo
    echo
  } >> "$ALL_CLIENT_OUT"
}

render_report() {
  python3 - "$CSV" "$META_CSV" "$REPORT" "$SLO_STAT" "$SLO_TTFT_MS" "$SLO_TPOT_MS" "$MIN_HIT_PCT" "$ALL_CLIENT_OUT" "$CLIENT_DIR" <<'PY'
import csv, math, os, sys, time

csv_path, meta_path, report_path, stat, slo_ttft, slo_tpot, min_hit, all_cli, cli_dir = sys.argv[1:10]
slo_ttft, slo_tpot, min_hit = float(slo_ttft), float(slo_tpot), float(min_hit)

rows = []
if os.path.exists(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

metas = []
meta_by_cfg = {}
if os.path.exists(meta_path):
    with open(meta_path, newline="") as f:
        metas = list(csv.DictReader(f))
        for m in metas:
            meta_by_cfg[m["config"]] = m

def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None

passing = [r for r in rows if r.get("sla_pass") == "PASS"]
passing_by_out = sorted(passing, key=lambda r: fnum(r.get("out_tput")) or -1.0, reverse=True)
passing_by_tot = sorted(passing, key=lambda r: fnum(r.get("tot_tput")) or -1.0, reverse=True)

lines = []
lines.append("# DeepSeek-V4.1 W4A8 128K/1K (50% cache) 长时间全维度调优报告")
lines.append("")
lines.append(f"- 生成时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
lines.append(f"- SLA 口径: `{stat}` TTFT <= `{slo_ttft:.0f} ms` 且 TPOT <= `{slo_tpot:.0f} ms` 且 完整性=OK 且 HIT >= `{min_hit:.0f}%`")
lines.append(f"- 已完成测试点: `{len(rows)}` 个，其中 SLA 达标: **`{len(passing)}`** 个")
lines.append(f"- 客户端原始输出总归档: `{all_cli}`")
lines.append(f"- 单点客户端原始输出目录: `{cli_dir}/`")
lines.append("")

lines.append("## 1. SLA 达标配置排名（按 Output 吞吐降序）")
lines.append("")
if passing_by_out:
    lines.append(f"| 排名 | 配置 | DP | Chunk/r | 并发 C | HIT% | TTFT({stat}) ms | TPOT({stat}) ms | Max ITL ms | **Out TPUT (tok/s)** | **Tot TPUT (tok/s)** | Req/s | 原始输出文件 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for idx, r in enumerate(passing_by_out, 1):
        lines.append(
            f"| {idx} | `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['conc']} | "
            f"{r['hit_pct']} | {r['ttft_slo_ms']} | {r['tpot_slo_ms']} | {r['max_itl_ms']} | "
            f"**{r['out_tput']}** | **{r['tot_tput']}** | {r['req_tput']} | `{r['raw_file']}` |"
        )
    best_out = passing_by_out[0]
    best_tot = passing_by_tot[0]
    lines.append("")
    lines.append(f"- **最高 Output 吞吐**: `{best_out['config']}` @ `C={best_out['conc']}` → Output **`{best_out['out_tput']} tok/s`**, Total `{best_out['tot_tput']} tok/s`, TTFT({stat}) `{best_out['ttft_slo_ms']} ms`, TPOT({stat}) `{best_out['tpot_slo_ms']} ms`")
    if best_tot["config"] != best_out["config"] or best_tot["conc"] != best_out["conc"]:
        lines.append(f"- **最高 Total 吞吐**: `{best_tot['config']}` @ `C={best_tot['conc']}` → Total **`{best_tot['tot_tput']} tok/s`**, Output `{best_tot['out_tput']} tok/s`, TTFT({stat}) `{best_tot['ttft_slo_ms']} ms`, TPOT({stat}) `{best_tot['tpot_slo_ms']} ms`")

    m = meta_by_cfg.get(best_out["config"])
    if m and m.get("server_cmd"):
        lines.append("")
        lines.append("### 冠军配置一键复现命令")
        lines.append("")
        lines.append("```bash")
        lines.append(f"# Server ({best_out['config']}):")
        lines.append(m["server_cmd"])
        lines.append("")
        lines.append(f"# Client (C={best_out['conc']}, N={best_out['num_prompts']}):")
        lines.append(best_out.get("client_cmd", ""))
        lines.append("```")
else:
    lines.append("> 暂无同时满足 TTFT <= 30s 且 TPOT <= 50ms 的测试点；请查看下表找最接近 SLA 的配置。")

lines.append("")
lines.append("## 2. 全部测试点明细")
lines.append("")
lines.append("| 配置 | DP | Chunk/r | C | N | HIT% | TTFT_mean | TTFT_med | TTFT_p90 | TPOT_mean | TPOT_p90 | Max_ITL | Out_TPUT | Tot_TPUT | SLA | 备注 | 原始输出 |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
for r in rows:
    lines.append(
        f"| `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['conc']} | {r['num_prompts']} | "
        f"{r['hit_pct']} | {r['ttft_mean_ms']} | {r['ttft_med_ms']} | {r['ttft_p90_ms']} | "
        f"{r['tpot_mean_ms']} | {r['tpot_p90_ms']} | {r['max_itl_ms']} | "
        f"{r['out_tput']} | {r['tot_tput']} | **{r['sla_pass']}** | {r['note']} | `{r['raw_file']}` |"
    )

lines.append("")
lines.append("## 3. 服务端启动与显存元信息")
lines.append("")
lines.append("| 配置 | 状态 | Ready(s) | max_total_tokens | avail_mem(GB) | capture_bs | 假设/说明 |")
lines.append("|---|---|---:|---:|---:|---|---|")
for m in metas:
    lines.append(
        f"| `{m['config']}` | {m['status']} | {m['ready_s']} | "
        f"{m['max_total_tokens']} | {m['avail_gb']} | `{m['capture_bs']}` | {m['hypothesis']} |"
    )

with open(report_path, "w") as f:
    f.write("\n".join(lines) + "\n")
PY
}

# ---------------- 初始化输出目录 ----------------
if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$OUT" "$CLIENT_DIR"
  echo "config,dp,chunk_per_rank,conc,num_prompts,hit_pct,ttft_mean_ms,ttft_med_ms,ttft_p90_ms,tpot_mean_ms,tpot_p90_ms,max_itl_ms,out_tput,in_tput,tot_tput,req_tput,ttft_slo_ms,tpot_slo_ms,complete,sla_pass,note,raw_file,client_cmd" > "$CSV"
  echo "config,status,ready_s,max_total_tokens,avail_gb,capture_bs,hypothesis,server_cmd" > "$META_CSV"
  {
    echo "# DeepSeek-V4.1 W4A8 128K/1K (50% cache) 客户端原始输出全量归档"
    echo "# 生成启动时间: $(date '+%F %T')"
    echo "# 脚本版本: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo
  } > "$ALL_CLIENT_OUT"
fi

log "============================================================"
log "DeepSeek-V4.1 W4A8 128K/1K 50%缓存 长时间全维度调优启动"
log "  脚本版本   : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "  模型路径   : $MODEL"
log "  融合 GMM   : ENABLE_FUSED_GMM=${ENABLE_FUSED_GMM} | BASE_HCCL_EXPANSION=${BASE_HCCL_EXPANSION}"
log "  并发阶梯   : $CONC_LIST  (C=1 跑 ${C1_PROMPTS} 条; C>1 跑 min(max(C*${WAVES}, DP), ${MAX_PROMPTS}) 条)"
log "  SLA 判据   : ${SLO_STAT} TTFT <= ${SLO_TTFT_MS}ms, TPOT <= ${SLO_TPOT_MS}ms, HIT >= ${MIN_HIT_PCT}%"
log "  早停阈值   : C1_GATE=${C1_GATE_TTFT_MS}ms | 高并发 TTFT>${EARLY_STOP_TTFT_MS}ms 或 TPOT>${EARLY_STOP_TPOT_MS}ms"
log "  配置过滤   : ${CONFIG_FILTER:-<全部 ${#CONFIG_SPECS[@]} 组>}  RESUME_FROM=${RESUME_FROM:-<无>}"
log "  输出目录   : $OUT"
log "  原始归档   : $ALL_CLIENT_OUT"
log "============================================================"
[ "$DRY_RUN" != "1" ] && stage "long_sweep start pid=$$ model=$MODEL conc=[$CONC_LIST] fused_gmm=$ENABLE_FUSED_GMM"

# ---------------- 主循环 ----------------
TOTAL_RUN=0
RESUME_REACHED=1
[ -n "$RESUME_FROM" ] && RESUME_REACHED=0

for spec in "${CONFIG_SPECS[@]}"; do
  IFS='|' read -r CFG_NAME DP_SIZE CHUNK_PER_RANK MAX_PREFILL_TOKENS MEM_FRACTION DECODE_BS USE_OVERLAP CFG_ENV CFG_ARGS HYPOTHESIS <<< "$spec"

  if [ "$RESUME_REACHED" = "0" ]; then
    if [ "$CFG_NAME" = "$RESUME_FROM" ]; then
      RESUME_REACHED=1
    else
      continue
    fi
  fi
  if ! match_filter "$CFG_NAME"; then
    continue
  fi
  TOTAL_RUN=$((TOTAL_RUN + 1))

  CHUNKED_PREFILL=$((CHUNK_PER_RANK * DP_SIZE))
  FUSED_ENV=""
  [ "$ENABLE_FUSED_GMM" = "1" ] && FUSED_ENV="SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1"
  FULL_ENV="HCCL_IF_BASE_PORT=61000 SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0 ${CFG_ENV}${FUSED_ENV:+ ${FUSED_ENV}}${GLOBAL_EXTRA_ENV:+ ${GLOBAL_EXTRA_ENV}}"
  FULL_ARGS="$CFG_ARGS"
  [ "$USE_OVERLAP" = "0" ] && FULL_ARGS="${FULL_ARGS} --disable-overlap-schedule"

  CFG_WARMUP_MODE="$WARMUP_MODE"
  if [ "$CFG_WARMUP_MODE" = "auto" ]; then
    if echo "$FULL_ARGS" | grep -q "load-balance-method"; then
      CFG_WARMUP_MODE="parallel"
    else
      CFG_WARMUP_MODE="serial"
    fi
  fi

  SRV_CMD_STR="EXTRA_ENV=\"${FULL_ENV}\" EXTRA_ARGS=\"${FULL_ARGS}\" MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS} DP_SIZE=${DP_SIZE} CHUNKED_PREFILL=${CHUNKED_PREFILL} MEM_FRACTION=${MEM_FRACTION} DECODE_GRAPH=1 DECODE_BS=\"${DECODE_BS}\" PORT=${PORT} MODEL_PATH=${MODEL} bash _tmp_preflight/run_dsv41_w4a8.sh"

  echo
  log "------------------------------------------------------------"
  log "[$TOTAL_RUN] 配置: $CFG_NAME"
  log "  假设: $HYPOTHESIS"
  log "  参数: DP=$DP_SIZE CHUNK=$CHUNKED_PREFILL(${CHUNK_PER_RANK}/rank) MAX_PREFILL=$MAX_PREFILL_TOKENS MEM=$MEM_FRACTION DECODE_BS=[$DECODE_BS]"
  log "  ENV : $FULL_ENV"
  log "  ARGS: $FULL_ARGS"

  if [ "$DRY_RUN" = "1" ]; then
    echo "  [DRY] server: $SRV_CMD_STR"
    if [ "$CFG_WARMUP_MODE" = "parallel" ]; then
      echo "  [DRY] warmup (parallel): WARMUP=0 NUM_PROMPTS=$DP_SIZE CONCURRENCY=$DP_SIZE DP_SIZE=$DP_SIZE CACHE_PCT=100 IN_LEN=$WARMUP_IN_LEN OUT_LEN=1 SKIP_FLUSH=1 MODEL=$MODEL bash _tmp_preflight/bench_128k_1k.sh"
    else
      echo "  [DRY] warmup (serial)  : WARMUP=$DP_SIZE NUM_PROMPTS=1 CONCURRENCY=1 DP_SIZE=$DP_SIZE CACHE_PCT=100 IN_LEN=$WARMUP_IN_LEN OUT_LEN=1 SKIP_FLUSH=1 MODEL=$MODEL bash _tmp_preflight/bench_128k_1k.sh"
    fi
    for C in $CONC_LIST; do
      if [ "$C" -eq 1 ]; then NP="$C1_PROMPTS"; else
        NP=$((C * WAVES))
        [ "$NP" -lt "$DP_SIZE" ] && NP="$DP_SIZE"
        [ "$NP" -gt "$MAX_PROMPTS" ] && NP="$MAX_PROMPTS"
      fi
      echo "  [DRY] bench C=$C N=$NP : WARMUP=0 NUM_PROMPTS=$NP CONCURRENCY=$C DP_SIZE=$DP_SIZE CACHE_PCT=$CACHE_PCT SKIP_FLUSH=1 MODEL=$MODEL SLO_STAT=$SLO_STAT bash _tmp_preflight/bench_128k_1k.sh"
    done
    continue
  fi

  CFG_DIR="$OUT/$CFG_NAME"
  mkdir -p "$CFG_DIR"
  SLOG="$CFG_DIR/server.log"
  stage "config=$CFG_NAME start dp=$DP_SIZE chunk=$CHUNK_PER_RANK"

  # 1) 停旧 server 并启动新 server
  cleanup_server
  sleep 3

  log "  [1/3] 启动 server（日志: $SLOG）..."
  (
    cd "$REPO" && env \
      SKIP_PKILL=1 \
      PORT="$PORT" \
      VARIANT="$VARIANT" \
      MODEL_PATH="$MODEL" \
      DP_SIZE="$DP_SIZE" \
      CHUNKED_PREFILL="$CHUNKED_PREFILL" \
      MAX_PREFILL_TOKENS="$MAX_PREFILL_TOKENS" \
      MEM_FRACTION="$MEM_FRACTION" \
      DECODE_GRAPH=1 \
      DECODE_BS="$DECODE_BS" \
      EXTRA_ENV="$FULL_ENV" \
      EXTRA_ARGS="$FULL_ARGS" \
      bash "$HERE/run_dsv41_w4a8.sh"
  ) > "$SLOG" 2>&1 &
  LAUNCH_PID=$!
  disown "$LAUNCH_PID" 2>/dev/null || true

  wait_s=0
  last_rep=0
  RES=""
  SRV_OK=0
  while true; do
    RES=$(ready_probe)
    if [ "$RES" = "200" ]; then
      SRV_OK=1
      break
    fi
    launch_alive=1
    kill -0 "$LAUNCH_PID" 2>/dev/null || launch_alive=0
    if [ "$launch_alive" = "0" ] && ! pgrep -f "sglang\.launch_server" >/dev/null 2>&1; then
      log "  [FAIL] server 进程提前退出（${wait_s}s，探测=${RES}）。日志尾部："
      tail -25 "$SLOG" | sed 's/^/    | /'
      SRV_OK=0
      break
    fi
    if [ "$wait_s" -ge "$READY_TIMEOUT" ]; then
      log "  [FAIL] 等待 ready 超时（${READY_TIMEOUT}s，探测=${RES}）。日志尾部："
      tail -20 "$SLOG" | sed 's/^/    | /'
      SRV_OK=0
      break
    fi
    sleep 5
    wait_s=$((wait_s + 5))
    if [ $((wait_s - last_rep)) -ge "$HB" ]; then
      tail_line=$(tr '\r' '\n' < "$SLOG" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-90)
      log "    [${wait_s}s] 等 ready... 探测=${RES}  末行: ${tail_line}"
      last_rep=$wait_s
    fi
  done

  if [ "$SRV_OK" != "1" ]; then
    ERR_REASON=$(grep -oE "OutOfMemoryError|ValueError:.*|AssertionError:.*|RuntimeError:.*|EZ1008.*|EL0019.*|EI0019.*" "$SLOG" | tail -1 | tr ',' ';' | cut -c1-120)
    [ -z "$ERR_REASON" ] && ERR_REASON="startup_fail(${RES})"
    python3 - "$META_CSV" "$CFG_NAME" "FAIL:${ERR_REASON}" "$wait_s" "-" "-" "-" "$HYPOTHESIS" "$SRV_CMD_STR" <<'PY'
import csv, sys
with open(sys.argv[1], "a", newline="") as f:
    csv.writer(f).writerow(sys.argv[2:])
PY
    stage "config=$CFG_NAME FAIL startup reason=$ERR_REASON"
    cleanup_server
    render_report
    continue
  fi

  MAX_TOK_LOG=$(grep -oE "max_total_num_tokens=[0-9]+" "$SLOG" | head -1 | cut -d= -f2)
  AVAIL_GB_LOG=$(grep -oE "available_gpu_mem=[0-9.]+" "$SLOG" | head -1 | cut -d= -f2)
  CAPTURE_BS_LOG=$(grep -oE "capture_bs=\[[^]]*\]" "$SLOG" | head -1 | cut -d= -f2)
  [ -z "$MAX_TOK_LOG" ] && MAX_TOK_LOG="-"
  [ -z "$AVAIL_GB_LOG" ] && AVAIL_GB_LOG="-"
  [ -z "$CAPTURE_BS_LOG" ] && CAPTURE_BS_LOG="-"
  log "  server ready (${wait_s}s): max_total_num_tokens=${MAX_TOK_LOG}  avail_mem=${AVAIL_GB_LOG}GB  capture_bs=${CAPTURE_BS_LOG}"
  stage "config=$CFG_NAME ready ${wait_s}s max_tok=$MAX_TOK_LOG avail=$AVAIL_GB_LOG"

  python3 - "$META_CSV" "$CFG_NAME" "READY" "$wait_s" "$MAX_TOK_LOG" "$AVAIL_GB_LOG" "$CAPTURE_BS_LOG" "$HYPOTHESIS" "$SRV_CMD_STR" <<'PY'
import csv, sys
with open(sys.argv[1], "a", newline="") as f:
    csv.writer(f).writerow(sys.argv[2:])
PY

  # 2) 预热共享前缀
  WLOG="$CFG_DIR/warmup.log"
  if [ "$CFG_WARMUP_MODE" = "parallel" ]; then
    W_WARMUP=0; W_PROMPTS="$DP_SIZE"; W_CONC="$DP_SIZE"
  else
    W_WARMUP="$DP_SIZE"; W_PROMPTS=1; W_CONC=1
  fi
  W_CMD_STR="WARMUP=${W_WARMUP} NUM_PROMPTS=${W_PROMPTS} CONCURRENCY=${W_CONC} DP_SIZE=${DP_SIZE} CACHE_PCT=100 IN_LEN=${WARMUP_IN_LEN} OUT_LEN=1 SKIP_FLUSH=1 MODEL=${MODEL} bash _tmp_preflight/bench_128k_1k.sh"

  log "  [2/3] 预热共享前缀（mode=${CFG_WARMUP_MODE}, DP=${DP_SIZE}, IN_LEN=${WARMUP_IN_LEN}, OUT_LEN=1）..."
  stage "config=$CFG_NAME warmup start mode=$CFG_WARMUP_MODE"

  env \
    HOST="$HOST" PORT="$PORT" MODEL="$MODEL" \
    WARMUP="$W_WARMUP" NUM_PROMPTS="$W_PROMPTS" CONCURRENCY="$W_CONC" \
    DP_SIZE="$DP_SIZE" CACHE_PCT=100 IN_LEN="$WARMUP_IN_LEN" OUT_LEN=1 \
    SKIP_FLUSH=1 OUT_DIR="$CFG_DIR/bench_out" \
    bash "$HERE/bench_128k_1k.sh" > "$WLOG" 2>&1 &
  WPID=$!
  wel=0
  W_TIMEOUT=0
  while kill -0 "$WPID" 2>/dev/null; do
    sleep "$HB"
    wel=$((wel + HB))
    last_w=$(tr '\r' '\n' < "$WLOG" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-90)
    log "    [warmup ${wel}s] ${last_w:-...}"
    if ! server_is_alive; then
      log "  [FAIL] 预热期间 server 崩溃！"
      kill -9 "$WPID" 2>/dev/null || true
      break
    fi
    if [ "$wel" -ge "$BENCH_TIMEOUT" ]; then
      log "  [FAIL] 预热超时（${BENCH_TIMEOUT}s）！"
      kill -9 "$WPID" 2>/dev/null || true
      W_TIMEOUT=1
      break
    fi
  done
  wait "$WPID"
  WRC=$?
  archive_client_output "$CFG_NAME" "warmup" "$SRV_CMD_STR" "$W_CMD_STR" "$WLOG" "warmup rc=${WRC} elapsed=${wel}s"

  if [ "$WRC" -ne 0 ] || [ "$W_TIMEOUT" = "1" ] || ! server_is_alive; then
    log "  [FAIL] 预热失败 (rc=$WRC)，跳过本配置。日志尾部："
    tail -20 "$WLOG" | sed 's/^/    | /'
    W_ERR=$(grep -oE "OutOfMemoryError|RuntimeError:.*|EZ1008.*|EL0019.*" "$SLOG" | tail -1 | tr ',' ';' | cut -c1-80)
    [ -z "$W_ERR" ] && W_ERR="warmup_failed(rc=${WRC})"
    python3 - "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "warmup" "$W_PROMPTS" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "False" "FAIL" "$W_ERR" "${CFG_NAME}__warmup.txt" "$W_CMD_STR" <<'PY'
import csv, sys
with open(sys.argv[1], "a", newline="") as f:
    csv.writer(f).writerow(sys.argv[2:])
PY
    stage "config=$CFG_NAME warmup FAIL rc=$WRC err=$W_ERR"
    cleanup_server
    render_report
    continue
  fi
  log "  预热完成（${wel}s）"
  stage "config=$CFG_NAME warmup ok ${wel}s"

  # 3) 并发阶梯压测
  log "  [3/3] 开始并发阶梯压测: CONC_LIST=[$CONC_LIST]"
  for C in $CONC_LIST; do
    if [ "$C" -eq 1 ]; then
      NP="$C1_PROMPTS"
    else
      NP=$((C * WAVES))
      [ "$NP" -lt "$DP_SIZE" ] && NP="$DP_SIZE"
      [ "$NP" -gt "$MAX_PROMPTS" ] && NP="$MAX_PROMPTS"
    fi
    TAG="C${C}_N${NP}"
    RAW_BASENAME="${CFG_NAME}__${TAG}.txt"
    BLOG="$CFG_DIR/bench_c${C}.log"
    CLI_CMD_STR="WARMUP=0 NUM_PROMPTS=${NP} CONCURRENCY=${C} DP_SIZE=${DP_SIZE} CACHE_PCT=${CACHE_PCT} SKIP_FLUSH=1 MODEL=${MODEL} SLO_STAT=${SLO_STAT} bash _tmp_preflight/bench_128k_1k.sh"

    log "    --> 压测 C=${C}, NUM_PROMPTS=${NP}（原始输出将归档至 client_outputs/${RAW_BASENAME}）"
    stage "config=$CFG_NAME bench C=$C N=$NP start"

    env \
      HOST="$HOST" PORT="$PORT" MODEL="$MODEL" \
      WARMUP=0 NUM_PROMPTS="$NP" CONCURRENCY="$C" \
      DP_SIZE="$DP_SIZE" CACHE_PCT="$CACHE_PCT" \
      SKIP_FLUSH=1 SLO_STAT="$SLO_STAT" \
      SLO_TTFT_MS="$SLO_TTFT_MS" SLO_TPOT_MS="$SLO_TPOT_MS" \
      OUT_DIR="$CFG_DIR/bench_out" \
      bash "$HERE/bench_128k_1k.sh" > "$BLOG" 2>&1 &
    BPID=$!
    bel=0
    BTIMEOUT=0
    while kill -0 "$BPID" 2>/dev/null; do
      sleep "$HB"
      bel=$((bel + HB))
      last_b=$(tr '\r' '\n' < "$BLOG" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-90)
      log "      [C=${C} ${bel}s] ${last_b:-...}"
      if ! server_is_alive; then
        log "      [FAIL] 压测 C=${C} 期间 server 进程崩溃（疑似 OOM）！"
        kill -9 "$BPID" 2>/dev/null || true
        break
      fi
      if [ "$bel" -ge "$BENCH_TIMEOUT" ]; then
        log "      [FAIL] 压测 C=${C} 超时（${BENCH_TIMEOUT}s）！"
        kill -9 "$BPID" 2>/dev/null || true
        BTIMEOUT=1
        break
      fi
    done
    wait "$BPID"
    BRC=$?

    SRV_ALIVE_AFTER=1
    server_is_alive || SRV_ALIVE_AFTER=0

    STOP_DECISION=$(python3 - "$BLOG" "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "$C" "$NP" \
      "$SLO_STAT" "$SLO_TTFT_MS" "$SLO_TPOT_MS" "$MIN_HIT_PCT" \
      "$C1_GATE_TTFT_MS" "$EARLY_STOP_TTFT_MS" "$EARLY_STOP_TPOT_MS" \
      "$BRC" "$BTIMEOUT" "$SRV_ALIVE_AFTER" "$SLOG" "$RAW_BASENAME" "$CLI_CMD_STR" <<'PY'
import csv, json, math, os, re, sys

(blog, csv_path, cfg, dp, chunk_r, conc, np_str,
 stat, slo_ttft, slo_tpot, min_hit,
 c1_gate, es_ttft, es_tpot,
 brc, btimeout, srv_alive, slog, raw_file, cli_cmd) = sys.argv[1:21]

conc_i = int(conc)
slo_ttft, slo_tpot, min_hit = float(slo_ttft), float(slo_tpot), float(min_hit)
c1_gate, es_ttft, es_tpot = float(c1_gate), float(es_ttft), float(es_tpot)

def fmt(v, nd=2):
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.{nd}f}"
    return "-"

row = {
    "config": cfg, "dp": dp, "chunk_per_rank": chunk_r, "conc": conc, "num_prompts": np_str,
    "hit_pct": "-", "ttft_mean_ms": "-", "ttft_med_ms": "-", "ttft_p90_ms": "-",
    "tpot_mean_ms": "-", "tpot_p90_ms": "-", "max_itl_ms": "-",
    "out_tput": "-", "in_tput": "-", "tot_tput": "-", "req_tput": "-",
    "ttft_slo_ms": "-", "tpot_slo_ms": "-", "complete": "False", "sla_pass": "FAIL",
    "note": "", "raw_file": raw_file, "client_cmd": cli_cmd
}

stop_reason = ""
if srv_alive != "1":
    err = ""
    if os.path.exists(slog):
        stxt = open(slog, errors="replace").read()
        m = re.findall(r"(OutOfMemoryError|RuntimeError:[^\n]{0,80}|EZ1008[^\n]{0,60}|EL0019[^\n]{0,60})", stxt)
        if m:
            err = m[-1].replace(",", ";")
    row["note"] = f"server_crashed({err or 'unknown'})"
    stop_reason = "STOP:server_crashed"
elif btimeout == "1":
    row["note"] = "bench_timeout"
    stop_reason = "STOP:timeout"
else:
    try:
        txt = open(blog, errors="replace").read()
        paths = re.findall(r"结果文件:\s*(\S+\.jsonl)", txt)
        if not paths or not os.path.exists(paths[-1]):
            row["note"] = f"no_jsonl(rc={brc})"
            stop_reason = "STOP:no_jsonl"
        else:
            lines = [l for l in open(paths[-1]) if l.strip()]
            r = json.loads(lines[-1])
            cr = r.get("cache_report") or {}
            hit = cr.get("cache_hit_rate_pct")
            ttft_mean = r.get("mean_ttft_ms")
            ttft_med = r.get("median_ttft_ms")
            ttft_p90 = r.get("p90_ttft_ms")
            tpot_mean = r.get("mean_tpot_ms")
            tpot_p90 = r.get("p90_tpot_ms")
            max_itl = r.get("max_itl_ms")
            if max_itl is None:
                m_itl = re.search(r"Max ITL \(ms\):\s*([0-9.]+)", txt)
                if m_itl:
                    max_itl = float(m_itl.group(1))
            out_tput = r.get("output_throughput")
            in_tput = r.get("input_throughput")
            tot_tput = r.get("total_token_throughput")
            if tot_tput is None and isinstance(out_tput, (int, float)) and isinstance(in_tput, (int, float)):
                tot_tput = out_tput + in_tput
            req_tput = r.get("request_throughput")

            ttft_slo = r.get(f"{stat}_ttft_ms")
            tpot_slo = r.get(f"{stat}_tpot_ms")

            olens = r.get("output_lens") or []
            errs = [e for e in (r.get("errors") or []) if e]
            ok_complete = (len(olens) > 0 and len(errs) == 0 and int(brc) == 0)

            hit_ok = isinstance(hit, (int, float)) and hit >= min_hit
            ttft_ok = isinstance(ttft_slo, (int, float)) and ttft_slo <= slo_ttft
            tpot_ok = isinstance(tpot_slo, (int, float)) and tpot_slo <= slo_tpot
            sla_ok = ok_complete and hit_ok and ttft_ok and tpot_ok

            notes = []
            if not ok_complete:
                notes.append(f"incomplete(rc={brc},err={len(errs)})")
            if not hit_ok:
                notes.append(f"low_hit({fmt(hit,1)}%)")
            if isinstance(ttft_slo, (int, float)) and not ttft_ok:
                notes.append("TTFT_over")
            if isinstance(tpot_slo, (int, float)) and not tpot_ok:
                notes.append("TPOT_over")

            row.update({
                "hit_pct": fmt(hit, 1),
                "ttft_mean_ms": fmt(ttft_mean, 1),
                "ttft_med_ms": fmt(ttft_med, 1),
                "ttft_p90_ms": fmt(ttft_p90, 1),
                "tpot_mean_ms": fmt(tpot_mean, 2),
                "tpot_p90_ms": fmt(tpot_p90, 2),
                "max_itl_ms": fmt(max_itl, 1),
                "out_tput": fmt(out_tput, 2),
                "in_tput": fmt(in_tput, 1),
                "tot_tput": fmt(tot_tput, 1),
                "req_tput": fmt(req_tput, 4),
                "ttft_slo_ms": fmt(ttft_slo, 1),
                "tpot_slo_ms": fmt(tpot_slo, 2),
                "complete": str(ok_complete),
                "sla_pass": "PASS" if sla_ok else "FAIL",
                "note": ";".join(notes) if notes else "OK",
            })

            if not ok_complete:
                stop_reason = "STOP:incomplete"
            elif conc_i == 1 and isinstance(ttft_slo, (int, float)) and ttft_slo > c1_gate:
                stop_reason = f"STOP:c1_ttft({ttft_slo:.0f}>{c1_gate:.0f})"
            elif conc_i > 1 and isinstance(ttft_slo, (int, float)) and ttft_slo > es_ttft:
                stop_reason = f"STOP:ttft_over({ttft_slo:.0f}>{es_ttft:.0f})"
            elif isinstance(tpot_slo, (int, float)) and tpot_slo > es_tpot:
                stop_reason = f"STOP:tpot_over({tpot_slo:.1f}>{es_tpot:.1f})"
            else:
                stop_reason = "CONTINUE"
    except Exception as e:
        row["note"] = f"parse_err:{type(e).__name__}"
        stop_reason = "STOP:parse_err"

fieldnames = ["config","dp","chunk_per_rank","conc","num_prompts","hit_pct",
              "ttft_mean_ms","ttft_med_ms","ttft_p90_ms","tpot_mean_ms","tpot_p90_ms","max_itl_ms",
              "out_tput","in_tput","tot_tput","req_tput","ttft_slo_ms","tpot_slo_ms",
              "complete","sla_pass","note","raw_file","client_cmd"]
with open(csv_path, "a", newline="") as f:
    csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

print(
    f"{stop_reason}|HIT={row['hit_pct']}% TTFT({stat})={row['ttft_slo_ms']}ms "
    f"TPOT({stat})={row['tpot_slo_ms']}ms OutTPUT={row['out_tput']} TotTPUT={row['tot_tput']} "
    f"SLA={row['sla_pass']} ({row['note']})"
)
PY
)

    DECISION="${STOP_DECISION%%|*}"
    SUMMARY_LINE="${STOP_DECISION#*|}"
    archive_client_output "$CFG_NAME" "$TAG" "$SRV_CMD_STR" "$CLI_CMD_STR" "$BLOG" "$SUMMARY_LINE"

    log "    <-- C=${C} 完成（${bel}s）: ${SUMMARY_LINE}"
    stage "config=$CFG_NAME bench C=$C end ${bel}s $SUMMARY_LINE"
    render_report

    if [ "$DECISION" != "CONTINUE" ]; then
      log "    [早停] ${DECISION}，结束本配置并发攀爬，切换下一配置。"
      break
    fi
  done

  cleanup_server
  sleep 2
done

echo
if [ "$DRY_RUN" = "1" ]; then
  log "[DRY_RUN] 检查完毕，共列出 ${TOTAL_RUN} 组配置。去掉 DRY_RUN=1 即可在 NPU 机器上运行。"
else
  render_report
  stage "long_sweep complete total_configs=$TOTAL_RUN"
  log "============================================================"
  log "全部 ${TOTAL_RUN} 组配置压测完成！"
  log "  可读排名报告 MD   : $REPORT"
  log "  原始汇总 CSV      : $CSV"
  log "  客户端原始总归档  : $ALL_CLIENT_OUT"
  log "  单点原始输出目录  : $CLIENT_DIR"
  log "  全程轨迹日志      : $STAGE"
  log "============================================================"
  echo
  cat "$REPORT"
fi
