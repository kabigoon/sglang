#!/usr/bin/env bash
# =============================================================================
# sweep_throughput_128k.sh
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1 W4A8 — 128K/1K 50%缓存 吞吐参数自动调优脚本
#
# 目标：在 TTFT < 30s 且 TPOT < 50ms 的硬约束下，自动测试多组服务端配置 × 并发阶梯，
#       实时落盘 results.csv + report.md，最终按吞吐从高到低排名。
#
# 特性：
#   - 复用 _tmp_preflight/run_dsv41_w4a8.sh 与 _tmp_preflight/bench_128k_1k.sh（不改 PR 代码）
#   - 每组 server 配置只启动一次，先按用户验证过的干净方式预热共享前缀，再沿并发阶梯递增压测
#   - 两级早停：C=1 超门限跳过高并发；高并发明显破 SLA 或出错/OOM 立刻切下一组配置
#   - overlap 自动降级保护：若首组开 overlap 启动/运行失败，后续配置自动补 --disable-overlap-schedule
#   - 断点可读：每跑完一个 (配置, 并发) 点就刷新 results.csv 和 report.md；stage.txt 记全程轨迹
#
# 常用用法：
#   # 1. 本地/NPU 干跑检查所有配置命令（2 秒完成，不起服务）
#   DRY_RUN=1 bash _tmp_preflight/sweep_throughput_128k.sh
#
#   # 2. 全量后台跑（推荐用 nohup，断 SSH 不丢进度）
#   nohup bash _tmp_preflight/sweep_throughput_128k.sh > /tmp/sweep_128k.log 2>&1 &
#   tail -f /tmp/sweep_128k.log
#
#   # 3. 只跑指定阶段或指定配置
#   CONFIG_FILTER="A0_base_dp4 A1_dp4_overlap_uncap B1_dp8_overlap_uncap B3_dp4_prefill_cp_zigzag" \
#     nohup bash _tmp_preflight/sweep_throughput_128k.sh > /tmp/sweep_pick.log 2>&1 &
#
#   # 4. 快速摸底（每档只跑 1 波请求，缩减耗时约一半）
#   WAVES=1 CONC_LIST="1 4 8 12" nohup bash _tmp_preflight/sweep_throughput_128k.sh > /tmp/sweep_fast.log 2>&1 &
#
#   # 5. 按 median 或 p90 判 SLA（默认 mean，与 bench_128k_1k.sh 默认一致）
#   SLO_STAT=median nohup bash _tmp_preflight/sweep_throughput_128k.sh > /tmp/sweep_med.log 2>&1 &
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

# 压测口径（与用户已验证的 128K/1K 50% cache 口径完全一致）
CACHE_PCT=${CACHE_PCT:-50}
WARMUP_IN_LEN=${WARMUP_IN_LEN:-63125}     # 只预热共享前缀（OUT_LEN=1, CACHE_PCT=100）
WARMUP_MODE=${WARMUP_MODE:-auto}          # auto | serial | parallel
CONC_LIST=${CONC_LIST:-"1 4 8 12 16"}     # 每组配置攀爬的并发阶梯
C1_PROMPTS=${C1_PROMPTS:-3}               # C=1 时的请求数（与基线一致）
WAVES=${WAVES:-2}                         # C>1 时每个并发跑几波（NUM_PROMPTS = max(C*WAVES, DP)）
MAX_PROMPTS=${MAX_PROMPTS:-32}            # 单档最大请求数上限，控时长

# SLA 判定与早停门限
SLO_STAT=${SLO_STAT:-mean}                # mean | median | p90 | p95 | p99
SLO_TTFT_MS=${SLO_TTFT_MS:-30000}         # 30s
SLO_TPOT_MS=${SLO_TPOT_MS:-50}            # 50ms
MIN_HIT_PCT=${MIN_HIT_PCT:-40}            # 低于 40% 判前缀缓存异常/被驱逐
C1_GATE_TTFT_MS=${C1_GATE_TTFT_MS:-33000} # C=1 TTFT 超过此值则跳过更高并发（省时）
EARLY_STOP_TTFT_MS=${EARLY_STOP_TTFT_MS:-34000} # 高并发 TTFT 超过此值则早停该配置
EARLY_STOP_TPOT_MS=${EARLY_STOP_TPOT_MS:-58}    # 高并发 TPOT 超过此值则早停该配置

# 运维参数
READY_TIMEOUT=${READY_TIMEOUT:-900}       # server 启动就绪超时（秒）
BENCH_TIMEOUT=${BENCH_TIMEOUT:-2400}      # 单档压测超时（秒）
HB=${HB:-30}                              # 心跳间隔（秒）
AUTO_OVERLAP_FALLBACK=${AUTO_OVERLAP_FALLBACK:-1} # 1=首组开 overlap 挂了则后续自动退回 --disable-overlap-schedule
BASE_HCCL_EXPANSION=${BASE_HCCL_EXPANSION:-HOST}  # 默认 HOST（兼容旧 HDK）；若确认 HDK>=26.1 可设 AIV
GLOBAL_EXTRA_ENV=${GLOBAL_EXTRA_ENV:-""}          # 追加到所有配置的全局 EXTRA_ENV（如 SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1）
KEEP_LAST_SERVER=${KEEP_LAST_SERVER:-0}   # 0=全部跑完自动停 server 释放卡
DRY_RUN=${DRY_RUN:-0}
CONFIG_FILTER=${CONFIG_FILTER:-""}        # 留空=跑全部配置；否则空格分隔配置名

OUT=${OUT:-/tmp/sweep_128k_$(date +%m%d_%H%M%S)}
CSV="$OUT/results.csv"
META_CSV="$OUT/server_meta.csv"
REPORT="$OUT/report.md"
STAGE="$OUT/stage.txt"

# ---------------- 候选配置矩阵 ----------------
# 字段（| 分隔，共 10 列）：
#   1:NAME | 2:DP_SIZE | 3:CHUNK_PER_RANK | 4:MAX_PREFILL_TOKENS | 5:MEM_FRACTION
#   6:DECODE_BS | 7:USE_OVERLAP(1/0) | 8:EXTRA_ENV | 9:EXTRA_ARGS | 10:HYPOTHESIS
#
# 说明：
#   - CHUNKED_PREFILL（全局）由脚本自动算为 CHUNK_PER_RANK * DP_SIZE
#   - USE_OVERLAP=0 会自动追加 --disable-overlap-schedule；USE_OVERLAP=1 不加（除非触发自动降级）
#   - 公共环境变量 HCCL_IF_BASE_PORT=61000 / SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0 会自动补齐
CONFIG_SPECS=(
  # ===== Stage A: DP=4 基线对照 + 解锁并发上限 + 降单请求 TTFT =====
  "A0_base_dp4|4|4096|8192|0.88|1 2 4|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 260000|当前基线原样对照（260K KV / maxBs=32 / BS<=4 / 关overlap）"

  "A1_dp4_overlap_uncap|4|4096|4096|0.88|1 2 4 6 8 12|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|核心解锁：开overlap + KV 480K(6并发/rank) + maxBs=64 + decode图到BS12 + max_prefill=4096防抖动"

  "A2_dp4_multistream_aiv|4|4096|4096|0.88|1 2 4 6 8 12|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|在A1基础上开NPU多流重叠(indexer+MoE) + HCCL AIV展开(需HDK>=26.1)"

  "A3_dp4_chunk8k|4|8192|8192|0.88|1 2 4 6 8 12|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 400000|SLI修复后重测大chunk(8192/rank，16步减半到8步)降launch/通信开销"

  # ===== Stage B: 并行拓扑（DP=8 扩并发 vs Prefill CP Zigzag 压 TTFT） =====
  "B1_dp8_overlap_uncap|8|4096|4096|0.88|1 2 4 6 8|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 400000|DP=8(attn_tp=2)：2倍独立DP组，C=8无同组排队，KV 400K/rank全局可撑40并发"

  "B2_dp8_multistream_chunk6k|8|6144|6144|0.88|1 2 4 6 8|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION} SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 380000|DP=8 + 6144/rank(11步折中点) + 多流重叠"

  "B3_dp4_prefill_cp_zigzag|4|4096|4096|0.88|1 2 4 6 8 12|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 480000|实验项：DP=4 + zigzag prefill CP(attn_cp=4)，消除4 die重复扫SLI/MLA，大幅压低TTFT留并发余量(胜出需过GSM8K)"

  "B4_dp2_prefill_cp_zigzag|2|8192|8192|0.88|1 2 4 6 8 12 16|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 560000|实验项：DP=2 + zigzag prefill CP(attn_cp=8)，极限压TTFT + 大池560K/rank(胜出需过GSM8K)"

  # ===== Stage C: MoE 后端对照 & 高并发 TPOT 保护 =====
  "C1_dp8_no_deepep|8|4096|4096|0.88|1 2 4 6 8|1|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend none --max-total-tokens 520000|对比关DeepEP(TP16 allreduce)：省HCCL大窗口与maxBs上限，KV可扩到520K/rank"

  "C2_dp8_tpot_guard|8|4096|4096|0.88|1 2 4 6 8|1|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=${BASE_HCCL_EXPANSION}|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --load-balance-method total_tokens --prefill-decode-interval 2 --prefill-decode-interval-min-bs 1 --max-total-tokens 400000|高并发TPOT防饿死：token均衡路由 + 每chunk插2轮DSpark decode防ITL尖峰"

  # ===== Round 2 (基于 Round 1 实测修正): 全开 AIV(HDK 26.1.1) + 恢复关overlap/maxBs=32保24.8ms TPOT + 专砍1.55s/chunk常数 =====
  "R2_dp4_aiv_ms_int8|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|R2核心DeepEP：关overlap+maxBs=32保24.8ms TPOT，叠AIV+多流+INT8 prefill dispatch砍TTFT"

  "R2_dp4_chunk8k_aiv_int8|4|8192|8192|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 400000|R2大chunk：8192/rank(16步减半到8步)砍固定chunk开销 + per_round=1024防945MB报错"

  "R2_dp4_ascend_ops|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --max-total-tokens 480000|R2原生EP：ascend_ops(AllToAllV+MC2)替代DeepEP，测pre/dec延迟与并发扩展"

  "R2_dp4_none|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend none --max-total-tokens 520000|R2关EP对照：TP16 allreduce + AIV + 多流 + 520K大KV池"

  "R2_cp4_none|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend none --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 480000|R2头号TTFT大杀器：zigzag CP(attn_cp=4)+none绕开deep_ep.cpp:869，4 die序列并行砍每chunk常数(胜出需过GSM8K)"

  "R2_cp4_ascend_ops|4|4096|4096|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 480000|R2最强组合候选：zigzag CP(attn_cp=4)压TTFT + ascend_ops EP16保高并发TPOT(胜出需过GSM8K)"

  "R2_cp8_none|2|8192|8192|0.88|1 2 4 6 8 12|0|HCCL_BUFFSIZE=256 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend none --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 560000|R2极限TTFT：DP=2 + zigzag CP(attn_cp=8) + 8192/rank(1024/die) + 560K大池(胜出需过GSM8K)"

  "R2_dp8_deepep_fix|8|4096|4096|0.88|1 2 4 6|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1 DEEP_NORMAL_MODE_USE_INT8_QUANT=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 400000|R2修复B1：per_round=1024+INT8修复DP=8的945MB报错，测8组DP吞吐"
)

# ---------------- 工具函数 ----------------
stage() {
  printf '%s | %s\n' "$(date '+%F %T')" "$*" >> "$STAGE" 2>/dev/null || true
}

log() {
  printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

LAUNCH_PID=""
OVERLAP_FAILED_ONCE=0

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

match_group() {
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

render_report() {
  python3 - "$CSV" "$META_CSV" "$REPORT" "$SLO_STAT" "$SLO_TTFT_MS" "$SLO_TPOT_MS" "$MIN_HIT_PCT" <<'PY'
import csv, math, os, sys, time

csv_path, meta_path, report_path, stat, slo_ttft, slo_tpot, min_hit = sys.argv[1:8]
slo_ttft, slo_tpot, min_hit = float(slo_ttft), float(slo_tpot), float(min_hit)

rows = []
if os.path.exists(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

metas = []
if os.path.exists(meta_path):
    with open(meta_path, newline="") as f:
        metas = list(csv.DictReader(f))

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
lines.append("# DeepSeek-V4.1 W4A8 128K/1K (50% cache) 吞吐调优报告")
lines.append("")
lines.append(f"- 生成时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
lines.append(f"- SLA 口径: `{stat}` TTFT <= `{slo_ttft:.0f} ms` 且 TPOT <= `{slo_tpot:.0f} ms` 且 完整性=OK 且 HIT >= `{min_hit:.0f}%`")
lines.append(f"- 已完成测试点: `{len(rows)}` 个，其中 SLA 达标: **`{len(passing)}`** 个")
lines.append("")

lines.append("## 1. SLA 达标配置排名（按 Output 吞吐降序）")
lines.append("")
if passing_by_out:
    lines.append(f"| 排名 | 配置 | DP | Chunk/r | 并发 C | HIT% | TTFT({stat}) ms | TPOT({stat}) ms | Max ITL ms | **Out TPUT (tok/s)** | **Tot TPUT (tok/s)** | Req/s |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, r in enumerate(passing_by_out, 1):
        lines.append(
            f"| {idx} | `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['conc']} | "
            f"{r['hit_pct']} | {r['ttft_slo_ms']} | {r['tpot_slo_ms']} | {r['max_itl_ms']} | "
            f"**{r['out_tput']}** | **{r['tot_tput']}** | {r['req_tput']} |"
        )
    best_out = passing_by_out[0]
    best_tot = passing_by_tot[0]
    lines.append("")
    lines.append(f"- **最高 Output 吞吐**: `{best_out['config']}` @ `C={best_out['conc']}` → Output **`{best_out['out_tput']} tok/s`**, Total `{best_out['tot_tput']} tok/s`, TTFT({stat}) `{best_out['ttft_slo_ms']} ms`, TPOT({stat}) `{best_out['tpot_slo_ms']} ms`")
    if best_tot["config"] != best_out["config"] or best_tot["conc"] != best_out["conc"]:
        lines.append(f"- **最高 Total 吞吐**: `{best_tot['config']}` @ `C={best_tot['conc']}` → Total **`{best_tot['tot_tput']} tok/s`**, Output `{best_tot['out_tput']} tok/s`, TTFT({stat}) `{best_tot['ttft_slo_ms']} ms`, TPOT({stat}) `{best_tot['tpot_slo_ms']} ms`")
else:
    lines.append("> 暂无同时满足 TTFT <= 30s 且 TPOT <= 50ms 的测试点；请查看下表找最接近 SLA 的配置。")

lines.append("")
lines.append("## 2. 全部测试点明细")
lines.append("")
lines.append("| 配置 | DP | Chunk/r | C | N | HIT% | TTFT_mean | TTFT_med | TTFT_p90 | TPOT_mean | TPOT_p90 | Max_ITL | Out_TPUT | Tot_TPUT | SLA | 备注 |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
for r in rows:
    lines.append(
        f"| `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['conc']} | {r['num_prompts']} | "
        f"{r['hit_pct']} | {r['ttft_mean_ms']} | {r['ttft_med_ms']} | {r['ttft_p90_ms']} | "
        f"{r['tpot_mean_ms']} | {r['tpot_p90_ms']} | {r['max_itl_ms']} | "
        f"{r['out_tput']} | {r['tot_tput']} | **{r['sla_pass']}** | {r['note']} |"
    )

lines.append("")
lines.append("## 3. 服务端启动与显存元信息")
lines.append("")
lines.append("| 配置 | 状态 | Ready(s) | Overlap | max_total_tokens | avail_mem(GB) | capture_bs | 假设/说明 |")
lines.append("|---|---|---:|---|---:|---:|---|---|")
for m in metas:
    lines.append(
        f"| `{m['config']}` | {m['status']} | {m['ready_s']} | {m['overlap_actual']} | "
        f"{m['max_total_tokens']} | {m['avail_gb']} | `{m['capture_bs']}` | {m['hypothesis']} |"
    )

with open(report_path, "w") as f:
    f.write("\n".join(lines) + "\n")
PY
}

# ---------------- 初始化输出目录 ----------------
if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$OUT"
  echo "config,dp,chunk_per_rank,conc,num_prompts,hit_pct,ttft_mean_ms,ttft_med_ms,ttft_p90_ms,tpot_mean_ms,tpot_p90_ms,max_itl_ms,out_tput,in_tput,tot_tput,req_tput,ttft_slo_ms,tpot_slo_ms,complete,sla_pass,note" > "$CSV"
  echo "config,status,ready_s,overlap_actual,max_total_tokens,avail_gb,capture_bs,hypothesis" > "$META_CSV"
fi

log "============================================================"
log "DeepSeek-V4.1 W4A8 128K/1K 50%缓存 自动调优启动"
log "  脚本版本   : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "  模型路径   : $MODEL"
log "  并发阶梯   : $CONC_LIST  (C=1 跑 ${C1_PROMPTS} 条; C>1 跑 min(max(C*${WAVES}, DP), ${MAX_PROMPTS}) 条)"
log "  SLA 判据   : ${SLO_STAT} TTFT <= ${SLO_TTFT_MS}ms, TPOT <= ${SLO_TPOT_MS}ms, HIT >= ${MIN_HIT_PCT}%"
log "  早停阈值   : C1_GATE=${C1_GATE_TTFT_MS}ms | 高并发 TTFT>${EARLY_STOP_TTFT_MS}ms 或 TPOT>${EARLY_STOP_TPOT_MS}ms"
log "  Overlap降级: AUTO_OVERLAP_FALLBACK=${AUTO_OVERLAP_FALLBACK} | BASE_HCCL_EXPANSION=${BASE_HCCL_EXPANSION}"
log "  配置过滤   : ${CONFIG_FILTER:-<全部 ${#CONFIG_SPECS[@]} 组>}"
log "  输出目录   : $OUT"
log "============================================================"
[ "$DRY_RUN" != "1" ] && stage "sweep start pid=$$ model=$MODEL conc=[$CONC_LIST] slo=${SLO_STAT}"

# ---------------- 主循环：逐配置启动 server + 预热 + 并发阶梯 ----------------
TOTAL_RUN=0
for spec in "${CONFIG_SPECS[@]}"; do
  IFS='|' read -r CFG_NAME DP_SIZE CHUNK_PER_RANK MAX_PREFILL_TOKENS MEM_FRACTION DECODE_BS USE_OVERLAP CFG_ENV CFG_ARGS HYPOTHESIS <<< "$spec"
  if ! match_group "$CFG_NAME"; then
    continue
  fi
  TOTAL_RUN=$((TOTAL_RUN + 1))

  CHUNKED_PREFILL=$((CHUNK_PER_RANK * DP_SIZE))
  FULL_ENV="HCCL_IF_BASE_PORT=61000 SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0 ${CFG_ENV}${GLOBAL_EXTRA_ENV:+ ${GLOBAL_EXTRA_ENV}}"
  ACTUAL_OVERLAP="$USE_OVERLAP"
  FULL_ARGS="$CFG_ARGS"
  if [ "$USE_OVERLAP" = "0" ]; then
    FULL_ARGS="${FULL_ARGS} --disable-overlap-schedule"
  elif [ "$AUTO_OVERLAP_FALLBACK" = "1" ] && [ "$OVERLAP_FAILED_ONCE" = "1" ]; then
    ACTUAL_OVERLAP="0(fallback)"
    FULL_ARGS="${FULL_ARGS} --disable-overlap-schedule"
  fi

  # 预热模式选择：非 round_robin 负载策略下，必须并发预热才能确保所有 DP rank 命中共享前缀
  CFG_WARMUP_MODE="$WARMUP_MODE"
  if [ "$CFG_WARMUP_MODE" = "auto" ]; then
    if echo "$FULL_ARGS" | grep -q "load-balance-method"; then
      CFG_WARMUP_MODE="parallel"
    else
      CFG_WARMUP_MODE="serial"
    fi
  fi

  echo
  log "------------------------------------------------------------"
  log "[$TOTAL_RUN] 配置: $CFG_NAME"
  log "  假设: $HYPOTHESIS"
  log "  参数: DP=$DP_SIZE CHUNK=$CHUNKED_PREFILL(${CHUNK_PER_RANK}/rank) MAX_PREFILL=$MAX_PREFILL_TOKENS MEM=$MEM_FRACTION DECODE_BS=[$DECODE_BS] OVERLAP=$ACTUAL_OVERLAP"
  log "  ENV : $FULL_ENV"
  log "  ARGS: $FULL_ARGS"
  log "  预热: mode=$CFG_WARMUP_MODE  IN_LEN=$WARMUP_IN_LEN  DP=$DP_SIZE"

  if [ "$DRY_RUN" = "1" ]; then
    echo "  [DRY] server:"
    echo "        SKIP_PKILL=1 PORT=$PORT VARIANT=$VARIANT MODEL_PATH=$MODEL DP_SIZE=$DP_SIZE CHUNKED_PREFILL=$CHUNKED_PREFILL MAX_PREFILL_TOKENS=$MAX_PREFILL_TOKENS MEM_FRACTION=$MEM_FRACTION DECODE_GRAPH=1 DECODE_BS=\"$DECODE_BS\" EXTRA_ENV=\"$FULL_ENV\" EXTRA_ARGS=\"$FULL_ARGS\" bash $HERE/run_dsv41_w4a8.sh"
    if [ "$CFG_WARMUP_MODE" = "parallel" ]; then
      echo "  [DRY] warmup (parallel): WARMUP=0 NUM_PROMPTS=$DP_SIZE CONCURRENCY=$DP_SIZE DP_SIZE=$DP_SIZE CACHE_PCT=100 IN_LEN=$WARMUP_IN_LEN OUT_LEN=1 SKIP_FLUSH=1 MODEL=$MODEL bash $HERE/bench_128k_1k.sh"
    else
      echo "  [DRY] warmup (serial)  : WARMUP=$DP_SIZE NUM_PROMPTS=1 CONCURRENCY=1 DP_SIZE=$DP_SIZE CACHE_PCT=100 IN_LEN=$WARMUP_IN_LEN OUT_LEN=1 SKIP_FLUSH=1 MODEL=$MODEL bash $HERE/bench_128k_1k.sh"
    fi
    for C in $CONC_LIST; do
      if [ "$C" -eq 1 ]; then
        NP="$C1_PROMPTS"
      else
        NP=$((C * WAVES))
        [ "$NP" -lt "$DP_SIZE" ] && NP="$DP_SIZE"
        [ "$NP" -gt "$MAX_PROMPTS" ] && NP="$MAX_PROMPTS"
      fi
      echo "  [DRY] bench C=$C N=$NP : WARMUP=0 NUM_PROMPTS=$NP CONCURRENCY=$C DP_SIZE=$DP_SIZE CACHE_PCT=$CACHE_PCT SKIP_FLUSH=1 MODEL=$MODEL SLO_STAT=$SLO_STAT bash $HERE/bench_128k_1k.sh"
    done
    continue
  fi

  CFG_DIR="$OUT/$CFG_NAME"
  mkdir -p "$CFG_DIR"
  SLOG="$CFG_DIR/server.log"
  stage "config=$CFG_NAME start dp=$DP_SIZE chunk=$CHUNK_PER_RANK overlap=$ACTUAL_OVERLAP"

  # 1) 清理旧 server 并启动新 server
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
    ERR_REASON=$(grep -oE "OutOfMemoryError|ValueError:.*|AssertionError:.*|RuntimeError:.*|EZ1008.*|EL0019.*|EI0019.*" "$SLOG" | tail -1 | tr ',' ';' | cut -c1-100)
    [ -z "$ERR_REASON" ] && ERR_REASON="startup_fail(${RES})"
    python3 - "$META_CSV" "$CFG_NAME" "FAIL:${ERR_REASON}" "$wait_s" "$ACTUAL_OVERLAP" "-" "-" "-" "$HYPOTHESIS" <<'PY'
import csv, sys
with open(sys.argv[1], "a", newline="") as f:
    csv.writer(f).writerow(sys.argv[2:])
PY
    stage "config=$CFG_NAME FAIL startup reason=$ERR_REASON"
    if [ "$USE_OVERLAP" = "1" ] && [ "$ACTUAL_OVERLAP" = "1" ] && [ "$CFG_NAME" = "A1_dp4_overlap_uncap" ]; then
      OVERLAP_FAILED_ONCE=1
      log "  [AUTO-FALLBACK] 首组开 overlap 启动失败，后续配置将自动追加 --disable-overlap-schedule"
    fi
    cleanup_server
    render_report
    continue
  fi

  # 抽取 server 元信息
  MAX_TOK_LOG=$(grep -oE "max_total_num_tokens=[0-9]+" "$SLOG" | head -1 | cut -d= -f2)
  AVAIL_GB_LOG=$(grep -oE "available_gpu_mem=[0-9.]+" "$SLOG" | head -1 | cut -d= -f2)
  CAPTURE_BS_LOG=$(grep -oE "capture_bs=\[[^]]*\]" "$SLOG" | head -1 | cut -d= -f2)
  [ -z "$MAX_TOK_LOG" ] && MAX_TOK_LOG="-"
  [ -z "$AVAIL_GB_LOG" ] && AVAIL_GB_LOG="-"
  [ -z "$CAPTURE_BS_LOG" ] && CAPTURE_BS_LOG="-"
  log "  server ready (${wait_s}s): max_total_num_tokens=${MAX_TOK_LOG}  avail_mem=${AVAIL_GB_LOG}GB  capture_bs=${CAPTURE_BS_LOG}"
  stage "config=$CFG_NAME ready ${wait_s}s max_tok=$MAX_TOK_LOG avail=$AVAIL_GB_LOG"

  python3 - "$META_CSV" "$CFG_NAME" "READY" "$wait_s" "$ACTUAL_OVERLAP" "$MAX_TOK_LOG" "$AVAIL_GB_LOG" "$CAPTURE_BS_LOG" "$HYPOTHESIS" <<'PY'
import csv, sys
with open(sys.argv[1], "a", newline="") as f:
    csv.writer(f).writerow(sys.argv[2:])
PY

  # 2) 预热共享前缀（只灌 system_prompt，question_len=0，OUT_LEN=1）
  WLOG="$CFG_DIR/warmup.log"
  log "  [2/3] 预热共享前缀（mode=${CFG_WARMUP_MODE}, DP=${DP_SIZE}, IN_LEN=${WARMUP_IN_LEN}, OUT_LEN=1）..."
  stage "config=$CFG_NAME warmup start mode=$CFG_WARMUP_MODE"
  if [ "$CFG_WARMUP_MODE" = "parallel" ]; then
    W_WARMUP=0
    W_PROMPTS="$DP_SIZE"
    W_CONC="$DP_SIZE"
  else
    W_WARMUP="$DP_SIZE"
    W_PROMPTS=1
    W_CONC=1
  fi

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
  if [ "$WRC" -ne 0 ] || [ "$W_TIMEOUT" = "1" ] || ! server_is_alive; then
    log "  [FAIL] 预热失败 (rc=$WRC)，跳过本配置。日志尾部："
    tail -20 "$WLOG" | sed 's/^/    | /'
    python3 - "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "warmup" "$W_PROMPTS" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "False" "FAIL" "warmup_failed(rc=${WRC})" <<'PY'
import csv, sys
with open(sys.argv[1], "a", newline="") as f:
    csv.writer(f).writerow(sys.argv[2:])
PY
    if [ "$USE_OVERLAP" = "1" ] && [ "$ACTUAL_OVERLAP" = "1" ] && [ "$CFG_NAME" = "A1_dp4_overlap_uncap" ]; then
      OVERLAP_FAILED_ONCE=1
      log "  [AUTO-FALLBACK] 首组开 overlap 预热失败，后续配置将自动追加 --disable-overlap-schedule"
    fi
    stage "config=$CFG_NAME warmup FAIL rc=$WRC"
    cleanup_server
    render_report
    continue
  fi
  log "  预热完成（${wel}s）"
  stage "config=$CFG_NAME warmup ok ${wel}s"

  # 3) 并发阶梯压测（复用已预热前缀缓存，SKIP_FLUSH=1, WARMUP=0）
  log "  [3/3] 开始并发阶梯压测: CONC_LIST=[$CONC_LIST]"
  for C in $CONC_LIST; do
    if [ "$C" -eq 1 ]; then
      NP="$C1_PROMPTS"
    else
      NP=$((C * WAVES))
      [ "$NP" -lt "$DP_SIZE" ] && NP="$DP_SIZE"
      [ "$NP" -gt "$MAX_PROMPTS" ] && NP="$MAX_PROMPTS"
    fi
    BLOG="$CFG_DIR/bench_c${C}.log"
    log "    --> 压测 C=${C}, NUM_PROMPTS=${NP}（日志: $BLOG）"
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

    # 解析本档结果并写入 CSV，同时返回是否应早停
    STOP_DECISION=$(python3 - "$BLOG" "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "$C" "$NP" \
      "$SLO_STAT" "$SLO_TTFT_MS" "$SLO_TPOT_MS" "$MIN_HIT_PCT" \
      "$C1_GATE_TTFT_MS" "$EARLY_STOP_TTFT_MS" "$EARLY_STOP_TPOT_MS" \
      "$BRC" "$BTIMEOUT" "$SRV_ALIVE_AFTER" "$SLOG" <<'PY'
import csv, json, math, os, re, sys

(blog, csv_path, cfg, dp, chunk_r, conc, np_str,
 stat, slo_ttft, slo_tpot, min_hit,
 c1_gate, es_ttft, es_tpot,
 brc, btimeout, srv_alive, slog) = sys.argv[1:19]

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
    "ttft_slo_ms": "-", "tpot_slo_ms": "-", "complete": "False", "sla_pass": "FAIL", "note": ""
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
              "out_tput","in_tput","tot_tput","req_tput","ttft_slo_ms","tpot_slo_ms","complete","sla_pass","note"]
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
    log "    <-- C=${C} 完成（${bel}s）: ${SUMMARY_LINE}"
    stage "config=$CFG_NAME bench C=$C end ${bel}s $SUMMARY_LINE"
    render_report

    if [ "$DECISION" != "CONTINUE" ]; then
      log "    [早停] ${DECISION}，结束本配置并发攀爬，切换下一配置。"
      if [ "$CFG_NAME" = "A1_dp4_overlap_uncap" ] && [ "$USE_OVERLAP" = "1" ] && [ "$ACTUAL_OVERLAP" = "1" ] && [ "$C" -eq 1 ] && [ "$SRV_ALIVE_AFTER" = "0" ]; then
        OVERLAP_FAILED_ONCE=1
        log "    [AUTO-FALLBACK] 首组开 overlap 在 C=1 崩溃，后续配置将自动追加 --disable-overlap-schedule"
      fi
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
  stage "sweep complete total_configs=$TOTAL_RUN"
  log "============================================================"
  log "全部 ${TOTAL_RUN} 组配置压测完成！"
  log "  原始汇总 CSV : $CSV"
  log "  可读报告 MD  : $REPORT"
  log "  全程轨迹日志 : $STAGE"
  log "============================================================"
  echo
  cat "$REPORT"
fi
