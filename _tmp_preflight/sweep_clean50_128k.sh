#!/usr/bin/env bash
# =============================================================================
# sweep_clean50_128k.sh
# Round 3 决赛冲刺脚本 —— 严格无污染 50% 命中口径 × 7 组冠军候选（含救活的 CP4/CP8 + ascend_ops）
#
# 修复 Round 2 的缓存串扰问题：
#   - 每一档并发 C 压测前，强制执行 /flush_cache + 干净共享前缀预热（IN_LEN=63125, OUT_LEN=1），
#     彻底杜绝上一档并发残留的 question 缓存导致 HIT% 虚高到 75%~100%
#   - SLA 判据同时卡死命中率区间：45% <= HIT% <= 55%（默认 MIN_HIT_PCT=45, MAX_HIT_PCT=55）
#   - 完整保留所有客户端原始输出（all_client_outputs.txt + client_outputs/*.txt + *.jsonl）
#
# 7 组决赛候选（基于 17 组长跑消融结论精选）：
#   1. R3_cp4_ascend_ops_4k   — 救活 L10（maxBs 32->64 修掉 48>32 报错）：DP4 + zigzag CP4 + ascend_ops + 4K
#   2. R3_cp4_ascend_ops_8k   — L10 + L06 赢家大 chunk：DP4 + zigzag CP4 + ascend_ops + 8K
#   3. R3_cp8_ascend_ops_8k   — 救活 L12（MEM 0.88->0.93 + maxBs=96）：DP2 + zigzag CP8 + ascend_ops + 8K
#   4. R3_dp8_ascend_ops_8k   — 强强联合（L14 冠军后端 + L06 冠军 chunk）：DP8 + ascend_ops + 8K
#   5. R3_dp8_ascend_ops_6k   — DP8 + ascend_ops + 6K（8K 若显存紧张时的稳妥档）
#   6. R3_dp4_ascend_ops_8k   — DP4 + ascend_ops + 8K（对比 DP4 vs DP8 + 520K 大 KV 池）
#   7. R3_dp4_deepep_8k_clean — 去掉 L06 里拖慢 C=2 的 INT8 开关：DP4 + DeepEP + 8K + maxBs=64
#
# 用法：
#   DRY_RUN=1 bash _tmp_preflight/sweep_clean50_128k.sh
#   nohup bash _tmp_preflight/sweep_clean50_128k.sh > /tmp/sweep_clean50.log 2>&1 &
#   tail -f /tmp/sweep_clean50.log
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

# 严格 50% 命中口径
CACHE_PCT=${CACHE_PCT:-50}
WARMUP_IN_LEN=${WARMUP_IN_LEN:-63125}
CONC_LIST=${CONC_LIST:-"1 2 3 4 6 8 12"}
C1_PROMPTS=${C1_PROMPTS:-3}
WAVES=${WAVES:-2}
MAX_PROMPTS=${MAX_PROMPTS:-32}

# 严格 SLA 判据（上下限双锁命中率，杜绝缓存串扰）
SLO_STAT=${SLO_STAT:-mean}
SLO_TTFT_MS=${SLO_TTFT_MS:-30000}
SLO_TPOT_MS=${SLO_TPOT_MS:-50}
MIN_HIT_PCT=${MIN_HIT_PCT:-45}
MAX_HIT_PCT=${MAX_HIT_PCT:-55}
C1_GATE_TTFT_MS=${C1_GATE_TTFT_MS:-32000}
EARLY_STOP_TTFT_MS=${EARLY_STOP_TTFT_MS:-34000}
EARLY_STOP_TPOT_MS=${EARLY_STOP_TPOT_MS:-56}

READY_TIMEOUT=${READY_TIMEOUT:-900}
BENCH_TIMEOUT=${BENCH_TIMEOUT:-2400}
HB=${HB:-30}
ENABLE_FUSED_GMM=${ENABLE_FUSED_GMM:-1}
GLOBAL_EXTRA_ENV=${GLOBAL_EXTRA_ENV:-""}
KEEP_LAST_SERVER=${KEEP_LAST_SERVER:-0}
DRY_RUN=${DRY_RUN:-0}
CONFIG_FILTER=${CONFIG_FILTER:-""}
RESUME_FROM=${RESUME_FROM:-""}

OUT=${OUT:-/tmp/sweep_clean50_$(date +%m%d_%H%M%S)}
CSV="$OUT/results.csv"
META_CSV="$OUT/server_meta.csv"
REPORT="$OUT/report.md"
STAGE="$OUT/stage.txt"
CLIENT_DIR="$OUT/client_outputs"
ALL_CLIENT_OUT="$OUT/all_client_outputs.txt"

# ---------------- 7 组决赛候选矩阵 ----------------
# 1:NAME | 2:DP_SIZE | 3:CHUNK_PER_RANK | 4:MAX_PREFILL_TOKENS | 5:MEM_FRACTION
# 6:DECODE_BS | 7:USE_OVERLAP | 8:EXTRA_ENV | 9:EXTRA_ARGS | 10:HYPOTHESIS
CONFIG_SPECS=(
  "R3_cp4_ascend_ops_4k|4|4096|4096|0.90|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 480000|救活L10(maxBs=64修48>32)：DP4+zigzag CP4压TTFT + ascend_ops原生EP16(胜出需过GSM8K)"

  "R3_cp4_ascend_ops_8k|4|8192|8192|0.90|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 440000|L10+L06强强联合：DP4+zigzag CP4+ascend_ops+8192/r(8步完成)(胜出需过GSM8K)"

  "R3_cp8_ascend_ops_8k|2|8192|8192|0.93|1 2 4 6 8 12|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=96 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --enable-prefill-cp --cp-strategy zigzag --max-total-tokens 480000|救活L12(MEM=0.93+maxBs=96)：DP2+zigzag CP8极限压TTFT + ascend_ops(胜出需过GSM8K)"

  "R3_dp8_ascend_ops_8k|8|8192|8192|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --max-total-tokens 400000|无CP头号冠军候选：L14(DP8 ascend_ops) + L06(8192/r chunk)"

  "R3_dp8_ascend_ops_6k|8|6144|6144|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --max-total-tokens 440000|DP8 + ascend_ops + 6144/r(11步稳妥档)"

  "R3_dp4_ascend_ops_8k|4|8192|8192|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1|--swa-prefix-tails 16 --moe-a2a-backend ascend_ops --max-total-tokens 520000|DP4 + ascend_ops + 8192/r + 520K大KV池（与DP8对照）"

  "R3_dp4_deepep_8k_clean|4|8192|8192|0.88|1 2 4 6 8|0|HCCL_BUFFSIZE=640 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64 HCCL_OP_EXPANSION_MODE=AIV SGLANG_NPU_USE_MULTI_STREAM=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024|--swa-prefix-tails 16 --moe-a2a-backend deepep --deepep-mode auto --max-total-tokens 480000|纯DeepEP最优版：L06去掉拖慢C=2的INT8开关，保留8192/r+多流+maxBs=64"
)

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

flush_cache_http() {
  python3 - "$HOST" "$PORT" <<'PY'
import http.client, sys
try:
    c = http.client.HTTPConnection(sys.argv[1], int(sys.argv[2]), timeout=120)
    c.request("POST", "/flush_cache?timeout=60")
    r = c.getresponse(); body = r.read().decode(errors="replace")
    print(f"HTTP_{r.status}:{body[:80]}")
except Exception as e:
    print(f"ERR:{type(e).__name__}:{e}")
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
  local cfg="$1" tag="$2" srv_cmd="$3" cli_cmd="$4" raw_log="$5" summary="$6"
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

  local jpath
  jpath=$(grep -oE "结果文件:[[:space:]]*[^[:space:]]+\.jsonl" "$raw_log" 2>/dev/null | tail -1 | awk '{print $2}')
  if [ -n "${jpath:-}" ] && [ -f "$jpath" ]; then
    cp -f "$jpath" "$CLIENT_DIR/${cfg}__${tag}.jsonl" 2>/dev/null || true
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
if idx != -1:
    print(txt[idx:].rstrip())
else:
    print("\n".join(txt.splitlines()[-80:]))
PY
    echo
    echo
  } >> "$ALL_CLIENT_OUT"
}

render_report() {
  python3 - "$CSV" "$META_CSV" "$REPORT" "$SLO_STAT" "$SLO_TTFT_MS" "$SLO_TPOT_MS" "$MIN_HIT_PCT" "$MAX_HIT_PCT" "$ALL_CLIENT_OUT" "$CLIENT_DIR" <<'PY'
import csv, math, os, sys, time

csv_path, meta_path, report_path, stat, slo_ttft, slo_tpot, min_hit, max_hit, all_cli, cli_dir = sys.argv[1:11]
slo_ttft, slo_tpot, min_hit, max_hit = float(slo_ttft), float(slo_tpot), float(min_hit), float(max_hit)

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
passing_by_out = sorted(passing, key=lambda r: fnum(r.get("out_tput")) or -1.0, reverse=True)
passing_by_tot = sorted(passing, key=lambda r: fnum(r.get("tot_tput")) or -1.0, reverse=True)

lines = [
    "# DeepSeek-V4.1 W4A8 128K/1K（严格无污染 50% 命中）决赛调优报告",
    "",
    f"- 生成时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- SLA 口径: `{stat}` TTFT <= `{slo_ttft:.0f} ms` 且 TPOT <= `{slo_tpot:.0f} ms` 且 完整性=OK 且 **`{min_hit:.0f}% <= HIT <= {max_hit:.0f}%`**（每档并发前均 flush + 重新预热共享前缀）",
    f"- 已完成测试点: `{len(rows)}` 个，其中严格 50% 命中 SLA 达标: **`{len(passing)}`** 个",
    f"- 客户端原始输出总归档: `{all_cli}`",
    f"- 单点客户端原始输出目录: `{cli_dir}/`",
    "",
    "## 1. 严格 50% 命中 SLA 达标排名（按 Output 吞吐降序）",
    "",
]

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
    lines.append(f"- **最高 Output 吞吐（纯 50% 命中）**: `{best_out['config']}` @ `C={best_out['conc']}` → Output **`{best_out['out_tput']} tok/s`**, Total `{best_out['tot_tput']} tok/s`, HIT `{best_out['hit_pct']}%`, TTFT({stat}) `{best_out['ttft_slo_ms']} ms`, TPOT({stat}) `{best_out['tpot_slo_ms']} ms`")
    if best_tot["config"] != best_out["config"] or best_tot["conc"] != best_out["conc"]:
        lines.append(f"- **最高 Total 吞吐（纯 50% 命中）**: `{best_tot['config']}` @ `C={best_tot['conc']}` → Total **`{best_tot['tot_tput']} tok/s`**, Output `{best_tot['out_tput']} tok/s`, HIT `{best_tot['hit_pct']}%`")

    m = meta_by_cfg.get(best_out["config"])
    if m and m.get("server_cmd"):
        lines += [
            "",
            "### 冠军配置一键复现命令",
            "",
            "```bash",
            f"# 1. 启动 Server ({best_out['config']}):",
            m["server_cmd"],
            "",
            f"# 2. 清空缓存 + 预热共享前缀 (DP={best_out['dp']}):",
            f"curl -s -X POST http://127.0.0.1:5684/flush_cache?timeout=60",
            f"WARMUP={best_out['dp']} NUM_PROMPTS=1 CONCURRENCY=1 DP_SIZE={best_out['dp']} CACHE_PCT=100 IN_LEN=63125 OUT_LEN=1 SKIP_FLUSH=1 MODEL=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8 bash _tmp_preflight/bench_128k_1k.sh",
            "",
            f"# 3. 正式压测 (C={best_out['conc']}, N={best_out['num_prompts']}):",
            best_out.get("client_cmd", ""),
            "```",
        ]
else:
    lines.append("> 暂无同时满足严格 50% 命中 + TTFT <= 30s + TPOT <= 50ms 的测试点。")

lines += [
    "",
    "## 2. 全部测试点明细",
    "",
    "| 配置 | DP | Chunk/r | C | N | HIT% | TTFT_mean | TTFT_med | TTFT_p90 | TPOT_mean | TPOT_p90 | Max_ITL | Out_TPUT | Tot_TPUT | SLA | 备注 | 原始输出 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
]
for r in rows:
    lines.append(
        f"| `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['conc']} | {r['num_prompts']} | "
        f"{r['hit_pct']} | {r['ttft_mean_ms']} | {r['ttft_med_ms']} | {r['ttft_p90_ms']} | "
        f"{r['tpot_mean_ms']} | {r['tpot_p90_ms']} | {r['max_itl_ms']} | "
        f"{r['out_tput']} | {r['tot_tput']} | **{r['sla_pass']}** | {r['note']} | `{r['raw_file']}` |"
    )

lines += [
    "",
    "## 3. 服务端启动与显存元信息",
    "",
    "| 配置 | 状态 | Ready(s) | max_total_tokens | avail_mem(GB) | capture_bs | 假设/说明 |",
    "|---|---|---:|---:|---:|---|---|",
]
for m in metas:
    lines.append(
        f"| `{m['config']}` | {m['status']} | {m['ready_s']} | "
        f"{m['max_total_tokens']} | {m['avail_gb']} | `{m['capture_bs']}` | {m['hypothesis']} |"
    )

open(report_path, "w").write("\n".join(lines) + "\n")
PY
}

# ---------------- 初始化输出目录 ----------------
if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$OUT" "$CLIENT_DIR"
  echo "config,dp,chunk_per_rank,conc,num_prompts,hit_pct,ttft_mean_ms,ttft_med_ms,ttft_p90_ms,tpot_mean_ms,tpot_p90_ms,max_itl_ms,out_tput,in_tput,tot_tput,req_tput,ttft_slo_ms,tpot_slo_ms,complete,sla_pass,note,raw_file,client_cmd" > "$CSV"
  echo "config,status,ready_s,max_total_tokens,avail_gb,capture_bs,hypothesis,server_cmd" > "$META_CSV"
  {
    echo "# DeepSeek-V4.1 W4A8 128K/1K（严格 50% 命中）客户端原始输出全量归档"
    echo "# 启动时间: $(date '+%F %T')  脚本版本: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo
  } > "$ALL_CLIENT_OUT"
fi

log "============================================================"
log "Round 3 严格无污染 50% 命中 决赛调优启动"
log "  脚本版本 : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "  模型路径 : $MODEL"
log "  并发阶梯 : ${CONC_LIST}（每档并发前均强制 /flush_cache + 重新预热共享前缀！）"
log "  SLA 判据 : ${SLO_STAT} TTFT<=${SLO_TTFT_MS}ms, TPOT<=${SLO_TPOT_MS}ms, ${MIN_HIT_PCT}%<=HIT<=${MAX_HIT_PCT}%"
log "  早停阈值 : C1_GATE=${C1_GATE_TTFT_MS}ms | 高并发 TTFT>${EARLY_STOP_TTFT_MS}ms 或 TPOT>${EARLY_STOP_TPOT_MS}ms"
log "  输出目录 : $OUT"
log "============================================================"
[ "$DRY_RUN" != "1" ] && stage "clean50_sweep start pid=$$ conc=[$CONC_LIST]"

TOTAL_RUN=0
RESUME_REACHED=1
[ -n "$RESUME_FROM" ] && RESUME_REACHED=0

for spec in "${CONFIG_SPECS[@]}"; do
  IFS='|' read -r CFG_NAME DP_SIZE CHUNK_PER_RANK MAX_PREFILL_TOKENS MEM_FRACTION DECODE_BS USE_OVERLAP CFG_ENV CFG_ARGS HYPOTHESIS <<< "$spec"
  if [ "$RESUME_REACHED" = "0" ]; then
    [ "$CFG_NAME" = "$RESUME_FROM" ] && RESUME_REACHED=1 || continue
  fi
  match_filter "$CFG_NAME" || continue
  TOTAL_RUN=$((TOTAL_RUN + 1))

  CHUNKED_PREFILL=$((CHUNK_PER_RANK * DP_SIZE))
  FUSED_ENV=""
  [ "$ENABLE_FUSED_GMM" = "1" ] && FUSED_ENV="SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1"
  FULL_ENV="HCCL_IF_BASE_PORT=61000 SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0 ${CFG_ENV}${FUSED_ENV:+ ${FUSED_ENV}}${GLOBAL_EXTRA_ENV:+ ${GLOBAL_EXTRA_ENV}}"
  FULL_ARGS="$CFG_ARGS"
  [ "$USE_OVERLAP" = "0" ] && FULL_ARGS="${FULL_ARGS} --disable-overlap-schedule"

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
    for C in $CONC_LIST; do
      if [ "$C" -eq 1 ]; then NP="$C1_PROMPTS"; else
        NP=$((C * WAVES))
        [ "$NP" -lt "$DP_SIZE" ] && NP="$DP_SIZE"
        [ "$NP" -gt "$MAX_PROMPTS" ] && NP="$MAX_PROMPTS"
      fi
      echo "  [DRY] C=$C N=$NP : flush_cache -> warmup(DP=$DP_SIZE,IN=$WARMUP_IN_LEN,OUT=1) -> bench(C=$C,N=$NP,CACHE=50%)"
    done
    continue
  fi

  CFG_DIR="$OUT/$CFG_NAME"
  mkdir -p "$CFG_DIR"
  SLOG="$CFG_DIR/server.log"
  stage "config=$CFG_NAME start"

  cleanup_server
  sleep 3

  log "  [1/2] 启动 server（日志: $SLOG）..."
  (
    cd "$REPO" && env \
      SKIP_PKILL=1 PORT="$PORT" VARIANT="$VARIANT" MODEL_PATH="$MODEL" \
      DP_SIZE="$DP_SIZE" CHUNKED_PREFILL="$CHUNKED_PREFILL" MAX_PREFILL_TOKENS="$MAX_PREFILL_TOKENS" \
      MEM_FRACTION="$MEM_FRACTION" DECODE_GRAPH=1 DECODE_BS="$DECODE_BS" \
      EXTRA_ENV="$FULL_ENV" EXTRA_ARGS="$FULL_ARGS" \
      bash "$HERE/run_dsv41_w4a8.sh"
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
    ERR_REASON=$(grep -oE "OutOfMemoryError|ValueError:.*|AssertionError:.*|RuntimeError:.*|EZ1008.*|EL0019.*|EI0019.*" "$SLOG" | tail -1 | tr ',' ';' | cut -c1-120)
    [ -z "$ERR_REASON" ] && ERR_REASON="startup_fail(${RES})"
    python3 - "$META_CSV" "$CFG_NAME" "FAIL:${ERR_REASON}" "$wait_s" "-" "-" "-" "$HYPOTHESIS" "$SRV_CMD_STR" <<'PY'
import csv, sys
csv.writer(open(sys.argv[1], "a", newline="")).writerow(sys.argv[2:])
PY
    stage "config=$CFG_NAME FAIL startup reason=$ERR_REASON"
    cleanup_server; render_report; continue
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
csv.writer(open(sys.argv[1], "a", newline="")).writerow(sys.argv[2:])
PY

  # 2) 严格无污染并发阶梯：每档 C 之前都 flush_cache + 重新预热共享前缀
  log "  [2/2] 开始严格 50% 命中并发阶梯: CONC_LIST=[$CONC_LIST]"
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
    WLOG="$CFG_DIR/warmup_c${C}.log"
    BLOG="$CFG_DIR/bench_c${C}.log"
    CLI_CMD_STR="WARMUP=0 NUM_PROMPTS=${NP} CONCURRENCY=${C} DP_SIZE=${DP_SIZE} CACHE_PCT=${CACHE_PCT} SKIP_FLUSH=1 MODEL=${MODEL} SLO_STAT=${SLO_STAT} bash _tmp_preflight/bench_128k_1k.sh"

    # (a) 清空上一档并发残留缓存
    FLUSH_RES=$(flush_cache_http)
    log "    --> [C=${C}, N=${NP}] flush_cache: ${FLUSH_RES}"
    sleep 2

    # (b) 干净预热共享前缀（只灌 system_prompt，question_len=0, OUT_LEN=1）
    log "    --> [C=${C}, N=${NP}] 重新预热共享前缀（DP=${DP_SIZE}, IN_LEN=${WARMUP_IN_LEN}, OUT_LEN=1）..."
    env HOST="$HOST" PORT="$PORT" MODEL="$MODEL" \
      WARMUP="$DP_SIZE" NUM_PROMPTS=1 CONCURRENCY=1 \
      DP_SIZE="$DP_SIZE" CACHE_PCT=100 IN_LEN="$WARMUP_IN_LEN" OUT_LEN=1 \
      SKIP_FLUSH=1 OUT_DIR="$CFG_DIR/bench_out" \
      bash "$HERE/bench_128k_1k.sh" > "$WLOG" 2>&1 &
    WPID=$!; wel=0; W_TIMEOUT=0
    while kill -0 "$WPID" 2>/dev/null; do
      sleep "$HB"; wel=$((wel + HB))
      last_w=$(tr '\r' '\n' < "$WLOG" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-85)
      log "      [warmup@C=${C} ${wel}s] ${last_w:-...}"
      if ! server_is_alive; then kill -9 "$WPID" 2>/dev/null || true; break; fi
      if [ "$wel" -ge "$BENCH_TIMEOUT" ]; then kill -9 "$WPID" 2>/dev/null || true; W_TIMEOUT=1; break; fi
    done
    wait "$WPID"; WRC=$?
    if [ "$WRC" -ne 0 ] || [ "$W_TIMEOUT" = "1" ] || ! server_is_alive; then
      log "    [FAIL] C=${C} 预热失败 (rc=${WRC})，结束本配置。"
      W_ERR=$(grep -oE "OutOfMemoryError|RuntimeError:.*|EZ1008.*|EL0019.*" "$SLOG" | tail -1 | tr ',' ';' | cut -c1-80)
      [ -z "$W_ERR" ] && W_ERR="warmup_failed(rc=${WRC})"
      archive_client_output "$CFG_NAME" "warmup_C${C}" "$SRV_CMD_STR" "warmup" "$WLOG" "warmup FAIL: $W_ERR"
      python3 - "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "warmup@C${C}" "1" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "-" "False" "FAIL" "$W_ERR" "${CFG_NAME}__warmup_C${C}.txt" "warmup" <<'PY'
import csv, sys
csv.writer(open(sys.argv[1], "a", newline="")).writerow(sys.argv[2:])
PY
      render_report; break
    fi

    # (c) 正式压测
    log "    --> [C=${C}, N=${NP}] 正式压测（原始输出归档至 client_outputs/${RAW_BASENAME}）..."
    stage "config=$CFG_NAME bench C=$C N=$NP start"
    env HOST="$HOST" PORT="$PORT" MODEL="$MODEL" \
      WARMUP=0 NUM_PROMPTS="$NP" CONCURRENCY="$C" \
      DP_SIZE="$DP_SIZE" CACHE_PCT="$CACHE_PCT" \
      SKIP_FLUSH=1 SLO_STAT="$SLO_STAT" \
      SLO_TTFT_MS="$SLO_TTFT_MS" SLO_TPOT_MS="$SLO_TPOT_MS" \
      OUT_DIR="$CFG_DIR/bench_out" \
      bash "$HERE/bench_128k_1k.sh" > "$BLOG" 2>&1 &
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

    STOP_DECISION=$(python3 - "$BLOG" "$CSV" "$CFG_NAME" "$DP_SIZE" "$CHUNK_PER_RANK" "$C" "$NP" \
      "$SLO_STAT" "$SLO_TTFT_MS" "$SLO_TPOT_MS" "$MIN_HIT_PCT" "$MAX_HIT_PCT" \
      "$C1_GATE_TTFT_MS" "$EARLY_STOP_TTFT_MS" "$EARLY_STOP_TPOT_MS" \
      "$BRC" "$BTIMEOUT" "$SRV_ALIVE_AFTER" "$SLOG" "$RAW_BASENAME" "$CLI_CMD_STR" <<'PY'
import csv, json, math, os, re, sys

(blog, csv_path, cfg, dp, chunk_r, conc, np_str,
 stat, slo_ttft, slo_tpot, min_hit, max_hit,
 c1_gate, es_ttft, es_tpot,
 brc, btimeout, srv_alive, slog, raw_file, cli_cmd) = sys.argv[1:22]

conc_i = int(conc)
slo_ttft, slo_tpot, min_hit, max_hit = float(slo_ttft), float(slo_tpot), float(min_hit), float(max_hit)
c1_gate, es_ttft, es_tpot = float(c1_gate), float(es_ttft), float(es_tpot)

def fmt(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) and math.isfinite(v) else "-"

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
        m = re.findall(r"(OutOfMemoryError|RuntimeError:[^\n]{0,80}|EZ1008[^\n]{0,60}|EL0019[^\n]{0,60})", open(slog, errors="replace").read())
        if m: err = m[-1].replace(",", ";")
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
            r = json.loads([l for l in open(paths[-1]) if l.strip()][-1])
            cr = r.get("cache_report") or {}
            hit = cr.get("cache_hit_rate_pct")
            ttft_mean, ttft_med, ttft_p90 = r.get("mean_ttft_ms"), r.get("median_ttft_ms"), r.get("p90_ttft_ms")
            tpot_mean, tpot_p90 = r.get("mean_tpot_ms"), r.get("p90_tpot_ms")
            max_itl = r.get("max_itl_ms")
            if max_itl is None:
                m_itl = re.search(r"Max ITL \(ms\):\s*([0-9.]+)", txt)
                if m_itl: max_itl = float(m_itl.group(1))
            out_tput, in_tput = r.get("output_throughput"), r.get("input_throughput")
            tot_tput = r.get("total_token_throughput")
            if tot_tput is None and isinstance(out_tput, (int, float)) and isinstance(in_tput, (int, float)):
                tot_tput = out_tput + in_tput
            req_tput = r.get("request_throughput")
            ttft_slo, tpot_slo = r.get(f"{stat}_ttft_ms"), r.get(f"{stat}_tpot_ms")

            olens = r.get("output_lens") or []
            errs = [e for e in (r.get("errors") or []) if e]
            ok_complete = (len(olens) > 0 and len(errs) == 0 and int(brc) == 0)

            hit_ok = isinstance(hit, (int, float)) and (min_hit <= hit <= max_hit)
            ttft_ok = isinstance(ttft_slo, (int, float)) and ttft_slo <= slo_ttft
            tpot_ok = isinstance(tpot_slo, (int, float)) and tpot_slo <= slo_tpot
            sla_ok = ok_complete and hit_ok and ttft_ok and tpot_ok

            notes = []
            if not ok_complete: notes.append(f"incomplete(rc={brc},err={len(errs)})")
            if isinstance(hit, (int, float)) and hit < min_hit: notes.append(f"low_hit({hit:.1f}%)")
            if isinstance(hit, (int, float)) and hit > max_hit: notes.append(f"cache_polluted({hit:.1f}%)")
            if isinstance(ttft_slo, (int, float)) and not ttft_ok: notes.append("TTFT_over")
            if isinstance(tpot_slo, (int, float)) and not tpot_ok: notes.append("TPOT_over")

            row.update({
                "hit_pct": fmt(hit, 1),
                "ttft_mean_ms": fmt(ttft_mean, 1), "ttft_med_ms": fmt(ttft_med, 1), "ttft_p90_ms": fmt(ttft_p90, 1),
                "tpot_mean_ms": fmt(tpot_mean, 2), "tpot_p90_ms": fmt(tpot_p90, 2), "max_itl_ms": fmt(max_itl, 1),
                "out_tput": fmt(out_tput, 2), "in_tput": fmt(in_tput, 1), "tot_tput": fmt(tot_tput, 1), "req_tput": fmt(req_tput, 4),
                "ttft_slo_ms": fmt(ttft_slo, 1), "tpot_slo_ms": fmt(tpot_slo, 2),
                "complete": str(ok_complete), "sla_pass": "PASS" if sla_ok else "FAIL",
                "note": ";".join(notes) if notes else "OK",
            })

            if not ok_complete: stop_reason = "STOP:incomplete"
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
csv.DictWriter(open(csv_path, "a", newline=""), fieldnames=fieldnames).writerow(row)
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
      log "    [早停] ${DECISION}，切换下一配置。"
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
  stage "clean50_sweep complete total_configs=$TOTAL_RUN"
  log "============================================================"
  log "Round 3 全部 ${TOTAL_RUN} 组严格 50% 命中压测完成！"
  log "  可读排名报告 MD   : $REPORT"
  log "  原始汇总 CSV      : $CSV"
  log "  客户端原始总归档  : $ALL_CLIENT_OUT"
  log "  单点原始输出目录  : $CLIENT_DIR"
  log "============================================================"
  echo
  cat "$REPORT"
fi
