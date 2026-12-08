#!/usr/bin/env bash
# =============================================================================
# sweep_pure_p_cp16.sh  (not part of the PR)
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1 W4A8 — DP=1 CP=16 Zigzag 双任务冲顶扫参
#
# 双任务目标（严格 0% 缓存命中，全量留存客户端原始输出）：
#   Phase 1：纯P 16K/1, 0% 命中, mean TTFT <= 2000ms (2s) → 扫 CHUNK=24K/36K/52K/72K × overlap(关/开) × C=1..8
#   Phase 2：纯P 64K/1, 0% 命中, mean TTFT <= 8000ms (8s) → 扫 CHUNK=24K/36K/48K/72K × overlap(关/开) × C=1..6
#   Phase 3：用胜出冠军配置自动起服跑 GSM8K 精度核验（默认 LIMIT=100, BS=8，可设 SKIP_GSM8K=1 跳过）
#
# 产物目录：$MASTER_OUT (默认 /tmp/sweep_pure_p_cp16_MMDD_HHMMSS)
#   $MASTER_OUT/SUMMARY.md                      — 双任务总榜 + 双冠军一键复现命令 + GSM8K 精度
#   $MASTER_OUT/16k_ttft2s/report.md & results.csv & all_client_outputs.txt & client_outputs/*.txt
#   $MASTER_OUT/64k_ttft8s/report.md & results.csv & all_client_outputs.txt & client_outputs/*.txt
#   $MASTER_OUT/champion_gsm8k.log              — 冠军配置 GSM8K 完整评测输出
#
# 常用用法：
#   # 1. 干跑检查全部 16 组配置命令（2 秒）
#   DRY_RUN=1 bash _tmp_preflight/sweep_pure_p_cp16.sh
#
#   # 2. 后台全量跑完双任务 + 冠军 GSM8K（预计 45 ~ 75 分钟）
#   nohup bash _tmp_preflight/sweep_pure_p_cp16.sh > /tmp/sweep_cp16.log 2>&1 &
#   tail -f /tmp/sweep_cp16.log
#
#   # 3. 仅跑 16K / 仅跑 64K / 跳过 GSM8K
#   SKIP_64K=1 bash _tmp_preflight/sweep_pure_p_cp16.sh
#   SKIP_16K=1 bash _tmp_preflight/sweep_pure_p_cp16.sh
#   SKIP_GSM8K=1 bash _tmp_preflight/sweep_pure_p_cp16.sh
# =============================================================================
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

DRY_RUN=${DRY_RUN:-0}
SKIP_16K=${SKIP_16K:-0}
SKIP_64K=${SKIP_64K:-0}
SKIP_GSM8K=${SKIP_GSM8K:-0}
GSM8K_LIMIT=${GSM8K_LIMIT:-100}
GSM8K_BS=${GSM8K_BS:-8}
GSM8K_DATASET_DIR=${GSM8K_DATASET_DIR:-/home/a00821909/gsm8k}
PORT=${PORT:-5684}
CONFIG_FILTER_16K=${CONFIG_FILTER_16K:-""}
CONFIG_FILTER_64K=${CONFIG_FILTER_64K:-""}

MASTER_OUT=${MASTER_OUT:-/tmp/sweep_pure_p_cp16_$(date +%m%d_%H%M%S)}
OUT_16K="$MASTER_OUT/16k_ttft2s"
OUT_64K="$MASTER_OUT/64k_ttft8s"
SUMMARY="$MASTER_OUT/SUMMARY.md"
GSM8K_LOG="$MASTER_OUT/champion_gsm8k.log"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

cleanup_npu() {
  pkill -9 -f "sglang\.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
}

render_summary() {
  [ "$DRY_RUN" = "1" ] && return 0
  python3 - "$SUMMARY" "$OUT_16K" "$OUT_64K" "$REPO" "$GSM8K_LOG" <<'PY'
import csv, math, os, subprocess, sys, time

summary_path, out_16k, out_64k, repo_dir, gsm8k_log = sys.argv[1:6]

def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None

def load_task(title, out_dir, slo_ms):
    csv_p = os.path.join(out_dir, "results.csv")
    meta_p = os.path.join(out_dir, "server_meta.csv")
    rep_p = os.path.join(out_dir, "report.md")
    cli_dir = os.path.join(out_dir, "client_outputs")
    all_cli = os.path.join(out_dir, "all_client_outputs.txt")
    rows = list(csv.DictReader(open(csv_p, newline=""))) if os.path.exists(csv_p) else []
    metas = list(csv.DictReader(open(meta_p, newline=""))) if os.path.exists(meta_p) else []
    meta_by_cfg = {m["config"]: m for m in metas}
    passing = [r for r in rows if r.get("sla_pass") == "PASS"]
    passing.sort(key=lambda r: fnum(r.get("in_tput")) or -1.0, reverse=True)
    valid = [r for r in rows if fnum(r.get("ttft_slo_ms")) is not None]
    valid.sort(key=lambda r: fnum(r.get("ttft_slo_ms")))

    lines = [
        f"## {title}",
        "",
        f"- 详细报告: `{rep_p}`",
        f"- 原始客户端归档: `{all_cli}`（单点目录: `{cli_dir}/`）",
        f"- 已测点数: `{len(rows)}`，SLA 达标（TTFT <= `{slo_ms}ms` & HIT <= 5%）: **`{len(passing)}`**",
        "",
    ]
    if passing:
        lines.append("| 排名 | 配置 | Chunk | 并发 C | HIT% | TTFT_mean (ms) | TTFT_p90 (ms) | **Input TPUT (tok/s)** | **Req/s** | 原始输出文件 |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for i, r in enumerate(passing[:15], 1):
            lines.append(
                f"| {i} | `{r['config']}` | {r['chunk_per_rank']} | {r['conc']} | "
                f"{r['hit_pct']} | {r['ttft_slo_ms']} | {r['ttft_p90_ms']} | "
                f"**{r['in_tput']}** | **{r['req_tput']}** | `{r['raw_file']}` |"
            )
        best = passing[0]
        m = meta_by_cfg.get(best["config"], {})
        lines += [
            "",
            f"- **冠军**: `{best['config']}` @ `C={best['conc']}` → Input **`{best['in_tput']} tok/s`** (`{best['req_tput']} req/s`), TTFT **`{best['ttft_slo_ms']} ms`** (P90 `{best['ttft_p90_ms']} ms`), 原始文件: `{cli_dir}/{best['raw_file']}`",
            "",
            "```bash",
            f"# Server ({best['config']}):",
            m.get("server_cmd", ""),
            "",
            f"# Client (C={best['conc']}, N={best['num_prompts']}):",
            best.get("client_cmd", ""),
            "```",
        ]
    elif valid:
        lines.append(f"> 暂无满足 TTFT <= `{slo_ms}ms` 的测试点，以下为最接近目标的前 5 个单点：")
        lines.append("")
        lines.append("| 配置 | Chunk | 并发 C | HIT% | TTFT_mean (ms) | Input TPUT (tok/s) | Req/s | 原始输出文件 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in valid[:5]:
            lines.append(
                f"| `{r['config']}` | {r['chunk_per_rank']} | {r['conc']} | "
                f"{r['hit_pct']} | **{r['ttft_slo_ms']}** | {r['in_tput']} | {r['req_tput']} | `{r['raw_file']}` |"
            )
    else:
        lines.append("> 尚未开始或暂无有效测试点。")

    fails = [m for m in metas if m.get("status", "").startswith("FAIL")]
    w_fails = [r for r in rows if r.get("conc") == "warmup" and r.get("sla_pass") == "FAIL"]
    if fails or w_fails:
        lines += ["", "**失败组摘要**:"]
        for m in fails:
            lines.append(f"- `{m['config']}` (startup): `{m['status']}`")
        for r in w_fails:
            lines.append(f"- `{r['config']}` (warmup): `{r['note']}`")
    lines.append("")
    return lines

try:
    git_rev = subprocess.check_output(
        ["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"],
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
except Exception:
    git_rev = "unknown"

doc = [
    "# DeepSeek-V4.1 W4A8 纯P CP16 双任务冲顶报告（16K/1 < 2s & 64K/1 < 8s）",
    "",
    f"- 更新时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- 代码版本: `{git_rev}`",
    f"- 总输出目录: `{os.path.dirname(summary_path)}`",
    "",
]
doc += load_task("任务一：纯P 16K/1（0% 命中，TTFT avg <= 2000ms）", out_16k, 2000)
doc += load_task("任务二：纯P 64K/1（0% 命中，TTFT avg <= 8000ms）", out_64k, 8000)

if os.path.exists(gsm8k_log):
    txt = open(gsm8k_log, errors="replace").read()
    tail = "\n".join(txt.splitlines()[-35:])
    doc += [
        "## 冠军配置 GSM8K 精度核验",
        "",
        f"- 完整评测日志: `{gsm8k_log}`",
        "",
        "```text",
        tail,
        "```",
        "",
    ]

open(summary_path, "w").write("\n".join(doc) + "\n")
PY
}

pick_champion_server_cmd() {
  python3 - "$OUT_16K" "$OUT_64K" <<'PY'
import csv, math, os, sys

def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else -1.0
    except Exception:
        return -1.0

for out_dir in sys.argv[1:]:
    csv_p = os.path.join(out_dir, "results.csv")
    meta_p = os.path.join(out_dir, "server_meta.csv")
    if not (os.path.exists(csv_p) and os.path.exists(meta_p)):
        continue
    rows = [r for r in csv.DictReader(open(csv_p, newline="")) if r.get("sla_pass") == "PASS"]
    if not rows:
        continue
    rows.sort(key=lambda r: fnum(r.get("in_tput")), reverse=True)
    best_cfg = rows[0]["config"]
    metas = {m["config"]: m for m in csv.DictReader(open(meta_p, newline=""))}
    cmd = metas.get(best_cfg, {}).get("server_cmd", "").strip()
    if cmd:
        print(f"{best_cfg}\t{cmd}")
        sys.exit(0)
PY
}

run_champion_gsm8k() {
  if [ "$DRY_RUN" = "1" ]; then
    log "[DRY] Phase 3: 冠军起服后运行 LIMIT=$GSM8K_LIMIT EVAL_BATCH_SIZE=$GSM8K_BS DATASET_DIR=$GSM8K_DATASET_DIR bash $HERE/eval_gsm8k.sh"
    return 0
  fi

  local picked
  picked=$(pick_champion_server_cmd)
  if [ -z "$picked" ]; then
    log "[WARN] 未找到 SLA 达标冠军配置，跳过 GSM8K 核验。"
    return 0
  fi

  local champ_cfg champ_cmd
  champ_cfg=$(printf '%s' "$picked" | cut -f1)
  champ_cmd=$(printf '%s' "$picked" | cut -f2-)
  log ""
  log ">>>>>>>>>> [Phase 3/3] 冠军配置 GSM8K 精度核验 ($champ_cfg, LIMIT=$GSM8K_LIMIT) <<<<<<<<<<"

  if ! command -v evalscope >/dev/null 2>&1; then
    log "[WARN] 容器内未安装 evalscope，跳过 GSM8K（不影响 Phase 1/2 扫参数据）。"
    echo "[SKIP] evalscope not found in PATH" > "$GSM8K_LOG"
    return 0
  fi
  if [ ! -d "$GSM8K_DATASET_DIR" ] || [ -z "$(ls -A "$GSM8K_DATASET_DIR" 2>/dev/null)" ]; then
    log "[WARN] 未找到 GSM8K 数据集目录 ($GSM8K_DATASET_DIR)，跳过 GSM8K。"
    echo "[SKIP] GSM8K dataset not found at $GSM8K_DATASET_DIR" > "$GSM8K_LOG"
    return 0
  fi

  cleanup_npu
  sleep 2
  local slog="$MASTER_OUT/champion_gsm8k_server.log"
  log "  启动冠军服务: $champ_cfg (日志: $slog)"
  log "  命令: $champ_cmd"

  bash -c "$champ_cmd" > "$slog" 2>&1 &
  local srv_pid=$!

  local elapsed=0 ready=0
  while [ "$elapsed" -lt 420 ]; do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      log "  冠军服务 ready (${elapsed}s)"
      ready=1
      break
    fi
    if ! kill -0 "$srv_pid" 2>/dev/null; then
      log "  [FAIL] 冠军服务提前退出 (${elapsed}s)，日志尾部："
      tail -30 "$slog"
      echo "[FAIL] Champion server exited early before GSM8K" > "$GSM8K_LOG"
      return 1
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    [ $((elapsed % 30)) -eq 0 ] && log "  [${elapsed}s] 等冠军服务 ready..."
  done

  if [ "$ready" != "1" ]; then
    log "  [FAIL] 冠军服务启动超时，跳过 GSM8K。"
    echo "[FAIL] Champion server startup timeout" > "$GSM8K_LOG"
    cleanup_npu
    return 1
  fi

  log "  运行 GSM8K (LIMIT=$GSM8K_LIMIT, EVAL_BATCH_SIZE=$GSM8K_BS)..."
  (
    cd "$MASTER_OUT"
    API_URL="http://127.0.0.1:${PORT}/v1" \
    MODEL_NAME="${champ_cfg}" \
    LIMIT="$GSM8K_LIMIT" \
    EVAL_BATCH_SIZE="$GSM8K_BS" \
    DATASET_DIR="$GSM8K_DATASET_DIR" \
      bash "$HERE/eval_gsm8k.sh"
  ) 2>&1 | tee "$GSM8K_LOG"

  cleanup_npu
  sleep 2
  log "<<<<<<<<<< [Phase 3/3] 冠军 GSM8K 核验结束: $GSM8K_LOG <<<<<<<<<<"
}

[ "$DRY_RUN" != "1" ] && mkdir -p "$MASTER_OUT"

log "========================================================================"
log "DeepSeek-V4.1 W4A8 纯P CP16 双任务冲顶扫参启动"
log "  代码版本   : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "  总输出目录 : $MASTER_OUT"
log "  Phase 1    : 16K/1, 0%命中, TTFT <= 2000ms (8组: 24K/36K/52K/72K × ovl) -> $OUT_16K"
log "  Phase 2    : 64K/1, 0%命中, TTFT <= 8000ms (8组: 24K/36K/48K/72K × ovl) -> $OUT_64K"
log "  Phase 3    : 冠军配置 GSM8K 精度核验 (LIMIT=$GSM8K_LIMIT, SKIP_GSM8K=$SKIP_GSM8K)"
log "========================================================================"

if [ "$SKIP_16K" != "1" ]; then
  log ""
  log ">>>>>>>>>> [Phase 1/3] 启动任务一：16K/1 (CP16, 0%命中, TTFT <= 2000ms) <<<<<<<<<<"
  MATRIX=16k_cp16 \
  IN_LEN=16384 OUT_LEN=1 GRAPH_MAX_SEQ=81920 PORT="$PORT" \
  CONC_LIST="1 2 3 4 5 6 8" C1_PROMPTS=5 WAVES=3 MAX_PROMPTS=24 \
  SLO_STAT=mean SLO_TTFT_MS=2000 MAX_HIT_PCT=5 \
  C1_GATE_TTFT_MS=2200 EARLY_STOP_TTFT_MS=2800 \
  WARMUP_TIMEOUT=240 BENCH_TIMEOUT=480 \
  CONFIG_FILTER="$CONFIG_FILTER_16K" \
  DRY_RUN="$DRY_RUN" \
  OUT="$OUT_16K" \
    bash "$HERE/sweep_pure_p_16k.sh" || log "[WARN] Phase 1 exited non-zero, continuing to Phase 2..."
  render_summary
  log "<<<<<<<<<< [Phase 1/3] 任务一结束，总报告已更新: $SUMMARY <<<<<<<<<<"
fi

if [ "$SKIP_64K" != "1" ]; then
  log ""
  log ">>>>>>>>>> [Phase 2/3] 启动任务二：64K/1 (CP16, 0%命中, TTFT <= 8000ms) <<<<<<<<<<"
  MATRIX=64k_cp16 \
  IN_LEN=65536 OUT_LEN=1 GRAPH_MAX_SEQ=81920 PORT="$PORT" \
  CONC_LIST="1 2 3 4 5 6" C1_PROMPTS=3 WAVES=2 MAX_PROMPTS=12 \
  SLO_STAT=mean SLO_TTFT_MS=8000 MAX_HIT_PCT=5 \
  C1_GATE_TTFT_MS=8500 EARLY_STOP_TTFT_MS=10500 \
  WARMUP_TIMEOUT=360 BENCH_TIMEOUT=720 \
  CONFIG_FILTER="$CONFIG_FILTER_64K" \
  DRY_RUN="$DRY_RUN" \
  OUT="$OUT_64K" \
    bash "$HERE/sweep_pure_p_16k.sh" || log "[WARN] Phase 2 exited non-zero."
  render_summary
  log "<<<<<<<<<< [Phase 2/3] 任务二结束，总报告已更新: $SUMMARY <<<<<<<<<<"
fi

if [ "$SKIP_GSM8K" != "1" ]; then
  run_champion_gsm8k || log "[WARN] Phase 3 GSM8K exited non-zero."
fi

if [ "$DRY_RUN" != "1" ]; then
  cleanup_npu
  render_summary
  log ""
  log "========================================================================"
  log "CP16 双任务冲顶扫参全部完成！汇总报告：$SUMMARY"
  log "========================================================================"
  cat "$SUMMARY"
fi
