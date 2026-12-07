#!/usr/bin/env bash
# =============================================================================
# sweep_pure_p_overnight.sh
# Ascend NPU A3 (8卡16die) DeepSeek-V4.1 W4A8 — 10小时过夜双任务纯P全自动调优
#
# 双任务目标（严格 0% 缓存命中，全量留存客户端原始输出）：
#   任务一：纯P 16K/1, 0% 命中, mean TTFT <= 2000ms (2s)  → 最大化 Input tok/s & QPS（11组）
#   任务二：纯P 64K/1, 0% 命中, mean TTFT <= 8000ms (8s)  → 最大化 Input tok/s & QPS（11组）
#
# 预计总耗时：约 4.5 ~ 6.5 小时（10 小时窗口内留足余量，跑完自动释放全部 NPU 卡）。
#
# 产物目录：$MASTER_OUT (默认 /tmp/sweep_pure_p_overnight_MMDD_HHMMSS)
#   $MASTER_OUT/SUMMARY.md                    — 双任务总榜 + 双冠军一键复现命令 + 原始文件路径
#   $MASTER_OUT/16k_ttft2s/report.md          — 任务一完整排名报告
#   $MASTER_OUT/16k_ttft2s/all_client_outputs.txt & client_outputs/*.txt
#   $MASTER_OUT/64k_ttft8s/report.md          — 任务二完整排名报告
#   $MASTER_OUT/64k_ttft8s/all_client_outputs.txt & client_outputs/*.txt
#
# 常用用法：
#   # 1. 本地/远端干跑检查全部 22 组命令（2 秒）
#   DRY_RUN=1 bash _tmp_preflight/sweep_pure_p_overnight.sh
#
#   # 2. NPU 机器后台过夜跑完双任务
#   nohup bash _tmp_preflight/sweep_pure_p_overnight.sh > /tmp/sweep_overnight.log 2>&1 &
#   tail -f /tmp/sweep_overnight.log
# =============================================================================
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

DRY_RUN=${DRY_RUN:-0}
SKIP_16K=${SKIP_16K:-0}
SKIP_64K=${SKIP_64K:-0}
CONFIG_FILTER_16K=${CONFIG_FILTER_16K:-""}
CONFIG_FILTER_64K=${CONFIG_FILTER_64K:-""}

MASTER_OUT=${MASTER_OUT:-/tmp/sweep_pure_p_overnight_$(date +%m%d_%H%M%S)}
OUT_16K="$MASTER_OUT/16k_ttft2s"
OUT_64K="$MASTER_OUT/64k_ttft8s"
SUMMARY="$MASTER_OUT/SUMMARY.md"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

render_summary() {
  [ "$DRY_RUN" = "1" ] && return 0
  python3 - "$SUMMARY" "$OUT_16K" "$OUT_64K" "$REPO" <<'PY'
import csv, math, os, subprocess, sys, time

summary_path, out_16k, out_64k, repo_dir = sys.argv[1:5]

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
        lines.append("| 排名 | 配置 | DP | Chunk/r | 并发 C | HIT% | TTFT(mean) ms | TTFT_p90 ms | **Input TPUT (tok/s)** | **Req/s** | 原始输出文件 |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for i, r in enumerate(passing[:10], 1):
            lines.append(
                f"| {i} | `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['conc']} | "
                f"{r['hit_pct']} | {r['ttft_slo_ms']} | {r['ttft_p90_ms']} | "
                f"**{r['in_tput']}** | **{r['req_tput']}** | `{r['raw_file']}` |"
            )
        best = passing[0]
        m = meta_by_cfg.get(best["config"], {})
        lines += [
            "",
            f"- **冠军**: `{best['config']}` @ `C={best['conc']}` → Input **`{best['in_tput']} tok/s`** (`{best['req_tput']} req/s`), TTFT **`{best['ttft_slo_ms']} ms`**, 原始文件: `{cli_dir}/{best['raw_file']}`",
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
        lines.append("| 配置 | DP | Chunk/r | 并发 C | HIT% | TTFT(mean) ms | Input TPUT (tok/s) | Req/s | 原始输出文件 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in valid[:5]:
            lines.append(
                f"| `{r['config']}` | {r['dp']} | {r['chunk_per_rank']} | {r['conc']} | "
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
    "# DeepSeek-V4.1 W4A8 纯P 过夜双任务总报告（16K/1 < 2s & 64K/1 < 8s）",
    "",
    f"- 更新时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- 脚本版本: `{git_rev}`",
    f"- 总输出目录: `{os.path.dirname(summary_path)}`",
    "",
]
doc += load_task("任务一：纯P 16K/1（0% 命中，TTFT avg <= 2000ms）", out_16k, 2000)
doc += load_task("任务二：纯P 64K/1（0% 命中，TTFT avg <= 8000ms）", out_64k, 8000)
open(summary_path, "w").write("\n".join(doc) + "\n")
PY
}

[ "$DRY_RUN" != "1" ] && mkdir -p "$MASTER_OUT"

log "========================================================================"
log "DeepSeek-V4.1 W4A8 纯P 过夜双任务自动调优启动"
log "  脚本版本   : $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "  总输出目录 : $MASTER_OUT"
log "  任务一     : 16K/1, 0%命中, TTFT <= 2000ms (10组) -> $OUT_16K"
log "  任务二     : 64K/1, 0%命中, TTFT <= 8000ms (10组) -> $OUT_64K"
log "========================================================================"

if [ "$SKIP_16K" != "1" ]; then
  log ""
  log ">>>>>>>>>> [Phase 1/2] 启动任务一：16K/1, 0%命中, TTFT <= 2000ms <<<<<<<<<<"
  MATRIX=16k_overnight \
  IN_LEN=16384 OUT_LEN=1 GRAPH_MAX_SEQ=32768 \
  CONC_LIST="1 2 3 4 6 8 12" C1_PROMPTS=5 WAVES=2 MAX_PROMPTS=32 \
  SLO_STAT=mean SLO_TTFT_MS=2000 MAX_HIT_PCT=5 \
  C1_GATE_TTFT_MS=4000 EARLY_STOP_TTFT_MS=6000 \
  WARMUP_TIMEOUT=240 BENCH_TIMEOUT=480 \
  CONFIG_FILTER="$CONFIG_FILTER_16K" \
  DRY_RUN="$DRY_RUN" \
  OUT="$OUT_16K" \
    bash "$HERE/sweep_pure_p_16k.sh" || log "[WARN] Phase 1 exited non-zero, continuing to Phase 2..."
  render_summary
  log "<<<<<<<<<< [Phase 1/2] 任务一结束，总报告已更新: $SUMMARY <<<<<<<<<<"
fi

if [ "$SKIP_64K" != "1" ]; then
  log ""
  log ">>>>>>>>>> [Phase 2/2] 启动任务二：64K/1, 0%命中, TTFT <= 8000ms <<<<<<<<<<"
  MATRIX=64k_overnight \
  IN_LEN=65536 OUT_LEN=1 GRAPH_MAX_SEQ=81920 \
  CONC_LIST="1 2 3 4 6 8" C1_PROMPTS=3 WAVES=2 MAX_PROMPTS=24 \
  SLO_STAT=mean SLO_TTFT_MS=8000 MAX_HIT_PCT=5 \
  C1_GATE_TTFT_MS=16000 EARLY_STOP_TTFT_MS=20000 \
  WARMUP_TIMEOUT=360 BENCH_TIMEOUT=720 \
  CONFIG_FILTER="$CONFIG_FILTER_64K" \
  DRY_RUN="$DRY_RUN" \
  OUT="$OUT_64K" \
    bash "$HERE/sweep_pure_p_16k.sh" || log "[WARN] Phase 2 exited non-zero."
  render_summary
  log "<<<<<<<<<< [Phase 2/2] 任务二结束，总报告已更新: $SUMMARY <<<<<<<<<<"
fi

if [ "$DRY_RUN" != "1" ]; then
  render_summary
  log ""
  log "========================================================================"
  log "过夜双任务全部完成！汇总报告：$SUMMARY"
  log "========================================================================"
  cat "$SUMMARY"
fi
