#!/usr/bin/env bash
# =============================================================================
# sweep_pure_p_20261215.sh  (not part of the PR)
# Ascend/sglang release/20261215 (零代码修改) DeepSeek-V4.1 W4A8 纯P双任务扫参
#
# 参考同事 pure-p-a3-b060-portable 压测口径（steady_state_serving + 精确输入长度 +
# 0% 缓存命中 + server-info.json 校验 + 全场/稳态/单卡8张折算），同时扩展多并发冲顶：
#   任务一：纯P 16K/1（精确 16384 input, 1 output, 0% 命中），硬 SLA: mean TTFT <= 2000ms
#   任务二：纯P 64K/1（精确 65536 input, 1 output, 0% 命中），硬 SLA: mean TTFT <= 8000ms
#
# 特性：
#   - 共享配置单次起服依次测 16K 与 64K（radix=OFF 零缓存残留），省 ~15 分钟起服时间
#   - 完整保留每个测试点原始客户端输出（Serving Benchmark Result + Steady-State Result）
#   - 严格校验 completed / failures==0 / input_lens / output_lens / cached_tokens==0
#   - 扫参结束后自动用胜出冠军配置跑一轮正式样本量复测（16K: N=24, 64K: N=12，含 C=1 对照）
#   - 总报告 SUMMARY.md < 25KB，可直接回传（远小于 600KB 限制）
#
# 常用用法：
#   # 1. 本地/NPU 干跑检查全部配置与命令（2 秒）
#   DRY_RUN=1 bash sweep_pure_p_20261215.sh
#
#   # 2. 后台全量执行双任务扫参 + 冠军正式样本复测（预计 45 ~ 65 分钟）
#   nohup bash sweep_pure_p_20261215.sh > /tmp/sweep_20261215.log 2>&1 &
#   tail -f /tmp/sweep_20261215.log
#
#   # 3. 仅测部分配置 / 跳过 16K / 跳过 64K / 跳过正式复测
#   ONLY_CFGS="C01_cp16_il_64k_noovl C02_cp16_il_64k_ms" bash sweep_pure_p_20261215.sh
#   SKIP_64K=1 bash sweep_pure_p_20261215.sh
#   SKIP_FORMAL=1 bash sweep_pure_p_20261215.sh
# =============================================================================
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=${REPO_DIR:-/home/a00821909/sglang}
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
PORT=${PORT:-31090}

DRY_RUN=${DRY_RUN:-0}
SKIP_16K=${SKIP_16K:-0}
SKIP_64K=${SKIP_64K:-0}
SKIP_FORMAL=${SKIP_FORMAL:-0}
ONLY_CFGS=${ONLY_CFGS:-}
READY_TIMEOUT=${READY_TIMEOUT:-600}
BENCH_TIMEOUT_16K=${BENCH_TIMEOUT_16K:-480}
BENCH_TIMEOUT_64K=${BENCH_TIMEOUT_64K:-900}

# 并发阶梯（同时包含 C=1 对齐同事基准，以及 C=2..6 冲高吞吐）
CONC_16K=${CONC_16K:-"1 2 3 4 5 6"}
CONC_64K=${CONC_64K:-"1 2 3 4"}
SLA_16K_MS=${SLA_16K_MS:-2000}
SLA_64K_MS=${SLA_64K_MS:-8000}
STOP_16K_MS=${STOP_16K_MS:-3200}
STOP_64K_MS=${STOP_64K_MS:-11500}

# 同事 test.sh 同源种子
SEED_16K=${SEED_16K:-6120116}
SEED_64K=${SEED_64K:-6120164}

TS=$(date +%m%d_%H%M%S)
OUT_DIR=${OUT_DIR:-/tmp/sweep_pure_p_20261215_${TS}}

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT_DIR/16k/client_outputs" "$OUT_DIR/64k/client_outputs" "$OUT_DIR/formal"
  set +u
  for f in /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
           /usr/local/Ascend/nnal/atb/set_env.sh; do
    [[ -f "$f" ]] && source "$f"
  done
  set -u
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY SGLANG_IS_IN_CI
  export PYTHONPATH="$REPO_DIR/python${PYTHONPATH:+:$PYTHONPATH}"
  export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
fi

ts() { date '+%H:%M:%S'; }
log() { echo "[$(ts)] $*"; }

# ---- 配置矩阵 ----
# 格式:
#   NAME|TASKS|DP|CP|CP_STRAT|CHUNK_R|SWA|MEM|KV|OVERLAP|MULTI_STREAM|HBUF|HYPOTHESIS
# 说明:
#   TASKS: "16k,64k" 或 "16k"
#   OVERLAP: 0=关闭(--disable-overlap-schedule), 1=开启
CONFIGS=(
  "C01_cp16_il_64k_noovl|16k,64k|1|16|interleave|65536|0.51|0.82|262144|0|0|400|锚点：同事fused同源参数(CP16 interleave + 64K单步 + ascend_ops alltoallv + FUSED_GMM)"
  "C02_cp16_il_64k_ms|16k,64k|1|16|interleave|65536|0.51|0.82|262144|0|1|400|多流并行：开启 SGLANG_NPU_USE_MULTI_STREAM=1，把 shared_experts 放到 alt_stream 与 MoE 重叠"
  "C03_cp16_il_64k_ovl|16k,64k|1|16|interleave|65536|0.51|0.82|262144|1|0|400|调度重叠：64K分块 + 开启 overlap schedule（不传 --disable-overlap-schedule）"
  "C04_cp16_il_32k_noovl|16k,64k|1|16|interleave|32768|0.51|0.82|262144|0|0|400|32K分块：16K可2条合批、64K精确2步(32K+32K)，峰值显存更低，探索更高并发"
  "C05_cp16_il_32k_ovl|16k,64k|1|16|interleave|32768|0.51|0.82|262144|1|0|400|32K分块+overlap：此前64K冠亚军范式(2步chunk+overlap)，核验 release/20261215 表现"
  "C06_cp16_zz_64k_noovl|16k,64k|1|16|zigzag|65536|0.51|0.82|262144|0|0|400|CP策略A/B：zigzag 对比 interleave（#1516 原生路径，核验哪种切分在 A3 更快）"
  "C07_dp2_cp8_il_32k_noovl|16k,64k|2|8|interleave|32768|0.51|0.82|262144|0|0|640|DP2+CP8探索：#1516修复了DP>1+CP>1 Engram gather，测试双CP8独立组在高并发下是否反超"
  "C08_cp16_il_48k_noovl|16k|1|16|interleave|49152|0.51|0.82|262144|0|0|400|16K专项：48K精确3×16K合批（对照此前48K-52K在C=3/4拿第一的表现）"
  "C09_cp16_il_16k_noovl|16k|1|16|interleave|16384|0.51|0.82|262144|0|0|400|16K专项：16K单条步长，最小单步抖动与最低P90/P95 TTFT基线"
)

want_cfg() {
  local name=$1
  if [[ -z "$ONLY_CFGS" ]]; then return 0; fi
  for c in $ONLY_CFGS; do
    [[ "$c" == "$name" ]] && return 0
  done
  return 1
}

# ---- 清理函数 ----
SERVER_PID=""
cleanup_server() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
  pkill -f "sglang\.launch_server.*--port[= ]${PORT}" 2>/dev/null || true
  pkill -f "sglang::scheduler" 2>/dev/null || true
  pkill -f "sglang::detokenizer" 2>/dev/null || true
  sleep 4
  for _ in $(seq 1 15); do
    if ! curl --noproxy '*' -fsS --max-time 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
}
if [[ "$DRY_RUN" != "1" ]]; then
  trap cleanup_server EXIT INT TERM
fi

# ---- 启动 server 并等待 ready ----
start_server() {
  local name=$1 dp=$2 cp=$3 strat=$4 chunk_r=$5 swa=$6 mem=$7 kv=$8 ovl=$9 ms=${10} hbuf=${11}
  local sdir="$OUT_DIR/servers/$name"
  mkdir -p "$sdir"
  local slog="$sdir/server.log"
  local dis_ovl=$((1 - ovl))

  cleanup_server

  log "  [启动] $name (DP=$dp CP=$cp strat=$strat CHUNK/r=$chunk_r SWA=$swa MEM=$mem KV=$kv OVL=$ovl MS=$ms HBUF=$hbuf)"
  setsid env \
    REPO_DIR="$REPO_DIR" \
    MODEL_PATH="$MODEL_PATH" \
    SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
    PORT="$PORT" \
    DP_SIZE="$dp" \
    CP_SIZE="$cp" \
    CP_STRATEGY="$strat" \
    CHUNK_PER_RANK="$chunk_r" \
    SWA_RATIO="$swa" \
    MEM_FRACTION="$mem" \
    MAX_TOTAL_TOKENS="$kv" \
    DISABLE_OVERLAP="$dis_ovl" \
    MULTI_STREAM="$ms" \
    HCCL_BUFFSIZE="$hbuf" \
    bash "$HERE/serve_pure_p_20261215.sh" > "$slog" 2>&1 &
  SERVER_PID=$!

  local t0=$SECONDS
  local ready=0
  while (( SECONDS - t0 < READY_TIMEOUT )); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "  [FAIL] server 进程提前退出 ($((SECONDS - t0))s)！日志尾部:"
      tail -25 "$slog" | sed 's/^/    | /'
      return 1
    fi
    if curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if (( (SECONDS - t0) % 30 < 3 )); then
      local last_line
      last_line=$(tail -n 1 "$slog" 2>/dev/null | cut -c1-110 || true)
      log "    [$((SECONDS - t0))s] 等 ready... 末行: $last_line"
    fi
    sleep 3
  done

  if (( ready == 0 )); then
    log "  [FAIL] server 等待 ready 超时 (${READY_TIMEOUT}s)！"
    tail -20 "$slog" | sed 's/^/    | /'
    cleanup_server
    return 1
  fi

  local elapsed=$((SECONDS - t0))
  curl --noproxy '*' -fsS --max-time 7 "http://127.0.0.1:${PORT}/server_info" > "$sdir/server-info.json" || true
  log "  [READY] $name (${elapsed}s) -> server-info.json 已保存"
  return 0
}

# ---- CSV 初始化 ----
init_csv() {
  local csv=$1
  if [[ ! -f "$csv" ]]; then
    echo "cfg,dp,cp,cp_strategy,chunk_r,overlap,multi_stream,in_len,conc,n_prompts,completed,failures,hit_pct,ttft_mean_ms,ttft_med_ms,ttft_p90_ms,ttft_p95_ms,e2e_mean_ms,whole_input_tps,whole_per_card_tps,steady_input_tps,steady_per_card_tps,steady_completed,req_s,sla_pass,note,raw_file" > "$csv"
  fi
}

# ---- 运行单个压测点（严格对齐同事 steady_state_serving + verify.py 校验）----
run_bench_point() {
  local task=$1 in_len=$2 sla_ms=$3 timeout_s=$4 seed=$5
  local name=$6 dp=$7 cp=$8 strat=$9 chunk_r=${10} ovl=${11} ms=${12}
  local conc=${13} n_prompts=${14} warmup=${15} tag_suffix=${16:-}

  local tdir="$OUT_DIR/$task"
  local csv="$tdir/results.csv"
  local raw_dir="$tdir/client_outputs"
  local raw_all="$tdir/all_client_outputs.txt"
  local pdir="$tdir/runs/${name}__C${conc}_N${n_prompts}${tag_suffix}"
  mkdir -p "$raw_dir" "$pdir"
  init_csv "$csv"

  local raw_name="${name}__C${conc}_N${n_prompts}${tag_suffix}.txt"
  local raw_file="$raw_dir/$raw_name"
  local out_jsonl="$pdir/results.jsonl"
  local steady_jsonl="$pdir/steady.jsonl"
  rm -f "$out_jsonl" "$steady_jsonl" "$raw_file"

  log "    [BENCH-$task] $name | IN=$in_len OUT=1 C=$conc N=$n_prompts warmup=$warmup seed=$seed ..."

  local rc=0
  timeout "$timeout_s" python3 -B -m sglang.benchmark.steady_state_serving \
    --backend sglang \
    --host 127.0.0.1 --port "$PORT" \
    --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups "$n_prompts" --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len "$in_len" --gsp-question-len 0 --gsp-output-len 1 \
    --gsp-range-ratio 1 --gsp-ordered --tokenize-prompt \
    --num-prompts "$n_prompts" --max-concurrency "$conc" \
    --warmup-requests "$warmup" --request-rate inf --seed "$seed" \
    --cache-report --output-details \
    --output-file "$out_jsonl" \
    --steady-state-output-file "$steady_jsonl" \
    --steady-state-concurrency-ratio 0.90 \
    > "$raw_file" 2>&1 || rc=$?

  # 归档原始客户端输出
  {
    echo "================================================================================"
    echo "CONFIG=$name TASK=$task IN=$in_len C=$conc N=$n_prompts WARMUP=$warmup SEED=$seed RC=$rc TIME=$(date '+%F %T')"
    echo "================================================================================"
    cat "$raw_file"
    echo ""
  } >> "$raw_all"

  # 解析并严格校验（移植同事 verify.py 全部口径）
  local parsed
  parsed=$(python3 - "$out_jsonl" "$steady_jsonl" "$n_prompts" "$in_len" "$sla_ms" "$rc" "$raw_file" <<'PY'
import json, math, pathlib, sys

out_p, steady_p, n_req, in_len, sla_ms, rc, raw_p = (
    pathlib.Path(sys.argv[1]),
    pathlib.Path(sys.argv[2]),
    int(sys.argv[3]),
    int(sys.argv[4]),
    float(sys.argv[5]),
    int(sys.argv[6]),
    pathlib.Path(sys.argv[7]),
)

def emit(completed=0, failures=n_req, hit="", ttft_m="", ttft_med="", ttft_p90="", ttft_p95="",
         e2e="", w_tps="", w_card="", s_tps="", s_card="", s_comp=0, req_s="", sla="FAIL", note="error"):
    vals = [completed, failures, hit, ttft_m, ttft_med, ttft_p90, ttft_p95, e2e,
            w_tps, w_card, s_tps, s_card, s_comp, req_s, sla, note]
    print("|".join(str(v) for v in vals))
    sys.exit(0)

if rc != 0 or not out_p.is_file() or out_p.stat().st_size == 0:
    tail = ""
    if raw_p.is_file():
        lines = [l.strip() for l in raw_p.read_text(errors="replace").splitlines() if l.strip()]
        tail = lines[-1][:90].replace("|", "/").replace(",", ";") if lines else ""
    emit(note=f"rc={rc}:{tail}")

lines = [l for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
whole = json.loads(lines[-1])
steady = {}
if steady_p.is_file() and steady_p.stat().st_size > 0:
    slines = [l for l in steady_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if slines:
        steady = json.loads(slines[-1])

completed = int(whole.get("completed", 0))
errors = whole.get("errors", [])
failures = sum(1 for e in errors if e) + max(0, n_req - completed)
cache_rep = whole.get("cache_report") or {}
hit_pct = float(cache_rep.get("cache_hit_rate_pct", 0.0) or 0.0)
total_cached = int(cache_rep.get("total_cached_tokens", 0) or 0)
cached_list = whole.get("cached_tokens", [])
in_lens = whole.get("input_lens", [])
out_lens = whole.get("output_lens", [])

notes = []
if completed != n_req:
    notes.append(f"completed={completed}/{n_req}")
if failures > 0:
    notes.append(f"failures={failures}")
if in_lens != [in_len] * n_req:
    notes.append(f"in_len_mismatch")
if out_lens != [1] * n_req:
    notes.append(f"out_len_mismatch")
if total_cached != 0 or any(c != 0 for c in cached_list):
    notes.append(f"cached={total_cached}")

ttft_m = float(whole["mean_ttft_ms"])
ttft_med = float(whole["median_ttft_ms"])
ttft_p90 = float(whole["p90_ttft_ms"])
ttft_p95 = float(whole["p95_ttft_ms"])
e2e = float(whole["mean_e2e_latency_ms"])
w_tps = float(whole["input_throughput"])
w_card = w_tps / 8.0
req_s = float(whole["request_throughput"])

s_comp = int(steady.get("completed", 0) or 0)
s_tps_val = steady.get("input_throughput") if s_comp > 0 else None
s_tps = f"{float(s_tps_val):.2f}" if s_tps_val is not None else ""
s_card = f"{float(s_tps_val)/8.0:.2f}" if s_tps_val is not None else ""

if ttft_m > sla_ms:
    notes.append("TTFT_over")

sla = "PASS" if (not notes and ttft_m <= sla_ms and hit_pct <= 0.001) else "FAIL"
note = ";".join(notes) if notes else "OK"

emit(
    completed=completed, failures=failures, hit=f"{hit_pct:.2f}",
    ttft_m=f"{ttft_m:.1f}", ttft_med=f"{ttft_med:.1f}", ttft_p90=f"{ttft_p90:.1f}", ttft_p95=f"{ttft_p95:.1f}",
    e2e=f"{e2e:.1f}", w_tps=f"{w_tps:.2f}", w_card=f"{w_card:.2f}",
    s_tps=s_tps, s_card=s_card, s_comp=s_comp, req_s=f"{req_s:.3f}",
    sla=sla, note=note,
)
PY
  )

  IFS='|' read -r completed failures hit_pct ttft_m ttft_med ttft_p90 ttft_p95 e2e w_tps w_card s_tps s_card s_comp req_s sla note <<< "$parsed"

  echo "${name},${dp},${cp},${strat},${chunk_r},${ovl},${ms},${in_len},${conc},${n_prompts},${completed},${failures},${hit_pct},${ttft_m},${ttft_med},${ttft_p90},${ttft_p95},${e2e},${w_tps},${w_card},${s_tps},${s_card},${s_comp},${req_s},${sla},${note},${raw_name}" >> "$csv"

  log "    => [$sla] C=$conc N=$n_prompts | TTFT=${ttft_m:-N/A}ms (P95=${ttft_p95:-N/A}ms) | Whole=${w_tps:-N/A} tok/s (${w_card:-N/A}/card) | Steady=${s_tps:-N/A} tok/s (n=${s_comp}) | HIT=${hit_pct:-N/A}% | ${note}"

  # 返回 parsed 供外层早停判定
  LAST_TTFT_MS="$ttft_m"
  LAST_SLA="$sla"
  LAST_FAILURES="$failures"
  LAST_NOTE="$note"
}

# ---- 生成单任务 report.md + 总 SUMMARY.md ----
generate_reports() {
  python3 - "$OUT_DIR" "$REPO_DIR" "$MODEL_PATH" "$SLA_16K_MS" "$SLA_64K_MS" <<'PY'
import csv, json, pathlib, subprocess, sys, time

out_dir = pathlib.Path(sys.argv[1])
repo_dir = sys.argv[2]
model_path = sys.argv[3]
sla_map = {"16k": float(sys.argv[4]), "64k": float(sys.argv[5])}
title_map = {"16k": "16K/1 (精确 16384 in / 1 out, 0% 命中, TTFT <= 2000ms)",
             "64k": "64K/1 (精确 65536 in / 1 out, 0% 命中, TTFT <= 8000ms)"}
colleague_target = {"16k": "13,629 tok/s (1,703.63/物理卡)", "64k": "8,192 tok/s (1,024.00/物理卡)"}

try:
    commit = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"], text=True).strip()
except Exception:
    commit = "unknown"

def fnum(x, default=-1.0):
    try:
        return float(x)
    except Exception:
        return default

champions = {}

for task in ("16k", "64k"):
    tdir = out_dir / task
    csv_p = tdir / "results.csv"
    rows = []
    if csv_p.is_file():
        with csv_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    passed = [r for r in rows if r["sla_pass"] == "PASS"]
    passed.sort(key=lambda r: fnum(r["whole_input_tps"], 0.0), reverse=True)
    passed_c1 = [r for r in passed if r["conc"] == "1"]
    passed_c1.sort(key=lambda r: fnum(r["whole_input_tps"], 0.0), reverse=True)
    champions[task] = {
        "rows": rows,
        "passed": passed,
        "best": passed[0] if passed else None,
        "best_c1": passed_c1[0] if passed_c1 else None,
    }

    md = [
        f"# DeepSeek-V4.1 W4A8 纯P {title_map[task]} 调优报告",
        "",
        f"- 更新时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- 代码基线: `Ascend/sglang release/20261215` (`{commit}`，零代码修改)",
        f"- 压测口径: `steady_state_serving` + `--gsp-range-ratio 1 --gsp-ordered --tokenize-prompt`（严格 0% 命中，单卡按 8 物理卡折算）",
        f"- 同事稳态参考目标: `{colleague_target[task]}`",
        f"- 已测点数: `{len(rows)}`，SLA 达标: **`{len(passed)}`**",
        f"- 原始客户端输出归档: `{tdir / 'all_client_outputs.txt'}`",
        "",
        "## 1. SLA 达标榜（按整机 Whole Input 吞吐 tok/s 降序）",
        "",
    ]
    if passed:
        md.append("| 排名 | 配置 | DP/CP/策略 | Chunk/r | OVL | MS | C | N | TTFT_mean(ms) | TTFT_p95(ms) | **Whole(tok/s)** | **单卡(/8)** | Steady(tok/s) | Req/s | 原始输出 |")
        md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for i, r in enumerate(passed, 1):
            md.append(
                f"| {i} | `{r['cfg']}` | DP{r['dp']}/CP{r['cp']}/{r['cp_strategy'][:2]} | {r['chunk_r']} | {r['overlap']} | {r['multi_stream']} | {r['conc']} | {r['n_prompts']} | "
                f"{r['ttft_mean_ms']} | {r['ttft_p95_ms']} | **{r['whole_input_tps']}** | **{r['whole_per_card_tps']}** | {r['steady_input_tps'] or '-'} | {r['req_s']} | `{r['raw_file']}` |"
            )
    else:
        md.append("> 暂无 SLA 达标测试点。")

    md.extend([
        "",
        "## 2. 全部测试点明细",
        "",
        "| 配置 | DP/CP/策略 | Chunk/r | OVL | MS | C | N | HIT% | TTFT_mean | TTFT_p95 | Whole(tok/s) | 单卡(/8) | Steady(tok/s) | SLA | 备注 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in rows:
        md.append(
            f"| `{r['cfg']}` | DP{r['dp']}/CP{r['cp']}/{r['cp_strategy'][:2]} | {r['chunk_r']} | {r['overlap']} | {r['multi_stream']} | {r['conc']} | {r['n_prompts']} | "
            f"{r['hit_pct'] or '-'} | {r['ttft_mean_ms'] or '-'} | {r['ttft_p95_ms'] or '-'} | {r['whole_input_tps'] or '-'} | {r['whole_per_card_tps'] or '-'} | "
            f"{r['steady_input_tps'] or '-'} | **{r['sla_pass']}** | {r['note']} |"
        )
    (tdir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# 总报告 SUMMARY.md
s = [
    "# DeepSeek-V4.1 W4A8 纯P 16K & 64K 调优总报告（Ascend/sglang `release/20261215` 零代码修改）",
    "",
    f"- 更新时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- 源码基线: `Ascend/sglang release/20261215` (`{commit}`)，`python/` 零改动",
    f"- 权重路径: `{model_path}`",
    f"- 输出目录: `{out_dir}`",
    "",
]

for task in ("16k", "64k"):
    info = champions[task]
    s.append(f"## 任务：{title_map[task]}")
    s.append("")
    s.append(f"- 已测点数: `{len(info['rows'])}`，SLA 达标: **`{len(info['passed'])}`**，同事目标: `{colleague_target[task]}`")
    if info["best"]:
        b = info["best"]
        s.append(f"- **最高吞吐冠军**: `{b['cfg']}` @ `C={b['conc']}, N={b['n_prompts']}` → Whole **`{b['whole_input_tps']} tok/s`** (**`{b['whole_per_card_tps']}/卡`**), Steady `{b['steady_input_tps'] or '-'} tok/s`, TTFT **`{b['ttft_mean_ms']} ms`** (P95 `{b['ttft_p95_ms']} ms`)")
    if info["best_c1"]:
        c1 = info["best_c1"]
        s.append(f"- **C=1 最佳（对齐同事 test.sh 口径）**: `{c1['cfg']}` @ `C=1, N={c1['n_prompts']}` → Whole **`{c1['whole_input_tps']} tok/s`** (**`{c1['whole_per_card_tps']}/卡`**), TTFT **`{c1['ttft_mean_ms']} ms`** (P95 `{c1['ttft_p95_ms']} ms`)")
    s.append("")
    if info["passed"]:
        s.append("| Top | 配置 | DP/CP/策略 | Chunk/r | OVL | MS | C | N | TTFT_mean(ms) | TTFT_p95(ms) | **Whole(tok/s)** | **单卡(/8)** | Steady(tok/s) |")
        s.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for i, r in enumerate(info["passed"][:10], 1):
            s.append(
                f"| {i} | `{r['cfg']}` | DP{r['dp']}/CP{r['cp']}/{r['cp_strategy'][:2]} | {r['chunk_r']} | {r['overlap']} | {r['multi_stream']} | {r['conc']} | {r['n_prompts']} | "
                f"{r['ttft_mean_ms']} | {r['ttft_p95_ms']} | **{r['whole_input_tps']}** | **{r['whole_per_card_tps']}** | {r['steady_input_tps'] or '-'} |"
            )
    else:
        s.append("> 暂无 SLA 达标测试点。")
    s.append("")

# 正式复测汇总（筛选 _FORMAL 样本）
formal_rows = []
for task in ("16k", "64k"):
    for r in champions[task]["rows"]:
        if "_FORMAL" in (r.get("raw_file") or ""):
            formal_rows.append((task, r))
if formal_rows:
    s.append("## 冠军正式样本量复测（对齐同事 16K:N=24 / 64K:N=12）")
    s.append("")
    s.append("| 场景 | 配置 | C | N | HIT% | TTFT_mean(ms) | TTFT_p95(ms) | **Whole(tok/s)** | **单卡(/8)** | Steady(tok/s) | SLA | 原始输出 |")
    s.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for task, r in formal_rows:
        s.append(
            f"| {task} | `{r['cfg']}` | {r['conc']} | {r['n_prompts']} | {r['hit_pct'] or '-'} | "
            f"{r['ttft_mean_ms'] or '-'} | {r['ttft_p95_ms'] or '-'} | **{r['whole_input_tps'] or '-'}** | "
            f"**{r['whole_per_card_tps'] or '-'}** | {r['steady_input_tps'] or '-'} | **{r['sla_pass']}** | `{r['raw_file']}` |"
        )
    s.append("")

(out_dir / "SUMMARY.md").write_text("\n".join(s) + "\n", encoding="utf-8")
PY
}

# ---- DRY_RUN 干跑模式 ----
if [[ "$DRY_RUN" == "1" ]]; then
  echo "==================== DRY_RUN: release/20261215 纯P 扫参计划 ===================="
  echo "REPO_DIR=$REPO_DIR | MODEL_PATH=$MODEL_PATH | PORT=$PORT"
  echo "CONC_16K=[$CONC_16K] (SLA<=${SLA_16K_MS}ms) | CONC_64K=[$CONC_64K] (SLA<=${SLA_64K_MS}ms)"
  echo ""
  idx=0
  for row in "${CONFIGS[@]}"; do
    IFS='|' read -r name tasks dp cp strat chunk_r swa mem kv ovl ms hbuf hyp <<< "$row"
    want_cfg "$name" || continue
    idx=$((idx + 1))
    echo "[$idx] $name (tasks=$tasks)"
    echo "    假设: $hyp"
    REPO_DIR="$REPO_DIR" MODEL_PATH="$MODEL_PATH" SERVED_MODEL_NAME="$SERVED_MODEL_NAME" PORT="$PORT" \
      DP_SIZE="$dp" CP_SIZE="$cp" CP_STRATEGY="$strat" CHUNK_PER_RANK="$chunk_r" \
      SWA_RATIO="$swa" MEM_FRACTION="$mem" MAX_TOTAL_TOKENS="$kv" \
      DISABLE_OVERLAP="$((1 - ovl))" MULTI_STREAM="$ms" HCCL_BUFFSIZE="$hbuf" \
      bash "$HERE/serve_pure_p_20261215.sh" --print-cmd | sed 's/^/    /'
    echo ""
  done
  echo "==================== DRY_RUN 完成 (共 $idx 组配置) ===================="
  exit 0
fi

# ---- 正式执行 ----
log "========================================================================"
log "DeepSeek-V4.1 W4A8 纯P 双任务扫参启动 (Ascend/sglang release/20261215)"
log "  REPO_DIR   : $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown))"
log "  MODEL_PATH : $MODEL_PATH"
log "  OUT_DIR    : $OUT_DIR"
log "  16K 口径   : IN=16384, OUT=1, 0%命中, CONC=[$CONC_16K], SLA<=${SLA_16K_MS}ms"
log "  64K 口径   : IN=65536, OUT=1, 0%命中, CONC=[$CONC_64K], SLA<=${SLA_64K_MS}ms"
log "========================================================================"

idx=0
for row in "${CONFIGS[@]}"; do
  IFS='|' read -r name tasks dp cp strat chunk_r swa mem kv ovl ms hbuf hyp <<< "$row"
  want_cfg "$name" || continue
  run_16=0
  run_64=0
  [[ "$tasks" == *"16k"* && "$SKIP_16K" != "1" ]] && run_16=1
  [[ "$tasks" == *"64k"* && "$SKIP_64K" != "1" ]] && run_64=1
  (( run_16 == 0 && run_64 == 0 )) && continue

  idx=$((idx + 1))
  log "------------------------------------------------------------"
  log "[$idx] 配置: $name (16K=$run_16, 64K=$run_64)"
  log "  假设: $hyp"

  if ! start_server "$name" "$dp" "$cp" "$strat" "$chunk_r" "$swa" "$mem" "$kv" "$ovl" "$ms" "$hbuf"; then
    for t in 16k 64k; do
      if [[ ( "$t" == "16k" && "$run_16" == "1" ) || ( "$t" == "64k" && "$run_64" == "1" ) ]]; then
        init_csv "$OUT_DIR/$t/results.csv"
        t_in_len=65536
        [[ "$t" == "16k" ]] && t_in_len=16384
        echo "${name},${dp},${cp},${strat},${chunk_r},${ovl},${ms},${t_in_len},startup,0,0,0,,,,,,,,,,,0,,FAIL,server_start_failed," >> "$OUT_DIR/$t/results.csv"
      fi
    done
    generate_reports
    continue
  fi

  # ---- Task 1: 16K/1 ----
  if (( run_16 == 1 )); then
    first_16=1
    for c in $CONC_16K; do
      if (( c == 1 )); then
        n_req=8
      else
        n_req=$((c * 3))
        (( n_req < 9 )) && n_req=9
      fi
      wup=$((first_16 == 1 ? 1 : 0))
      first_16=0
      run_bench_point "16k" 16384 "$SLA_16K_MS" "$BENCH_TIMEOUT_16K" "$SEED_16K" \
        "$name" "$dp" "$cp" "$strat" "$chunk_r" "$ovl" "$ms" "$c" "$n_req" "$wup"
      generate_reports

      # 致命错误（如 server 崩溃）直接停止该配置的 16K 阶梯
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        log "  [WARN] $name server 在 16K C=$c 期间退出，中止该配置后续测试"
        run_64=0
        break
      fi
      if [[ -n "$LAST_TTFT_MS" ]]; then
        over=$(python3 -c "print(1 if float('$LAST_TTFT_MS') > float('$STOP_16K_MS') else 0)" 2>/dev/null || echo 0)
        if (( over == 1 )); then
          log "  [早停] 16K TTFT=${LAST_TTFT_MS}ms > ${STOP_16K_MS}ms，跳过更高并发"
          break
        fi
      fi
    done
  fi

  # ---- Task 2: 64K/1 ----
  if (( run_64 == 1 )); then
    first_64=1
    for c in $CONC_64K; do
      if (( c == 1 )); then
        n_req=4
      else
        n_req=$((c * 2))
        (( n_req < 6 )) && n_req=6
      fi
      wup=$((first_64 == 1 ? 1 : 0))
      first_64=0
      run_bench_point "64k" 65536 "$SLA_64K_MS" "$BENCH_TIMEOUT_64K" "$SEED_64K" \
        "$name" "$dp" "$cp" "$strat" "$chunk_r" "$ovl" "$ms" "$c" "$n_req" "$wup"
      generate_reports

      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        log "  [WARN] $name server 在 64K C=$c 期间退出，中止该配置后续测试"
        break
      fi
      if [[ -n "$LAST_TTFT_MS" ]]; then
        over=$(python3 -c "print(1 if float('$LAST_TTFT_MS') > float('$STOP_64K_MS') else 0)" 2>/dev/null || echo 0)
        if (( over == 1 )); then
          log "  [早停] 64K TTFT=${LAST_TTFT_MS}ms > ${STOP_64K_MS}ms，跳过更高并发"
          break
        fi
      fi
    done
  fi

  cleanup_server
done

# ---- Phase 2: 冠军正式样本量复测（对齐同事 16K: N=24, 64K: N=12）----
if [[ "$SKIP_FORMAL" != "1" ]]; then
  log "========================================================================"
  log "Phase 2: 冠军配置正式样本量复测（16K: N=24 | 64K: N=12，含 C=1 对照）"
  log "========================================================================"

  pick_best() {
    local csv=$1
    python3 - "$csv" <<'PY'
import csv, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    sys.exit(0)
rows = [r for r in csv.DictReader(p.open()) if r["sla_pass"] == "PASS"]
if not rows:
    sys.exit(0)
rows.sort(key=lambda r: float(r["whole_input_tps"]), reverse=True)
b = rows[0]
print(f"{b['cfg']}|{b['conc']}")
PY
  }

  lookup_cfg_spec() {
    local target=$1
    for row in "${CONFIGS[@]}"; do
      IFS='|' read -r n _ <<< "$row"
      if [[ "$n" == "$target" ]]; then
        echo "$row"
        return 0
      fi
    done
    return 1
  }

  for tspec in "16k|16384|$SLA_16K_MS|$BENCH_TIMEOUT_16K|$SEED_16K|24" \
               "64k|65536|$SLA_64K_MS|$BENCH_TIMEOUT_64K|$SEED_64K|12"; do
    IFS='|' read -r task in_len sla_ms bto seed formal_n <<< "$tspec"
    [[ "$task" == "16k" && "$SKIP_16K" == "1" ]] && continue
    [[ "$task" == "64k" && "$SKIP_64K" == "1" ]] && continue
    best_line=$(pick_best "$OUT_DIR/$task/results.csv" || true)
    if [[ -z "$best_line" ]]; then
      log "  [SKIP] $task 无 SLA 达标冠军，跳过正式复测"
      continue
    fi
    IFS='|' read -r bcfg bconc <<< "$best_line"
    spec=$(lookup_cfg_spec "$bcfg" || true)
    [[ -z "$spec" ]] && continue
    IFS='|' read -r name tasks dp cp strat chunk_r swa mem kv ovl ms hbuf hyp <<< "$spec"
    log "  [FORMAL-$task] 冠军=$name (best C=$bconc), 正式复测 N=$formal_n ..."
    if start_server "${name}_formal_${task}" "$dp" "$cp" "$strat" "$chunk_r" "$swa" "$mem" "$kv" "$ovl" "$ms" "$hbuf"; then
      run_bench_point "$task" "$in_len" "$sla_ms" "$((bto * 2))" "$seed" \
        "$name" "$dp" "$cp" "$strat" "$chunk_r" "$ovl" "$ms" "$bconc" "$formal_n" 1 "_FORMAL"
      if (( bconc > 1 )); then
        run_bench_point "$task" "$in_len" "$sla_ms" "$((bto * 2))" "$seed" \
          "$name" "$dp" "$cp" "$strat" "$chunk_r" "$ovl" "$ms" 1 "$formal_n" 0 "_FORMAL_C1"
      fi
      cleanup_server
    fi
  done
  generate_reports
fi

log "========================================================================"
log "全部完成！总报告: $OUT_DIR/SUMMARY.md"
log "  16K 报告: $OUT_DIR/16k/report.md"
log "  64K 报告: $OUT_DIR/64k/report.md"
log "========================================================================"
