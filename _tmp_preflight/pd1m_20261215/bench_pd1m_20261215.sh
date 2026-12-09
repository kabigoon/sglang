#!/usr/bin/env bash
# =============================================================================
# bench_pd1m_20261215.sh  (not part of the PR)
# 在 Prefill 节点 (61.47.19.66) 运行:
#   1. 等待 Prefill + Decode 均通过 /health == 200
#   2. 拉起/复用 /usr/local/bin/sgl-router (:30000)
#   3. 使用 sglang.benchmark.steady_state_serving (0.80 稳态窗) 执行 1M/1K 99% 压测
#   4. 完整留存原始客户端输出、results.jsonl、steady.jsonl、P/D /metrics 快照，
#      并生成紧凑 SUMMARY.md (< 15KB，含 Whole/Steady 输出吞吐、TTFT、TPOT、AL、SLA判定)
#
# 用法示例:
#   # 1. 快速冒烟 (1条冷启动打热前缀 + 2条热命中 C=1，验 TPOT 是否进 <=20ms!)
#   MODE=smoke1m RESTART_ROUTER=1 bash /tmp/pd1m_20261215/bench_pd1m_20261215.sh
#
#   # 2. 并发冲顶压测 (自动预热 P 端前缀后依次测 CONC_LIST)
#   MODE=bench1m CONC_LIST="4 8 16 24 32" REQ_MULT=1 RESTART_ROUTER=1 bash /tmp/pd1m_20261215/bench_pd1m_20261215.sh
# =============================================================================
set -euo pipefail

REPO_DIR=${REPO_DIR:-/home/a00821909/sglang}
export PYTHONPATH="${REPO_DIR}/python:${PYTHONPATH:-}"
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY all_proxy ALL_PROXY SGLANG_IS_IN_CI

MODE=${MODE:-smoke1m}                    # router | smoke1m | bench1m
PREFILL_IP=${PREFILL_IP:-61.47.19.66}
PREFILL_PORT=${PREFILL_PORT:-30001}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
DECODE_IP=${DECODE_IP:-61.47.19.67}
DECODE_PORT=${DECODE_PORT:-8000}
ROUTER_PORT=${ROUTER_PORT:-30000}
ROUTER_BIN=${ROUTER_BIN:-/usr/local/bin/sgl-router}
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
WAIT_TIMEOUT=${WAIT_TIMEOUT:-900}
RESTART_ROUTER=${RESTART_ROUTER:-0}

# 1M/1K 99% 单前缀命中口径
SYS_LEN_1M=${SYS_LEN_1M:-990000}
Q_LEN_1M=${Q_LEN_1M:-10000}
OUT_LEN_1M=${OUT_LEN_1M:-1024}
SEED=${SEED:-42}
STEADY_RATIO=${STEADY_RATIO:-0.80}
P_WARMUP=${P_WARMUP:-1}                  # P 端 DP=1 时只需 1 条预热 990K 前缀；P 端 DP=8 时设 P_WARMUP=8
CONC_LIST=${CONC_LIST:-"4 8 16 24 32"}
REQ_MULT=${REQ_MULT:-1}                  # 每个并发点测 max(C*REQ_MULT, 4) 条（快速摸底默认 1，正式复测可设 2）
SLA_TTFT_MS=${SLA_TTFT_MS:-30000}
SLA_TPOT_MS=${SLA_TPOT_MS:-20}
STOP_TPOT_MS=${STOP_TPOT_MS:-28}         # Mean TPOT 超过此值提前停止更高并发

RUN_TAG=${RUN_TAG:-pd1m}
OUT_DIR=${OUT_DIR:-/tmp/pd1m_20261215_${RUN_TAG}_$(date +%m%d_%H%M%S)}
mkdir -p "$OUT_DIR/client_outputs"

log() { echo "[$(date +%H:%M:%S)] $*"; }

wait_health() {
  local name="$1" url="$2" elapsed=0
  log "等待 ${name} (${url}/health) 就绪 (timeout=${WAIT_TIMEOUT}s)..."
  while (( elapsed < WAIT_TIMEOUT )); do
    if curl --noproxy '*' -sf --max-time 5 "${url}/health" >/dev/null 2>&1; then
      log "  ✅ ${name} /health == 200 (耗时 ${elapsed}s)"
      return 0
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  log "  ❌ ${name} 等待超时 (${WAIT_TIMEOUT}s)"
  return 1
}

snapshot_metrics() {
  local tag="$1"
  python3 - "$PREFILL_IP" "$PREFILL_PORT" "$DECODE_IP" "$DECODE_PORT" "$tag" "$OUT_DIR" <<'PY'
import re, sys, urllib.request
p_ip, p_port, d_ip, d_port, tag, out_dir = sys.argv[1:]

def fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception as e:
        return f"ERR: {e}"

def parse_sums(text, patterns):
    res = {}
    for name, pat in patterns.items():
        vals = [float(m.group(1)) for m in re.finditer(pat, text, re.M)]
        if vals:
            res[name] = sum(vals)
    return res

p_txt = fetch(f"http://{p_ip}:{p_port}/metrics")
d_txt = fetch(f"http://{d_ip}:{d_port}/metrics")
open(f"{out_dir}/metrics_{tag}_prefill.txt", "w").write(p_txt)
open(f"{out_dir}/metrics_{tag}_decode.txt", "w").write(d_txt)

p_stats = parse_sums(p_txt, {
    "cached_tokens": r'^sglang:cached_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)',
    "prompt_tokens": r'^sglang:prompt_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)',
})
d_stats = parse_sums(d_txt, {
    "gen_tokens": r'^sglang:generation_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)',
    "spec_accept_len": r'^sglang:spec_accept_length\{[^}]*\}\s+([0-9.eE+-]+)',
    "spec_accept_rate": r'^sglang:spec_accept_rate\{[^}]*\}\s+([0-9.eE+-]+)',
})
print(f"[METRICS {tag}] PREFILL={p_stats} | DECODE={d_stats}")
PY
}

ensure_router() {
  wait_health "Prefill" "http://${PREFILL_IP}:${PREFILL_PORT}"
  wait_health "Decode"  "http://${DECODE_IP}:${DECODE_PORT}"

  curl --noproxy '*' -sf --max-time 7 "http://${PREFILL_IP}:${PREFILL_PORT}/server_info" > "${OUT_DIR}/prefill_server_info.json" || true
  curl --noproxy '*' -sf --max-time 7 "http://${DECODE_IP}:${DECODE_PORT}/server_info"  > "${OUT_DIR}/decode_server_info.json" || true

  if [[ "$RESTART_ROUTER" == "1" ]]; then
    pkill -f "sgl-router" 2>/dev/null || true
    sleep 1
  fi

  if curl --noproxy '*' -sf --max-time 3 "http://127.0.0.1:${ROUTER_PORT}/health" >/dev/null 2>&1; then
    log "✅ sgl-router 已在 :${ROUTER_PORT} 运行，直接复用"
    return 0
  fi

  [[ -x "$ROUTER_BIN" ]] || { log "❌ 找不到可执行 sgl-router: $ROUTER_BIN"; exit 1; }
  log "拉起 sgl-router (:${ROUTER_PORT}) -> P=http://${PREFILL_IP}:${PREFILL_PORT}, D=http://${DECODE_IP}:${DECODE_PORT}..."
  local help_txt
  help_txt=$("$ROUTER_BIN" --help 2>&1 || true)
  local cmd=("$ROUTER_BIN" --host 0.0.0.0 --port "$ROUTER_PORT")
  if echo "$help_txt" | grep -q -- "--worker-urls"; then
    cmd+=(--model-id "$SERVED_MODEL_NAME" --no-tokenizer
          --worker-urls "http://${PREFILL_IP}:${PREFILL_PORT}" "http://${DECODE_IP}:${DECODE_PORT}")
  elif echo "$help_txt" | grep -q -- "--pd-disaggregation"; then
    cmd+=(--pd-disaggregation
          --prefill "http://${PREFILL_IP}:${PREFILL_PORT}" "${BOOTSTRAP_PORT}"
          --decode "http://${DECODE_IP}:${DECODE_PORT}")
  else
    log "❌ 未知 sgl-router 参数格式"; exit 1
  fi

  nohup "${cmd[@]}" > "${OUT_DIR}/sgl_router.log" 2>&1 &
  sleep 3
  wait_health "sgl-router" "http://127.0.0.1:${ROUTER_PORT}"
}

CSV_FILE="${OUT_DIR}/results.csv"
echo "tag,conc,n_prompts,completed,failures,hit_pct,ttft_mean_ms,ttft_p95_ms,tpot_mean_ms,tpot_p95_ms,e2e_mean_s,whole_out_tps,whole_out_per_d_card,steady_out_tps,steady_out_per_d_card,steady_completed,accept_len,req_s,sla_pass,raw_file" > "$CSV_FILE"

LAST_TPOT_MS=""

run_steady_bench() {
  local tag="$1" num_prompts="$2" conc="$3" warmup="$4"
  local raw_file="${OUT_DIR}/client_outputs/${tag}.txt"
  local out_jsonl="${OUT_DIR}/${tag}_results.jsonl"
  local steady_jsonl="${OUT_DIR}/${tag}_steady.jsonl"
  rm -f "$out_jsonl" "$steady_jsonl" "$raw_file"

  log "=== [${tag}] 1M/1K (sys=${SYS_LEN_1M}+q=${Q_LEN_1M}->out=${OUT_LEN_1M}) | C=${conc}, N=${num_prompts}, warmup=${warmup}, steady_ratio=${STEADY_RATIO} ==="
  snapshot_metrics "${tag}_before"

  local rc=0
  python3 -B -m sglang.benchmark.steady_state_serving \
    --backend sglang \
    --host 127.0.0.1 --port "$ROUTER_PORT" \
    --model "$SERVED_MODEL_NAME" \
    --tokenizer "$MODEL_PATH" \
    --dataset-name generated-shared-prefix \
    --tokenize-prompt \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group "$num_prompts" \
    --gsp-system-prompt-len "$SYS_LEN_1M" \
    --gsp-question-len "$Q_LEN_1M" \
    --gsp-output-len "$OUT_LEN_1M" \
    --gsp-range-ratio 1 \
    --gsp-ordered \
    --seed "$SEED" \
    --request-rate inf \
    --max-concurrency "$conc" \
    --warmup-requests "$warmup" \
    --cache-report \
    --output-details \
    --output-file "$out_jsonl" \
    --steady-state-output-file "$steady_jsonl" \
    --steady-state-concurrency-ratio "$STEADY_RATIO" \
    2>&1 | tee "$raw_file" || rc=$?

  snapshot_metrics "${tag}_after"

  local parsed
  parsed=$(python3 - "$out_jsonl" "$steady_jsonl" "$num_prompts" "$SLA_TTFT_MS" "$SLA_TPOT_MS" "$rc" <<'PY'
import json, pathlib, sys
out_p, steady_p, n_req, sla_ttft, sla_tpot, rc = (
    pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]),
    int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]),
)
if rc != 0 or not out_p.is_file() or out_p.stat().st_size == 0:
    print(f"0|{n_req}|||||||||||||||FAIL")
    sys.exit(0)
whole = json.loads([l for l in out_p.read_text().splitlines() if l.strip()][-1])
steady = {}
if steady_p.is_file() and steady_p.stat().st_size > 0:
    sl = [l for l in steady_p.read_text().splitlines() if l.strip()]
    if sl:
        steady = json.loads(sl[-1])
comp = int(whole.get("completed", 0))
errs = whole.get("errors", [])
fails = sum(1 for e in errs if e) + max(0, n_req - comp)
hit = float((whole.get("cache_report") or {}).get("cache_hit_rate_pct", 0.0) or 0.0)
ttft_m = float(whole.get("mean_ttft_ms", 0.0))
ttft_p95 = float(whole.get("p95_ttft_ms", 0.0))
tpot_m = float(whole.get("mean_tpot_ms", 0.0))
tpot_p95 = float(whole.get("p95_tpot_ms", 0.0))
e2e_s = float(whole.get("mean_e2e_latency_ms", 0.0)) / 1000.0
w_out = float(whole.get("output_throughput", 0.0))
s_comp = int(steady.get("completed", 0) or 0)
s_out = float(steady["output_throughput"]) if (s_comp > 0 and steady.get("output_throughput") is not None) else None
al = whole.get("accept_length")
al_str = f"{float(al):.2f}" if al is not None else ""
req_s = float(whole.get("request_throughput", 0.0))
sla = "PASS" if (fails == 0 and comp == n_req and ttft_m < sla_ttft and tpot_m <= sla_tpot) else "FAIL"
print("|".join([
    str(comp), str(fails), f"{hit:.2f}",
    f"{ttft_m:.1f}", f"{ttft_p95:.1f}", f"{tpot_m:.2f}", f"{tpot_p95:.2f}",
    f"{e2e_s:.2f}", f"{w_out:.2f}", f"{w_out/8.0:.2f}",
    f"{s_out:.2f}" if s_out is not None else "",
    f"{s_out/8.0:.2f}" if s_out is not None else "",
    str(s_comp), al_str, f"{req_s:.4f}", sla,
]))
PY
  )
  IFS='|' read -r comp fails hit ttft_m ttft_p95 tpot_m tpot_p95 e2e_s w_out w_card s_out s_card s_comp al req_s sla <<< "$parsed"
  echo "${tag},${conc},${num_prompts},${comp},${fails},${hit},${ttft_m},${ttft_p95},${tpot_m},${tpot_p95},${e2e_s},${w_out},${w_card},${s_out},${s_card},${s_comp},${al},${req_s},${sla},${tag}.txt" >> "$CSV_FILE"
  LAST_TPOT_MS="$tpot_m"
  log "  => [${sla}] ${tag} | TTFT=${ttft_m}ms (P95=${ttft_p95}ms) | TPOT=${tpot_m}ms (P95=${tpot_p95}ms) | WholeOut=${w_out} tok/s (${w_card}/D卡) | SteadyOut=${s_out:-N/A} tok/s (n=${s_comp}) | AL=${al:-N/A} | HIT=${hit}%"
  write_summary
}

write_summary() {
  python3 - "$OUT_DIR" "$CSV_FILE" "$RUN_TAG" <<'PY'
import csv, json, pathlib, sys, time
out_dir, csv_p, tag = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
rows = list(csv.DictReader(csv_p.open())) if csv_p.is_file() else []
lines = [
    f"# 1P1D 1M/1K (99% 命中) 压测汇总 — `{tag}`",
    "",
    f"- 更新时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- 输出目录: `{out_dir}`",
    "- SLA 口径: `Mean TTFT < 30,000 ms` 且 `Mean TPOT <= 20.0 ms` 且 `failures == 0`",
    "- 单卡折算: `/D卡` 按 Decode 节点 8 张物理卡折算（若按 1P1D 总 16 张物理卡再 ÷2）",
    "",
    "| Tag | C | N | HIT% | TTFT_mean(ms) | TTFT_p95(ms) | **TPOT_mean(ms)** | TPOT_p95(ms) | **Whole Out(tok/s)** | **/D卡(/8)** | **Steady Out(tok/s)** | AL | SLA |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
]
for r in rows:
    lines.append(
        f"| `{r['tag']}` | {r['conc']} | {r['n_prompts']} | {r['hit_pct'] or '-'} | "
        f"{r['ttft_mean_ms'] or '-'} | {r['ttft_p95_ms'] or '-'} | **{r['tpot_mean_ms'] or '-'}** | {r['tpot_p95_ms'] or '-'} | "
        f"**{r['whole_out_tps'] or '-'}** | **{r['whole_out_per_d_card'] or '-'}** | **{r['steady_out_tps'] or '-'}** | {r['accept_len'] or '-'} | **{r['sla_pass']}** |"
    )
(out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}

log "OUT_DIR = ${OUT_DIR} | MODE = ${MODE} | RUN_TAG = ${RUN_TAG}"
ensure_router

case "$MODE" in
  router)
    log "Router 就绪，退出。"
    ;;
  smoke1m)
    # 1 条冷启动打热 P 端 990K 前缀 + 2 条热命中 C=1 快速验证 TTFT & TPOT
    run_steady_bench "smoke1m_cold_C1" 1 1 0
    run_steady_bench "smoke1m_warm_C1" 2 1 0
    ;;
  bench1m)
    # 先预热 P 端 990K 前缀（DP=1 只需 1 条，DP=8 设 P_WARMUP=8）
    if (( P_WARMUP > 0 )); then
      log "=== 预热 P 端 990K 前缀 (P_WARMUP=${P_WARMUP}) ==="
      run_steady_bench "warmup_p${P_WARMUP}" 1 1 "$P_WARMUP"
    fi
    for c in $CONC_LIST; do
      n=$((c * REQ_MULT))
      (( n < 4 )) && n=4
      run_steady_bench "bench1m_C${c}_N${n}" "$n" "$c" 0
      if [[ -n "$LAST_TPOT_MS" ]]; then
        over=$(python3 -c "print(1 if float('$LAST_TPOT_MS') > float('$STOP_TPOT_MS') else 0)" 2>/dev/null || echo 0)
        if (( over == 1 )); then
          log "[早停] Mean TPOT=${LAST_TPOT_MS}ms > ${STOP_TPOT_MS}ms，跳过更高并发"
          break
        fi
      fi
    done
    ;;
  *)
    echo "[ERROR] 未知 MODE=$MODE (可选: router | smoke1m | bench1m)" >&2
    exit 2
    ;;
esac

log "✅ 全部完成！查看汇总: cat ${OUT_DIR}/SUMMARY.md"
