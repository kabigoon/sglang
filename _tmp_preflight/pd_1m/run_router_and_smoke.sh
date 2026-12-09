#!/bin/bash
# =============================================================================
# _tmp_preflight/pd_1m/run_router_and_smoke.sh
# 在 Prefill 节点 (61.47.19.66) 运行:
#   1. 等待 Prefill + Decode 两个节点均通过 /health == 200 (严格遵守 sgl-router 铁律)
#   2. 拉起 /usr/local/bin/sgl-router (port 30000)
#   3. 按 MODE 执行对应测试并完整保留原始客户端输出 + Prometheus 指标快照:
#        MODE=router   : 仅拉起并校验 router 健康
#        MODE=smoke16k : Phase 1A — 短上下文(64)精度 sanity + 16K 99% 端到端冒烟
#        MODE=smoke1m  : Phase 1B — 1M/1K 单并发冷启动 + 99% 热命中验证 (C=1)
#        MODE=bench1m  : Phase 2/3 — 1M/1K 99% 正式多并发压测 (按 CONC_LIST 扫)
#
# 用法示例:
#   MODE=smoke16k bash _tmp_preflight/pd_1m/run_router_and_smoke.sh
#   MODE=smoke1m  bash _tmp_preflight/pd_1m/run_router_and_smoke.sh
#   MODE=bench1m CONC_LIST="4 8 16 32" D_DP=16 bash _tmp_preflight/pd_1m/run_router_and_smoke.sh
# =============================================================================
set -euo pipefail

REPO_DIR=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="${REPO_DIR}/python:${PYTHONPATH:-}"
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY all_proxy ALL_PROXY

MODE=${MODE:-smoke16k}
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

# 1M/1K 压测参数 (与 A5 评测对齐: 990K 共享前缀 + 10K 独立后缀 -> 1024 输出)
SYS_LEN_1M=${SYS_LEN_1M:-990000}
Q_LEN_1M=${Q_LEN_1M:-10000}
OUT_LEN_1M=${OUT_LEN_1M:-1024}
SEED=${SEED:-42}
D_DP=${D_DP:-8}                      # Decode 端 DP 数 (Phase 1 默认 8, 切 DP=16 时传 D_DP=16)
CONC_LIST=${CONC_LIST:-"4 8 16"}
REQ_MULT=${REQ_MULT:-2}              # 每个并发点测 max(C*REQ_MULT, 8) 条正式请求

OUT_DIR=${OUT_DIR:-/tmp/pd1m_eval_$(date +%m%d_%H%M%S)}
mkdir -p "$OUT_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }

wait_health() {
  local name="$1" url="$2" elapsed=0
  log "等待 ${name} (${url}/health) 就绪 (timeout=${WAIT_TIMEOUT}s)..."
  while [ "$elapsed" -lt "$WAIT_TIMEOUT" ]; do
    if curl -sf "${url}/health" >/dev/null 2>&1; then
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
    "cache_hit_rate": r'^sglang:cache_hit_rate\{[^}]*\}\s+([0-9.eE+-]+)',
})
d_stats = parse_sums(d_txt, {
    "gen_tokens": r'^sglang:generation_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)',
    "spec_accept_len": r'^sglang:spec_accept_length\{[^}]*\}\s+([0-9.eE+-]+)',
    "spec_accept_rate": r'^sglang:spec_accept_rate\{[^}]*\}\s+([0-9.eE+-]+)',
    "d_cached_tokens": r'^sglang:cached_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)',
})
print(f"[METRICS {tag}] PREFILL={p_stats} | DECODE={d_stats}")
PY
}

ensure_router() {
  wait_health "Prefill" "http://${PREFILL_IP}:${PREFILL_PORT}"
  wait_health "Decode"  "http://${DECODE_IP}:${DECODE_PORT}"

  if [ "$RESTART_ROUTER" = "1" ]; then
    pkill -f "sgl-router" 2>/dev/null || true
    sleep 1
  fi

  if curl -sf "http://127.0.0.1:${ROUTER_PORT}/health" >/dev/null 2>&1; then
    log "✅ sgl-router 已在 :${ROUTER_PORT} 运行，直接复用 (设 RESTART_ROUTER=1 可重启)"
    return 0
  fi

  if [ ! -x "$ROUTER_BIN" ]; then
    log "❌ 找不到可执行的 sgl-router: $ROUTER_BIN"
    exit 1
  fi

  log "拉起 sgl-router (:${ROUTER_PORT}) -> P=http://${PREFILL_IP}:${PREFILL_PORT}, D=http://${DECODE_IP}:${DECODE_PORT}..."
  local help_txt
  help_txt=$("$ROUTER_BIN" --help 2>&1 || true)
  local cmd=("$ROUTER_BIN" --host 0.0.0.0 --port "$ROUTER_PORT")
  if echo "$help_txt" | grep -q -- "--worker-urls"; then
    # 新版 sgl-router (对齐 PR #54661): 自动内省 /server_info 识别 prefill/decode
    cmd+=(--model-id "$SERVED_MODEL_NAME"
          --no-tokenizer
          --worker-urls "http://${PREFILL_IP}:${PREFILL_PORT}" "http://${DECODE_IP}:${DECODE_PORT}")
  elif echo "$help_txt" | grep -q -- "--pd-disaggregation"; then
    cmd+=(--pd-disaggregation
          --prefill "http://${PREFILL_IP}:${PREFILL_PORT}" "${BOOTSTRAP_PORT}"
          --decode "http://${DECODE_IP}:${DECODE_PORT}")
  else
    log "⚠️ sgl-router --help 既无 --worker-urls 也无 --pd-disaggregation，打印 --help 供检查："
    echo "$help_txt" | head -60
    exit 1
  fi

  nohup "${cmd[@]}" > "${OUT_DIR}/sgl_router.log" 2>&1 &
  sleep 3
  wait_health "sgl-router" "http://127.0.0.1:${ROUTER_PORT}"
}

run_short_sanity() {
  log "=== [Phase 1A-1] 短上下文 1P1D 端到端功能 + 精度 Sanity ==="
  python3 - "$ROUTER_PORT" "$SERVED_MODEL_NAME" <<'PY'
import json, sys, time, urllib.request
port, model = sys.argv[1], sys.argv[2]
url = f"http://127.0.0.1:{port}/v1/completions"
for idx, prompt in enumerate([
    "Compute 17 * 23 step by step and give the final integer answer:\n",
    "In one sentence, explain what Prefill-Decode disaggregation is in LLM serving.\n",
]):
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": 64,
        "temperature": 0.0,
    }).encode()
    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    txt = data["choices"][0]["text"].replace("\n", "\\n")
    usage = data.get("usage", {})
    print(f"  [Sanity #{idx+1}] {dt:.2f}s | usage={usage} | text={txt[:180]}")
PY
}

run_gsp_bench() {
  local tag="$1" sys_len="$2" q_len="$3" out_len="$4" num_prompts="$5" conc="$6" warmup="$7"
  local out_file="${OUT_DIR}/${tag}.txt"
  log "=== 运行 ${tag}: sys=${sys_len} + q=${q_len} -> out=${out_len} | N=${num_prompts}, C=${conc}, warmup=${warmup} ==="
  snapshot_metrics "${tag}_before"
  python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 127.0.0.1 --port "$ROUTER_PORT" \
    --model "$SERVED_MODEL_NAME" \
    --tokenizer "$MODEL_PATH" \
    --dataset-name generated-shared-prefix \
    --tokenize-prompt \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group "$num_prompts" \
    --gsp-system-prompt-len "$sys_len" \
    --gsp-question-len "$q_len" \
    --gsp-output-len "$out_len" \
    --seed "$SEED" \
    --max-concurrency "$conc" \
    --warmup-requests "$warmup" \
    2>&1 | tee "$out_file"
  snapshot_metrics "${tag}_after"
  log "原始客户端输出已保存: ${out_file}"
}

# ---- 主流程 ----
log "OUT_DIR = ${OUT_DIR} | MODE = ${MODE}"
ensure_router

case "$MODE" in
  router)
    log "Router 就绪，退出。"
    ;;
  smoke16k)
    run_short_sanity
    # 16K 99% (15872 + 128 -> 64): 先 C=1 跑 1 条冷启动 + 1 条热命中，再 C=4 跑 8 条
    run_gsp_bench "smoke16k_cold_and_warm_C1" 15872 128 64 2 1 0
    run_gsp_bench "smoke16k_hot_C4"           15872 128 64 8 4 0
    ;;
  smoke1m)
    # 1M/1K 单并发冒烟:
    # Step 1: 1 条冷启动 (打热 P 端 + 1 个 D rank, 测 1M 冷启动 TTFT & TPOT)
    run_gsp_bench "smoke1m_cold_C1" "$SYS_LEN_1M" "$Q_LEN_1M" "$OUT_LEN_1M" 1 1 0
    # Step 2: 2 条热命中 (测 P 端 99% 命中 + 观察 D 端是否命中)
    run_gsp_bench "smoke1m_warm_C1" "$SYS_LEN_1M" "$Q_LEN_1M" "$OUT_LEN_1M" 2 1 0
    ;;
  bench1m)
    # 先把 P + D 所有 DP rank 全部预热到同一份 990K 前缀 (C=1 顺序发 D_DP 条短输出?
    # 注意: 为确保 cache key & RNG 一致, 这里用 warmup-requests=$D_DP 在 C=1 跑 1 条短验证,
    # 因为 serving.py warmup 会自动截断 output_len<=32 且用 input_requests[0] 的完全相同 990K 前缀!)
    log "=== [Warmup] 顺序预热 ${D_DP} 条 990K 前缀 (output<=32), 打热 P 与 D 全 ${D_DP} 个 DP rank ==="
    run_gsp_bench "bench1m_warmup_dp${D_DP}" "$SYS_LEN_1M" "$Q_LEN_1M" "$OUT_LEN_1M" 1 1 "$D_DP"
    for c in $CONC_LIST; do
      n=$((c * REQ_MULT))
      [ "$n" -lt 8 ] && n=8
      run_gsp_bench "bench1m_C${c}_N${n}" "$SYS_LEN_1M" "$Q_LEN_1M" "$OUT_LEN_1M" "$n" "$c" 0
    done
    ;;
  *)
    echo "[ERROR] 未知 MODE=$MODE (可选: router | smoke16k | smoke1m | bench1m)"
    exit 2
    ;;
esac

log "✅ 全部完成！汇总目录: ${OUT_DIR}"
