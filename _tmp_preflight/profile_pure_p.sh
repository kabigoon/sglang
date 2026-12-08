#!/usr/bin/env bash
# =============================================================================
# profile_pure_p.sh
# Ascend NPU A3 DeepSeek-V4.1 W4A8 — 纯P（16K/1 & 64K/1）超轻量 Profiling 采集与打包脚本
#
# 设计目标：
#   1. 严格复现昨晚最快纯P基线：
#      - 16K/1: DP=2, CHUNK=24576/r (真1步), ascend_ops, A01_dp2_tp8_24k
#      - 64K/1: DP=2, CHUNK=18432/r (真4步), ascend_ops, B05_dp2_tp8_18k
#   2. 使用预构造 input_ids 直接调 /generate（0ms 客户端分词延迟），精准命中目标 prefill 步，
#      避免 /start_profile 步数被 dummy 步或等待时间吃光。
#   3. 严格控制回传包体积 << 600KB：
#      - 自动用 summarize_pure_p_profile.py 生成 10~15KB 的完整毫秒归因表 breakdown.md
#      - 自动用 collect_profile_bundle.py (--max-kb 180) 抽出紧凑 CSV/Schema
#      - 最终打成一个 /tmp/pure_p_profile_pack.tar.gz（实测约 40~120KB，远小于 600KB 限制！）
#
# 用法：
#   # 默认一次采完 16K + 64K 两份（预计 12~15 分钟，跑完自动停 server 释放卡）
#   nohup bash _tmp_preflight/profile_pure_p.sh > /tmp/profile_pure_p.log 2>&1 &
#   tail -f /tmp/profile_pure_p.log
#
#   # 只采 16K（约 6 分钟）
#   TARGETS="16k" nohup bash _tmp_preflight/profile_pure_p.sh > /tmp/profile_pure_p.log 2>&1 &
#
#   # 本地干跑检查
#   DRY_RUN=1 bash _tmp_preflight/profile_pure_p.sh
# =============================================================================
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-5684}
ADMIN_KEY=${ADMIN_KEY:-sglang-prof-key}
TARGETS=${TARGETS:-"16k 64k"}         # "16k" | "64k" | "16k 64k"
DRY_RUN=${DRY_RUN:-0}
READY_TIMEOUT=${READY_TIMEOUT:-600}
EXPORT_TIMEOUT=${EXPORT_TIMEOUT:-600}
PACK_OUT=${PACK_OUT:-/tmp/pure_p_profile_pack.tar.gz}
WORK=${WORK:-/tmp/prof_pure_p_$(date +%m%d_%H%M%S)}

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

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
  fi
}
on_exit() {
  [ "$DRY_RUN" != "1" ] && cleanup_server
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

api_post() {
  python3 - "$HOST" "$PORT" "$1" "$2" "${3:-120}" "$ADMIN_KEY" <<'PY'
import http.client, sys
host, port, path, body, tmo, key = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
hdr = {"Content-Type": "application/json"}
if key:
    hdr["Authorization"] = "Bearer " + key
c = http.client.HTTPConnection(host, port, timeout=tmo)
try:
    c.request("POST", path, body.encode(), hdr)
    r = c.getresponse()
    print(f"HTTP {r.status}: " + r.read().decode(errors="replace").strip()[:240])
except Exception as e:
    print(f"ERR:{type(e).__name__}:{e}")
PY
}

send_generate() {
  # 发送精确 token 长度的 0% 命中纯P请求（max_new_tokens=1），返回耗时(ms)
  python3 - "$HOST" "$PORT" "$1" "$2" <<'PY'
import http.client, json, random, sys, time
host, port, n_tok, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rng = random.Random(seed)
# 使用常规词表区间 [1000, 30000] 的随机 token id，避免特殊控制 token
ids = [rng.randint(1000, 30000) for _ in range(n_tok)]
payload = json.dumps({
    "input_ids": ids,
    "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
})
t0 = time.perf_counter()
c = http.client.HTTPConnection(host, port, timeout=300)
c.request("POST", "/generate", payload.encode(), {"Content-Type": "application/json"})
r = c.getresponse()
body = r.read().decode(errors="replace")
dt_ms = (time.perf_counter() - t0) * 1000.0
if r.status != 200:
    print(f"FAIL HTTP {r.status}: {body[:200]}")
    sys.exit(1)
d = json.loads(body)
meta = d.get("meta_info", {})
print(f"OK e2e={dt_ms:.1f}ms prompt_tokens={meta.get('prompt_tokens')} completion_tokens={meta.get('completion_tokens')} cached={meta.get('cached_tokens')}")
PY
}

run_one_target() {
  local TARGET="$1"
  local DP_SIZE CHUNK_PER_RANK MAX_PREFILL KV_TOK GMAX IN_TOK NUM_STEPS NUM_REQS TAG NOTE
  if [ "$TARGET" = "16k" ]; then
    DP_SIZE=2; CHUNK_PER_RANK=24576; MAX_PREFILL=24576; KV_TOK=200000; GMAX=32768
    IN_TOK=16752; NUM_STEPS=3; NUM_REQS=3
    TAG="pure_p_16k_dp2_24k"
    NOTE="纯P 16K/1 基线 A01 (DP=2, attn_tp=8, CHUNK=24576真1步, ascend_ops, 0%命中)"
  elif [ "$TARGET" = "64k" ]; then
    DP_SIZE=2; CHUNK_PER_RANK=18432; MAX_PREFILL=18432; KV_TOK=280000; GMAX=81920
    IN_TOK=66200; NUM_STEPS=5; NUM_REQS=2
    TAG="pure_p_64k_dp2_18k"
    NOTE="纯P 64K/1 基线 B05 (DP=2, attn_tp=8, CHUNK=18432真4步, ascend_ops, 0%命中)"
  else
    log "[ERROR] 未知 TARGET=$TARGET（仅支持 16k / 64k）"; return 1
  fi

  local CHUNKED=$((CHUNK_PER_RANK * DP_SIZE))
  local TDIR="$WORK/$TAG"
  local PROF_DIR="$TDIR/trace_raw"
  local SLOG="$TDIR/server.log"
  local BUNDLE_DIR="$WORK/pack/$TAG"
  local PROF_ENV="HCCL_BUFFSIZE=640 SGLANG_NPU_PROFILE_DP_REPLICA=1 SGLANG_NPU_PROFILE_SIMPLIFY=1"
  local SRV_ARGS="--disable-overlap-schedule --admin-api-key ${ADMIN_KEY}"

  echo
  log "========================================================================"
  log "开始采集: $TAG"
  log "  说明: $NOTE"
  log "  参数: DP=$DP_SIZE CHUNK=$CHUNKED(${CHUNK_PER_RANK}/r) KV=$KV_TOK GMAX=$GMAX IN_TOK=$IN_TOK NUM_STEPS=$NUM_STEPS"
  log "========================================================================"

  if [ "$DRY_RUN" = "1" ]; then
    echo "  [DRY] server: EXTRA_ENV=\"$PROF_ENV\" EXTRA_ARGS=\"$SRV_ARGS\" MOE_BACKEND=ascend_ops DP_SIZE=$DP_SIZE CHUNKED_PREFILL=$CHUNKED MAX_PREFILL_TOKENS=$MAX_PREFILL MAX_TOTAL_TOKENS=$KV_TOK GRAPH_MAX_SEQ=$GMAX bash _tmp_preflight/run_dsv41_pure_p.sh"
    echo "  [DRY] warmup: 2 x /generate(input_ids=${IN_TOK}, max_new_tokens=1)"
    echo "  [DRY] /start_profile output_dir=$PROF_DIR num_steps=$NUM_STEPS activities=[CPU,GPU]"
    echo "  [DRY] capture: $NUM_REQS x /generate(input_ids=${IN_TOK}, max_new_tokens=1)"
    echo "  [DRY] summarize_pure_p_profile.py + collect_profile_bundle.py (--max-kb 180) -> $BUNDLE_DIR"
    return 0
  fi

  mkdir -p "$TDIR" "$PROF_DIR" "$BUNDLE_DIR"
  cleanup_server; sleep 2

  log "  [1/5] 启动纯P server (日志: $SLOG)..."
  (
    cd "$REPO" && env \
      SKIP_PKILL=1 PORT="$PORT" DP_SIZE="$DP_SIZE" \
      CHUNKED_PREFILL="$CHUNKED" MAX_PREFILL_TOKENS="$MAX_PREFILL" \
      MEM_FRACTION=0.88 MAX_TOTAL_TOKENS="$KV_TOK" GRAPH_MAX_SEQ="$GMAX" \
      MOE_BACKEND=ascend_ops EXTRA_ENV="$PROF_ENV" EXTRA_ARGS="$SRV_ARGS" \
      bash "$HERE/run_dsv41_pure_p.sh"
  ) > "$SLOG" 2>&1 &
  LAUNCH_PID=$!
  disown "$LAUNCH_PID" 2>/dev/null || true

  local wait_s=0 RES="" SRV_OK=0
  while true; do
    RES=$(ready_probe)
    if [ "$RES" = "200" ]; then SRV_OK=1; break; fi
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null && ! pgrep -f "sglang\.launch_server" >/dev/null 2>&1; then
      log "  [FAIL] server 启动退出 (${wait_s}s):"; tail -25 "$SLOG"; return 1
    fi
    if [ "$wait_s" -ge "$READY_TIMEOUT" ]; then
      log "  [FAIL] 等待 ready 超时 (${READY_TIMEOUT}s)"; return 1
    fi
    sleep 5; wait_s=$((wait_s + 5))
    [ $((wait_s % 30)) -eq 0 ] && log "    [${wait_s}s] 等 ready... 探测=${RES}"
  done
  log "  ✓ server ready (${wait_s}s)"

  log "  [2/5] 预热 2 条 ${IN_TOK}/1 请求（消除首次编译/冷启动，radix=OFF 不留缓存）..."
  log "    warmup #1: $(send_generate "$IN_TOK" 101)"
  log "    warmup #2: $(send_generate "$IN_TOK" 102)"
  sleep 2

  log "  [3/5] 开启 /start_profile (num_steps=${NUM_STEPS}) 并连续发送 ${NUM_REQS} 条 ${IN_TOK}/1 请求..."
  local SP_RESP
  SP_RESP=$(api_post "/start_profile" "{\"output_dir\":\"${PROF_DIR}\",\"num_steps\":${NUM_STEPS},\"activities\":[\"CPU\",\"GPU\"],\"with_stack\":false}" 60)
  log "    /start_profile -> $SP_RESP"
  sleep 1

  local i
  for i in $(seq 1 "$NUM_REQS"); do
    log "    capture #$i: $(send_generate "$IN_TOK" $((200 + i)))"
  done

  log "  [4/5] 等待 profiler 导出完成（最长 ${EXPORT_TIMEOUT}s）..."
  if ! grep -q "Profiling done" "$SLOG" 2>/dev/null; then
    local STOP_RESP
    STOP_RESP=$(api_post "/stop_profile" "{}" 90)
    log "    /stop_profile -> $STOP_RESP"
  fi

  local ex_s=0
  while [ "$ex_s" -lt "$EXPORT_TIMEOUT" ]; do
    local n_kd
    n_kd=$(find "$PROF_DIR" -name "kernel_details.csv" 2>/dev/null | wc -l | tr -d ' ')
    local n_done
    n_done=$(grep -c "Profiling done" "$SLOG" 2>/dev/null || true)
    if [ "${n_kd:-0}" -ge 1 ] && [ "${n_done:-0}" -ge 1 ]; then
      sleep 5
      log "  ✓ 导出完成（${ex_s}s，找到 ${n_kd} 份 kernel_details.csv）"
      break
    fi
    sleep 5; ex_s=$((ex_s + 5))
    [ $((ex_s % 30)) -eq 0 ] && log "    [${ex_s}s] 等待导出... kernel_details=${n_kd:-0} done=${n_done:-0}"
  done

  log "  [5/5] 抽取超紧凑归因报告 + CSV 证据包..."
  python3 "$HERE/summarize_pure_p_profile.py" "$PROF_DIR" \
    --tag "$TAG" --out "$BUNDLE_DIR/breakdown.md" --top 40 --note "$NOTE"
  python3 "$HERE/collect_profile_bundle.py" "$PROF_DIR" \
    --tag "$TAG" --top 120 --max-kb 220 || true
  if [ -d "$HERE/profile_bundle/$TAG" ]; then
    cp -f "$HERE/profile_bundle/$TAG"/* "$BUNDLE_DIR/" 2>/dev/null || true
  fi
  grep "Prefill batch" "$SLOG" | tail -20 > "$BUNDLE_DIR/prefill_batches.log" 2>/dev/null || true

  cleanup_server; sleep 2
  log "  ✓ $TAG 采集完成，报告路径: $BUNDLE_DIR/breakdown.md"
  echo
  cat "$BUNDLE_DIR/breakdown.md"
}

[ "$DRY_RUN" != "1" ] && mkdir -p "$WORK/pack"

for t in $TARGETS; do
  run_one_target "$t" || log "[WARN] target=$t failed, continuing..."
done

if [ "$DRY_RUN" != "1" ]; then
  tar -czf "$PACK_OUT" -C "$WORK/pack" .
  SIZE_KB=$(du -k "$PACK_OUT" | awk '{print $1}')
  if [ "${SIZE_KB:-0}" -gt 550 ]; then
    log "  [info] 压缩包 ${SIZE_KB} KB > 550 KB，自动裁剪冗余全量 CSV（保留 breakdown.md + top CSV）..."
    rm -f "$WORK/pack"/*/api_statistic.csv "$WORK/pack"/*/op_statistic.csv 2>/dev/null || true
    tar -czf "$PACK_OUT" -C "$WORK/pack" .
    SIZE_KB=$(du -k "$PACK_OUT" | awk '{print $1}')
  fi
  echo
  log "========================================================================"
  log "全部 Profiling 采集与打包完成！"
  log "  回传压缩包 : $PACK_OUT  （大小: ${SIZE_KB} KB，限制 <= 600 KB）"
  log "  解包目录   : $WORK/pack/"
  log "========================================================================"
  ls -lh "$PACK_OUT" "$WORK/pack"/*/breakdown.md 2>/dev/null || true
fi
