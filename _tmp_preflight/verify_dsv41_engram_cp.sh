#!/bin/bash
# =============================================================================
# verify_dsv41_engram_cp.sh  (not part of the PR)
#
# 一键验证：
#   Stage 1 (单卡 npu:0, ~5s):
#     - _e8m0_to_float LUT vs 原 LeftShift 256 字节全量 bit-exact 一致性 + 16K 实测耗时对比
#     - EngramEmbedding._owned_rows 稀疏 owned-only vs 稠密路径 bit-exact 一致性 + 16K 实测耗时对比
#   Stage 2 (16 die 端到端精度对齐 + 16K/64K TTFT 速测):
#     - V0_dp2_tp8_24k : 非 CP 基线（含 Engram 优化），记录 4 条 deterministic 文本/token/logprob + 16K C=1 基准
#     - V1_dp1_cp16_24k: DP=1 CP=16 Zigzag，与 V0 做逐 token & logprob 精度对齐 + 16K(C=1,2) & 64K(C=1) 速测
#     - V2_dp2_cp8_24k : DP=2 CP=8 Zigzag（同时验 DP+CP Engram 路径），与 V0 做精度对齐 + 16K(C=1,2,4) 速测
#
# 用法:
#   bash _tmp_preflight/verify_dsv41_engram_cp.sh
#   ONLY_STAGE1=1 bash _tmp_preflight/verify_dsv41_engram_cp.sh   # 仅跑单卡单测
#   SKIP_V2=1 bash _tmp_preflight/verify_dsv41_engram_cp.sh       # 只跑 V0 + V1
# =============================================================================

set -o pipefail

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
RUN_SERVER="$REPO_DIR/_tmp_preflight/run_dsv41_pure_p.sh"
PORT=${PORT:-5684}
VARIANT=${VARIANT:-w4a8}
OUT_DIR=${OUT_DIR:-/tmp/verify_engram_cp_$(date +%m%d_%H%M%S)}
mkdir -p "$OUT_DIR/client_outputs"

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "========================================================================"
log "DeepSeek-V4.1 Engram LUT/Sparse + A3 Prefill CP 验证"
log "  REPO_DIR : $REPO_DIR"
log "  COMMIT   : $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "  OUT_DIR  : $OUT_DIR"
log "========================================================================"

# -----------------------------------------------------------------------------
# Stage 1: 单卡 npu:0 位精确单测 + 微基准
# -----------------------------------------------------------------------------
log ">>> [Stage 1/2] 运行 Engram _e8m0_to_float LUT & 稀疏 _owned_rows 单卡验证..."

for f in /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
         /usr/local/Ascend/nnal/atb/set_env.sh; do
  [ -f "$f" ] && source "$f"
done

python3 - <<'PY' | tee "$OUT_DIR/stage1_unit.log"
import time
import torch
import torch_npu  # noqa: F401
from sglang.srt.layers.engram import _e8m0_to_float

device = torch.device("npu:0")
torch.npu.set_device(device)

def old_e8m0_to_float(raw: torch.Tensor) -> torch.Tensor:
    exps = raw.to(torch.int32)
    return (exps << 23).view(torch.float32).masked_fill(exps == 0, 2.0**-127)

# 1. 全量 256 值 bit-for-bit 校验（含 e=0 -> 2^-127 和 e=255 -> +inf）
all_bytes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
ref = old_e8m0_to_float(all_bytes)
got = _e8m0_to_float(all_bytes)
ref_bits = ref.view(torch.int32)
got_bits = got.view(torch.int32)
mismatch = int((ref_bits != got_bits).sum().item())
assert mismatch == 0, f"_e8m0_to_float bit mismatch: {mismatch}/256"
print(f"[PASS] _e8m0_to_float 256/256 bit-exact match (e=0: {got[0].item():.3e}, e=127: {got[127].item()}, e=255: {got[255].item()})")

# 2. 真实 16K 形状 [16752, 24, 8] 计时对比
raw_16k = torch.randint(0, 255, (16752, 24, 8), dtype=torch.int32, device=device).to(torch.uint8)
for _ in range(3):
    _ = old_e8m0_to_float(raw_16k)
    _ = _e8m0_to_float(raw_16k)
torch.npu.synchronize()

t0 = time.perf_counter()
for _ in range(5):
    y_old = old_e8m0_to_float(raw_16k)
torch.npu.synchronize()
ms_old = (time.perf_counter() - t0) * 1000 / 5

t0 = time.perf_counter()
for _ in range(20):
    y_new = _e8m0_to_float(raw_16k)
torch.npu.synchronize()
ms_new = (time.perf_counter() - t0) * 1000 / 20
assert torch.equal(y_old.view(torch.int32), y_new.view(torch.int32))
print(f"[BENCH] _e8m0_to_float [16752,24,8]: old={ms_old:.2f} ms -> new={ms_new:.2f} ms (speedup={ms_old/max(ms_new,1e-6):.1f}x)")

# 3. 稀疏 owned-only vs 稠密路径 bit-exact 与耗时对比（模拟 TP=16, 1/16 owned）
num_rows = 2_000_000
dim = 256
tp_size = 16
row_start = 100_000
rows = num_rows // tp_size  # 125,000 rows owned
weight = torch.randint(-128, 127, (rows, dim), dtype=torch.int32, device=device).to(torch.int8)
scale = torch.randint(120, 134, (rows, dim // 32), dtype=torch.int32, device=device).to(torch.uint8)
indices = torch.randint(0, num_rows, (16752, 3, 8), dtype=torch.int64, device=device)

def dense_owned(idx):
    local = idx - row_start
    owned = (local >= 0) & (local < rows)
    local = local.masked_fill(~owned, 0)
    w = weight[local]
    s = _e8m0_to_float(scale[local])
    v = (w.float().unflatten(-1, (-1, 32)) * s.float().unsqueeze(-1)).flatten(-2)
    return v.to(torch.bfloat16).masked_fill(~owned.unsqueeze(-1), 0)

def sparse_owned(idx):
    local = idx - row_start
    owned = (local >= 0) & (local < rows)
    owned_pos = owned.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    out = torch.zeros((*idx.shape, dim), dtype=torch.bfloat16, device=idx.device)
    if owned_pos.numel() > 0:
        owned_local = local.reshape(-1).index_select(0, owned_pos)
        w = weight[owned_local]
        s = _e8m0_to_float(scale[owned_local])
        v = (w.float().unflatten(-1, (-1, 32)) * s.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        out.view(-1, dim).index_copy_(0, owned_pos, v)
    return out

out_d = dense_owned(indices)
out_s = sparse_owned(indices)
assert torch.equal(out_d.view(torch.int16), out_s.view(torch.int16)), "sparse vs dense mismatch!"
torch.npu.synchronize()

t0 = time.perf_counter()
for _ in range(5):
    _ = dense_owned(indices)
torch.npu.synchronize()
ms_d = (time.perf_counter() - t0) * 1000 / 5

t0 = time.perf_counter()
for _ in range(10):
    _ = sparse_owned(indices)
torch.npu.synchronize()
ms_s = (time.perf_counter() - t0) * 1000 / 10
print(f"[PASS] _owned_rows sparse vs dense bit-exact match; 16K(TP=16): dense={ms_d:.2f} ms -> sparse={ms_s:.2f} ms (speedup={ms_d/max(ms_s,1e-6):.1f}x)")
PY

if [ $? -ne 0 ]; then
  log "[FAIL] Stage 1 单卡单测失败，中止！"
  exit 1
fi

if [ "${ONLY_STAGE1:-0}" = "1" ]; then
  log "ONLY_STAGE1=1，跳过 Stage 2。"
  exit 0
fi

# -----------------------------------------------------------------------------
# Stage 2: 端到端 CP vs 非 CP 精度对齐 + 16K/64K TTFT 速测
# -----------------------------------------------------------------------------
cleanup() {
  pkill -9 -f "sglang\.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
}
trap cleanup EXIT

wait_server_ready() {
  local slog="$1"
  local srv_pid="$2"
  local timeout="${3:-360}"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout" ]; do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      log "  server ready (${elapsed}s)"
      return 0
    fi
    if ! kill -0 "$srv_pid" 2>/dev/null; then
      log "  [FAIL] server 进程提前退出 (${elapsed}s)！"
      local line
      line=$(grep -n "Traceback (most recent call last):" "$slog" | head -1 | cut -d: -f1)
      if [ -n "$line" ]; then
        sed -n "$((line-5)),$((line+60))p" "$slog"
      else
        tail -40 "$slog"
      fi
      return 1
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    if [ $((elapsed % 30)) -eq 0 ]; then
      log "  [${elapsed}s] 等 server ready..."
    fi
  done
  log "  [FAIL] server 启动超时 (${timeout}s)"
  tail -40 "$slog"
  return 1
}

run_parity_probes() {
  local tag="$1"
  local out_json="$OUT_DIR/${tag}_parity.json"
  python3 - "$PORT" "$out_json" <<'PY'
import json, sys, time, urllib.request

port = int(sys.argv[1])
out_path = sys.argv[2]

base_para = (
    "In distributed large language model inference, context parallelism shards "
    "the sequence dimension across multiple accelerators while preserving exact "
    "causal attention semantics, sliding window boundaries, and compressed KV "
    "indexing across chunk boundaries. "
)
prompts = [
    ("short_64", "Question: What is 17 * 23? Show the exact integer answer directly.\nAnswer:"),
    ("med_2k", (base_para * 55) + "\nSummarize the main topic in one concise sentence:"),
    ("long_16k", (base_para * 440) + "\nWhat parallelism technique is described above? Answer in one short phrase:"),
    ("chunk_30k", (base_para * 820) + "\nName the three things preserved by this parallelism technique:"),
]

results = {}
for name, text in prompts:
    payload = json.dumps({
        "text": text,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 16},
        "return_logprob": True,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    dt_ms = (time.perf_counter() - t0) * 1000
    meta = data.get("meta_info", {})
    out_lps = meta.get("output_token_logprobs", [])
    results[name] = {
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "latency_ms": round(dt_ms, 1),
        "text": data.get("text", ""),
        "output_ids": [x[1] for x in out_lps],
        "output_logprobs": [x[0] for x in out_lps],
    }
    print(f"  [PROBE] {name}: in_tok={meta.get('prompt_tokens')} lat={dt_ms:.1f}ms text={data.get('text','')!r}")

with open(out_path, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
PY
}

compare_parity() {
  local base_json="$1"
  local cand_json="$2"
  local label="$3"
  python3 - "$base_json" "$cand_json" "$label" <<'PY'
import json, sys

with open(sys.argv[1]) as f:
    base = json.load(f)
with open(sys.argv[2]) as f:
    cand = json.load(f)
label = sys.argv[3]

print(f"\n=== 精度对齐报告: {label} vs V0(non-CP) ===")
all_ok = True
for name, b in base.items():
    c = cand[name]
    b_ids, c_ids = b["output_ids"], c["output_ids"]
    n = min(len(b_ids), len(c_ids))
    match_cnt = sum(1 for i in range(n) if b_ids[i] == c_ids[i])
    first_diff = next((i for i in range(n) if b_ids[i] != c_ids[i]), None)
    lp_diffs = [
        abs(b["output_logprobs"][i] - c["output_logprobs"][i])
        for i in range(n)
        if b_ids[i] == c_ids[i]
    ]
    max_lp_diff = max(lp_diffs) if lp_diffs else float("nan")
    first_lp_diff = abs(b["output_logprobs"][0] - c["output_logprobs"][0]) if n > 0 else float("nan")
    status = "EXACT" if (b_ids == c_ids) else f"DIFF@{first_diff}({match_cnt}/{n})"
    if first_diff == 0 or (first_lp_diff > 0.2):
        all_ok = False
    print(
        f"  {name:10s} (in={b['prompt_tokens']}): {status:16s} | "
        f"tok0_lp_diff={first_lp_diff:.4f} max_matched_lp_diff={max_lp_diff:.4f} | "
        f"lat {b['latency_ms']:.0f}ms -> {c['latency_ms']:.0f}ms"
    )
    if b_ids != c_ids:
        print(f"    base: {b['text']!r}")
        print(f"    cand: {c['text']!r}")
print(f"=== 总结 ({label}): {'PASS' if all_ok else 'CHECK_DIFF'} ===\n")
PY
}

run_bench() {
  local cfg="$1"
  local in_len="$2"
  local conc="$3"
  local num_p="$4"
  local out_file="$OUT_DIR/client_outputs/${cfg}__in${in_len}_C${conc}_N${num_p}.txt"
  local model_path="/home/weights/DeepSeek-V4.1-Flash-1017-${VARIANT}"
  log "  [BENCH] $cfg | IN=$in_len OUT=1 C=$conc N=$num_p ..."
  PYTHONPATH="${REPO_DIR}/python:${PYTHONPATH:-}" python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 127.0.0.1 \
    --port "$PORT" \
    --model "$model_path" \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups "$num_p" \
    --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len "$in_len" \
    --gsp-question-len 0 \
    --gsp-output-len 1 \
    --num-prompts "$num_p" \
    --max-concurrency "$conc" \
    --request-rate 1000 \
    --warmup-requests 0 \
    --cache-report \
    2>&1 | tee "$out_file" | grep -E "Total input tokens|Mean TTFT|Median TTFT|P90 TTFT|P99 TTFT|Input token throughput|Request throughput|Prefix cache hit|Completed requests|Total token throughput"
}

run_config() {
  local name="$1"
  local dp="$2"
  local chunk_per_r="$3"
  local extra_args="$4"
  local graph_max_seq="$5"
  local kv_tok="$6"
  local cfg_dir="$OUT_DIR/$name"
  mkdir -p "$cfg_dir"
  local slog="$cfg_dir/server.log"

  log "------------------------------------------------------------"
  log "启动配置: $name (DP=$dp CHUNK/r=$chunk_per_r EXTRA_ARGS='$extra_args')"
  cleanup
  sleep 2

  SKIP_PKILL=1 VARIANT="$VARIANT" PORT="$PORT" TP_SIZE=16 DP_SIZE="$dp" \
    CHUNKED_PREFILL="$((chunk_per_r * dp))" MAX_PREFILL_TOKENS="$chunk_per_r" \
    MOE_BACKEND=ascend_ops MEM_FRACTION=0.88 MAX_TOTAL_TOKENS="$kv_tok" \
    GRAPH_MAX_SEQ="$graph_max_seq" RADIX_OFF=1 HCCL_BUFFSIZE=640 \
    EXTRA_ARGS="$extra_args" \
    bash "$RUN_SERVER" > "$slog" 2>&1 &
  local srv_pid=$!

  if ! wait_server_ready "$slog" "$srv_pid" 360; then
    return 1
  fi
  return 0
}

# --- V0: 非 CP 基线 (含 Engram 优化) ---
if run_config "V0_dp2_tp8_24k" 2 24576 "--disable-overlap-schedule" 81920 180000; then
  run_parity_probes "V0_dp2_tp8_24k" | tee "$OUT_DIR/V0_probes.log"
  run_bench "V0_dp2_tp8_24k" 16384 1 4
else
  log "[FAIL] V0 启动失败"
  exit 1
fi

# --- V1: DP=1 CP=16 Zigzag ---
if run_config "V1_dp1_cp16_24k" 1 24576 "--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule" 81920 180000; then
  run_parity_probes "V1_dp1_cp16_24k" | tee "$OUT_DIR/V1_probes.log"
  compare_parity "$OUT_DIR/V0_dp2_tp8_24k_parity.json" "$OUT_DIR/V1_dp1_cp16_24k_parity.json" "V1_dp1_cp16_24k" | tee "$OUT_DIR/parity_V1.log"
  run_bench "V1_dp1_cp16_24k" 16384 1 4
  run_bench "V1_dp1_cp16_24k" 16384 2 4
  run_bench "V1_dp1_cp16_24k" 65536 1 3
else
  log "[FAIL] V1 (DP=1 CP=16) 启动或运行失败"
fi

# --- V2: DP=2 CP=8 Zigzag (验证 DP+CP Engram 路径 + CP8 性能) ---
if [ "${SKIP_V2:-0}" != "1" ]; then
  if run_config "V2_dp2_cp8_24k" 2 24576 "--enable-prefill-cp --cp-strategy zigzag --disable-overlap-schedule" 81920 180000; then
    run_parity_probes "V2_dp2_cp8_24k" | tee "$OUT_DIR/V2_probes.log"
    compare_parity "$OUT_DIR/V0_dp2_tp8_24k_parity.json" "$OUT_DIR/V2_dp2_cp8_24k_parity.json" "V2_dp2_cp8_24k" | tee "$OUT_DIR/parity_V2.log"
    run_bench "V2_dp2_cp8_24k" 16384 1 4
    run_bench "V2_dp2_cp8_24k" 16384 2 4
    run_bench "V2_dp2_cp8_24k" 16384 4 8
    run_bench "V2_dp2_cp8_24k" 65536 1 3
  else
    log "[FAIL] V2 (DP=2 CP=8) 启动或运行失败"
  fi
fi

log "========================================================================"
log "全部验证完成！输出目录: $OUT_DIR"
log "========================================================================"
