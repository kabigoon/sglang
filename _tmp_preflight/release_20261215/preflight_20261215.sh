#!/usr/bin/env bash
# =============================================================================
# preflight_20261215.sh  (not part of the PR)
# Ascend/sglang release/20261215 纯P调优 5秒环境与算子自检
#
# 检查项：
#   1. 源码仓是否处于 release/20261215（且 python/ 零改动）
#   2. 已安装 sgl_kernel_npu 是否具备 #1120 W4A8 融合 GMM、#1555 swiglu_quant、
#      SLI、mHC V2/post 等算子
#   3. prepare_server_args 干跑校验 CP16 interleave / zigzag / DP2+CP8 参数合法性
# =============================================================================
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=${REPO_DIR:-/home/a00821909/sglang}
MODEL_PATH=${MODEL_PATH:-/home/weights/DeepSeek-V4.1-Flash-1017-w4a8}
EXPECTED_COMMIT_PREFIX=${EXPECTED_COMMIT_PREFIX:-3517fa1b93}

set +u
for f in /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
         /usr/local/Ascend/nnal/atb/set_env.sh; do
  [[ -f "$f" ]] && source "$f"
done
set -u
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO_DIR/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

echo "========================================================================"
echo "DeepSeek-V4.1 W4A8 纯P Preflight (Ascend/sglang release/20261215)"
echo "  REPO_DIR   : $REPO_DIR"
echo "  MODEL_PATH : $MODEL_PATH"
echo "========================================================================"

echo ""
echo ">>> [1/3] Git 分支与零代码修改校验"
HEAD_SHA=$(git -C "$REPO_DIR" rev-parse HEAD)
BRANCH_NAME=$(git -C "$REPO_DIR" branch --show-current || echo "(detached)")
DIFF_PY=$(git -C "$REPO_DIR" diff --stat -- python/sglang/srt/ || true)
echo "  branch : $BRANCH_NAME"
echo "  HEAD   : $HEAD_SHA"
if [[ "$HEAD_SHA" != "${EXPECTED_COMMIT_PREFIX}"* ]]; then
  echo "  [WARN] HEAD 不是预期基线 ${EXPECTED_COMMIT_PREFIX}，请确认已切换到 release/20261215"
fi
if [[ -n "$DIFF_PY" ]]; then
  echo "  [FAIL] python/sglang/srt/ 存在未清理改动："
  echo "$DIFF_PY"
  exit 1
else
  echo "  [PASS] python/sglang/srt/ 零改动（严格不改生产代码）"
fi
[[ -r "$MODEL_PATH/config.json" ]] || { echo "  [FAIL] 找不到权重 $MODEL_PATH/config.json"; exit 1; }
echo "  [PASS] 权重存在: $MODEL_PATH"

echo ""
echo ">>> [2/3] sgl_kernel_npu 关键算子与 release/20261215 ABI 兼容性校验"
SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1 python3 - <<'PY'
import inspect, os, sys
import torch
import torch_npu  # noqa: F401
import sgl_kernel_npu
from sglang.srt.hardware_backend.npu.utils import get_grouped_matmul_swiglu_quant

print("  sgl_kernel_npu :", sgl_kernel_npu.__file__)
ok = True

gmm_w4 = get_grouped_matmul_swiglu_quant(require_w4a8=True)
gmm_w8 = get_grouped_matmul_swiglu_quant(require_w4a8=False)
print(f"  [1] #1120/#1531 Fused GMM W4A8 : {'PASS -> ' + str(gmm_w4) if gmm_w4 else 'FAIL (None)'}")
print(f"      #1120/#1531 Fused GMM W8A8 : {'PASS -> ' + str(gmm_w8) if gmm_w8 else 'WARN (None)'}")
if gmm_w4 is None:
    ok = False

# Check #1555: sgl_kernel_npu.operators.activation.swiglu & swiglu_quant
try:
    from sgl_kernel_npu.operators import activation as npu_act
    has_swiglu = hasattr(npu_act, "swiglu")
    has_sq = hasattr(npu_act, "swiglu_quant")
    sq_sig = str(inspect.signature(npu_act.swiglu_quant)) if has_sq else "MISSING"
    print(f"  [2] #1555 activation.swiglu       : {'PASS' if has_swiglu else 'FAIL (MISSING)'}")
    print(f"      #1555 activation.swiglu_quant : {'PASS ' + sq_sig if has_sq else 'FAIL (MISSING)'}")
    if not has_swiglu or not has_sq:
        ok = False
    else:
        params = inspect.signature(npu_act.swiglu_quant).parameters
        if "limit" not in params or "clamp_before_silu" not in params:
            print("      [WARN] swiglu_quant 签名不含 limit/clamp_before_silu（开启 FUSED_GMM W4A8 走 #1531 融合路径可绕过，但 fallback 会报错）")
except Exception as e:
    print(f"  [2] #1555 activation import FAIL: {e}")
    ok = False

# Check attention / indexer / hyper_conn / experimental mhc
checks = [
    ("attention", "sgl_kernel_npu.operators.attention", ["sparse_flash_mla", "compressor_v2"]),
    ("indexer",   "sgl_kernel_npu.operators.indexer",   ["lightning_indexer_v2", "sparse_lightning_indexer"]),
    ("hyper_conn","sgl_kernel_npu.operators.hyper_conn",["mhc_pre_dpskv4", "mhc_post_dpskv4"]),
]
for label, mod, names in checks:
    try:
        m = __import__(mod, fromlist=names)
        missing = [n for n in names if not hasattr(m, n)]
        if missing:
            print(f"  [3] {label:10s}: FAIL (missing {missing})")
            ok = False
        else:
            print(f"  [3] {label:10s}: PASS ({names})")
    except Exception as e:
        print(f"  [3] {label:10s}: FAIL ({e})")
        ok = False

try:
    import sgl_kernel_npu._third_party.sgl_ops_transformer_experimental.ops.mhc as mhc_exp
    print(f"  [4] experimental.ops.mhc          : PASS ({mhc_exp.__file__})")
except Exception as e:
    print(f"  [4] experimental.ops.mhc          : WARN ({e})")

if not ok:
    sys.exit(2)
print("  >>> 所有核心算子检查通过！")
PY

echo ""
echo ">>> [3/3] prepare_server_args 启动参数干跑校验 (CP16 interleave / zigzag / DP2+CP8)"
for spec in \
  "CP16_interleave|1|16|interleave|65536|400" \
  "CP16_zigzag|1|16|zigzag|65536|400" \
  "DP2_CP8_interleave|2|8|interleave|32768|640"; do
  IFS='|' read -r label dp cp strat chunk hbuf <<< "$spec"
  printf "  %-20s : " "$label"
  REPO_DIR="$REPO_DIR" MODEL_PATH="$MODEL_PATH" \
    DP_SIZE="$dp" CP_SIZE="$cp" CP_STRATEGY="$strat" \
    CHUNK_PER_RANK="$chunk" HCCL_BUFFSIZE="$hbuf" \
    bash "$HERE/serve_pure_p_20261215.sh" --preflight
done

echo ""
echo "========================================================================"
echo "[ALL PASS] release/20261215 纯P 调优环境就绪！"
echo "========================================================================"
