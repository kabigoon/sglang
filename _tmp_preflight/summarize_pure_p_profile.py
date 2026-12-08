#!/usr/bin/env python3
"""summarize_pure_p_profile.py — 从 Ascend NPU profiler 产物生成超紧凑(<20KB)纯P性能归因报告。

输入：profiler output_dir（含多个 *_ascend_pt 目录，例如 DP0 active rank 和 DP1 idle rank）。
输出：breakdown.md（含 active vs idle DP 对比、Stream 汇总、大类算子毫秒占比、Top-40 Name+Shape 算子表、
      以及按步/时间跨度估算的 Host 气泡占比），可直接粘贴或打进 <600KB 的证据压缩包。
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict


def to_float(v, default: float = 0.0) -> float:
    try:
        s = str(v).strip()
        if not s or s.upper() == "N/A":
            return default
        return float(s)
    except Exception:
        return default


def read_csv(path: str) -> tuple[list[str], list[dict]]:
    if not os.path.isfile(path):
        return [], []
    with open(path, newline="", errors="replace") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def classify_op(name: str, op_type: str) -> str:
    s = f"{name} {op_type}".lower()
    if any(k in s for k in ("hccl", "hcom_", "allreduce", "allgather", "reducescatter", "alltoall", "broadcast")):
        if "alltoall" in s:
            return "MoE_Comm_AllToAll"
        return "HCCL_Comm_Other"
    if any(k in s for k in ("dispatch", "combine", "moe_distribute", "cam_moe")):
        return "MoE_Comm_AllToAll"
    if any(k in s for k in ("lightning_indexer", "indexer", "topk_indexer", "qli", "qsli")):
        return "Indexer"
    if any(k in s for k in ("compressor", "kv_compress")):
        return "Compressor"
    if any(k in s for k in ("sparse_flash", "flash_attention", "flash_mla", "fused_infer_attention", "attention", "mla")):
        return "Attention"
    if any(k in s for k in ("mhc", "sinkhorn", "hc_pre", "hc_post", "hyper_conn")):
        return "mHC"
    if any(k in s for k in ("grouped_matmul", "groupedmatmul", "gmm", "moe_token", "routing", "unpermute", "permute")):
        return "MoE_Compute"
    if any(k in s for k in ("engram", "hash")):
        return "Engram"
    if any(k in s for k in ("matmul", "batchmatmul", "gemm", "linear", "quant_batch_matmul", "weight_quant_batchmatmul")):
        return "Dense_GEMM"
    if any(k in s for k in ("rms_norm", "rmsnorm", "layernorm", "rotary", "rope", "swiglu", "silu", "gelu", "quant", "dequant")):
        return "Norm_RoPE_Quant_Act"
    if any(k in s for k in ("transpose", "concat", "slice", "copy", "memcpy", "cast", "fill", "scatter", "gather", "index", "pad", "reshape", "contiguous")):
        return "Mem_Copy_Index_Cast"
    return "Other"


def analyze_rank_dir(rank_dir: str) -> dict:
    out_dir = os.path.join(rank_dir, "ASCEND_PROFILER_OUTPUT")
    kd_path = os.path.join(out_dir, "kernel_details.csv")
    fields, rows = read_csv(kd_path)
    if not rows:
        return {"name": os.path.basename(rank_dir), "rows": 0}

    # Build per-stream, per-category, per-(name, shape) stats, and wall-clock span
    min_start = None
    max_end = None
    total_dur_us = 0.0
    streams = defaultdict(lambda: {"n": 0, "dur": 0.0})
    cats = defaultdict(lambda: {"n": 0, "dur": 0.0})
    grouped = defaultdict(lambda: {
        "n": 0, "dur": 0.0, "type": "", "core": "",
        "mac_sum": 0.0, "mac_w": 0.0, "vec_sum": 0.0, "vec_w": 0.0, "mte2_sum": 0.0, "mte2_w": 0.0,
    })

    # Interval merge on all streams to measure true NPU active time vs idle bubble
    intervals: list[tuple[float, float]] = []

    for r in rows:
        dur = to_float(r.get("Duration(us)"))
        st = to_float(r.get("Start Time(us)"), -1.0)
        sid = (r.get("Stream ID") or "?").strip()
        name = (r.get("Name") or "?").strip()
        op_type = (r.get("Type") or "").strip()
        core = (r.get("Accelerator Core") or "").strip()
        shapes = (r.get("Input Shapes") or "").strip().strip('"')

        total_dur_us += dur
        streams[sid]["n"] += 1
        streams[sid]["dur"] += dur

        cat = classify_op(name, op_type)
        cats[cat]["n"] += 1
        cats[cat]["dur"] += dur

        key = (name, op_type, shapes[:80])
        g = grouped[key]
        g["n"] += 1
        g["dur"] += dur
        g["type"] = op_type
        g["core"] = core
        for col, sk, wk in (
            ("aic_mac_ratio", "mac_sum", "mac_w"),
            ("aiv_vec_ratio", "vec_sum", "vec_w"),
        ):
            v = to_float(r.get(col), -1.0)
            if v >= 0.0 and dur > 0:
                g[sk] += v * dur
                g[wk] += dur
        mte2_aic = to_float(r.get("aic_mte2_ratio"), -1.0)
        mte2_aiv = to_float(r.get("aiv_mte2_ratio"), -1.0)
        mte2_v = max(mte2_aic, mte2_aiv)
        if mte2_v >= 0.0 and dur > 0:
            g["mte2_sum"] += mte2_v * dur
            g["mte2_w"] += dur

        if st >= 0.0 and dur > 0.0:
            en = st + dur
            if min_start is None or st < min_start:
                min_start = st
            if max_end is None or en > max_end:
                max_end = en
            intervals.append((st, en))

    # Merge intervals to compute union active time (exact NPU busy time across all streams)
    busy_us = 0.0
    if intervals:
        intervals.sort()
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                if e > cur_e:
                    cur_e = e
            else:
                busy_us += (cur_e - cur_s)
                cur_s, cur_e = s, e
        busy_us += (cur_e - cur_s)

    wall_us = (max_end - min_start) if (min_start is not None and max_end is not None and max_end > min_start) else total_dur_us
    bubble_us = max(0.0, wall_us - busy_us)
    overlap_us = max(0.0, total_dur_us - busy_us)

    _, step_rows = read_csv(os.path.join(out_dir, "step_trace_time.csv"))

    return {
        "name": os.path.basename(rank_dir),
        "rows": len(rows),
        "wall_ms": wall_us / 1000.0,
        "busy_ms": busy_us / 1000.0,
        "bubble_ms": bubble_us / 1000.0,
        "bubble_pct": 100.0 * bubble_us / wall_us if wall_us > 0 else 0.0,
        "sum_kernel_ms": total_dur_us / 1000.0,
        "overlap_ms": overlap_us / 1000.0,
        "streams": streams,
        "cats": cats,
        "grouped": grouped,
        "step_rows": step_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prof_dir", help="Profiler output dir containing *_ascend_pt")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True, help="Output markdown path")
    ap.add_argument("--top", type=int, default=35)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    cands = sorted(glob.glob(os.path.join(args.prof_dir, "*_ascend_pt")))
    if not cands and os.path.isdir(os.path.join(args.prof_dir, "ASCEND_PROFILER_OUTPUT")):
        cands = [args.prof_dir]
    if not cands:
        sys.exit(f"No *_ascend_pt found under {args.prof_dir}")

    rank_stats = [analyze_rank_dir(d) for d in cands]
    rank_stats.sort(key=lambda d: d.get("rows", 0), reverse=True)
    active = rank_stats[0]

    lines = [
        f"# Pure-P NPU Profile Breakdown — `{args.tag}`",
        "",
        f"- 源目录: `{args.prof_dir}`",
    ]
    if args.note:
        lines.append(f"- 说明: {args.note}")
    lines += [
        f"- 采集到 rank 数: `{len(rank_stats)}`（按 kernel 数排序，首位为活跃 DP rank）",
        "",
        "## 1. 各采集 Rank 总览（活跃 DP vs 空闲 DP + 气泡/多流重叠）",
        "",
        "| Rank 目录 | Kernels | 墙钟跨度 (ms) | NPU 忙碌 (ms) | 空隙/气泡 (ms) | 气泡占比 | 算子累加耗时 (ms) | 多流重叠 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for st in rank_stats:
        if st["rows"] == 0:
            lines.append(f"| `{st['name']}` | 0 | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| `{st['name']}` | {st['rows']} | **{st['wall_ms']:.1f}** | {st['busy_ms']:.1f} | "
                f"{st['bubble_ms']:.1f} | **{st['bubble_pct']:.1f}%** | {st['sum_kernel_ms']:.1f} | {st['overlap_ms']:.1f} |"
            )

    if active["rows"] == 0:
        open(args.out, "w").write("\n".join(lines) + "\n")
        return

    if active["step_rows"]:
        lines += ["", "## 2. Step Trace Time（每步耗时）", ""]
        cols = list(active["step_rows"][0].keys())
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for r in active["step_rows"][:12]:
            lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")

    tot_k = active["sum_kernel_ms"] or 1.0
    wall = active["wall_ms"] or 1.0
    lines += [
        "",
        f"## 3. 活跃 Rank（`{active['name']}`）算子大类耗时分布",
        "",
        "| 大类 | 调用次数 | 累加耗时 (ms) | 占算子总耗时 | 占墙钟跨度 | 平均单次 (us) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat, v in sorted(active["cats"].items(), key=lambda kv: -kv[1]["dur"]):
        ms = v["dur"] / 1000.0
        avg_us = v["dur"] / v["n"] if v["n"] else 0.0
        lines.append(
            f"| **{cat}** | {v['n']} | **{ms:.1f}** | {100.0 * ms / tot_k:.1f}% | "
            f"{100.0 * ms / wall:.1f}% | {avg_us:.1f} |"
        )

    lines += [
        "",
        "## 4. Stream 汇总（Top 8）",
        "",
        "| Stream ID | Kernels | 累加耗时 (ms) | 占算子总耗时 |",
        "|---|---:|---:|---:|",
    ]
    for sid, v in sorted(active["streams"].items(), key=lambda kv: -kv[1]["dur"])[:8]:
        ms = v["dur"] / 1000.0
        lines.append(f"| `{sid}` | {v['n']} | {ms:.1f} | {100.0 * ms / tot_k:.1f}% |")

    lines += [
        "",
        f"## 5. Top {args.top} 热点算子（按 Name + Input Shapes 聚合）",
        "",
        "| # | 大类 | Name | Type | Core | 次数 | 总耗时(ms) | 占比 | 均耗时(us) | MAC | VEC | MTE2 | Input Shapes |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    ranked = sorted(active["grouped"].items(), key=lambda kv: -kv[1]["dur"])[: args.top]
    for idx, ((name, op_type, shapes), g) in enumerate(ranked, 1):
        ms = g["dur"] / 1000.0
        avg_us = g["dur"] / g["n"] if g["n"] else 0.0
        mac = f"{g['mac_sum']/g['mac_w']:.2f}" if g["mac_w"] > 0 else "-"
        vec = f"{g['vec_sum']/g['vec_w']:.2f}" if g["vec_w"] > 0 else "-"
        mte2 = f"{g['mte2_sum']/g['mte2_w']:.2f}" if g["mte2_w"] > 0 else "-"
        cat = classify_op(name, op_type)
        lines.append(
            f"| {idx} | {cat} | `{name[:42]}` | `{op_type[:22]}` | {g['core']} | {g['n']} | "
            f"**{ms:.1f}** | {100.0 * ms / tot_k:.1f}% | {avg_us:.1f} | {mac} | {vec} | {mte2} | `{shapes[:55]}` |"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(lines) + "\n")
    print(f"[ok] wrote {args.out} ({os.path.getsize(args.out)/1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
