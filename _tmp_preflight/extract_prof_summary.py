#!/usr/bin/env python3
"""Extract a compact (<500 KB) Ascend PyTorch Profiler summary for feature study.

Designed for DeepSeek-V4.1 on Ascend A3 (torch_npu.profiler *_ascend_pt dirs).
Summarizes model config, overall kernel/task breakdown, AI_CPU hotspots,
collective stats, and sequential kernel windows around Engram (or custom regex).

Example:
  python3 _tmp_preflight/extract_prof_summary.py \
      --prof-dir /tmp/localhost.localdomain_442509_20261208023345346_ascend_pt \
      --out _tmp_preflight/engram_prof_summary.txt
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


def _pick_col(cols: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        for c in cols:
            if cand.lower() in c.lower():
                return c
    return None


def _to_float(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s or s.upper() == "N/A":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _short_shape(s: Optional[str], limit: int = 72) -> str:
    if not s:
        return ""
    s = s.replace('"', "").replace("\n", " ").strip()
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _resolve_output_dir(prof_dir: str) -> Tuple[str, str]:
    """Return (root_dir, ascend_profiler_output_dir)."""
    prof_dir = os.path.abspath(prof_dir)
    if os.path.basename(prof_dir) == "ASCEND_PROFILER_OUTPUT":
        return os.path.dirname(prof_dir), prof_dir
    sub = os.path.join(prof_dir, "ASCEND_PROFILER_OUTPUT")
    if os.path.isdir(sub):
        return prof_dir, sub
    # Fallback: search one level deeper for *_ascend_pt/ASCEND_PROFILER_OUTPUT
    matches = sorted(glob.glob(os.path.join(prof_dir, "*", "ASCEND_PROFILER_OUTPUT")))
    if matches:
        return os.path.dirname(matches[0]), matches[0]
    return prof_dir, prof_dir


def _extract_model_config(model_cfg: str) -> List[str]:
    out = ["=== 1. Model Config (DSV4.1 & Engram) ==="]
    if not model_cfg or not os.path.isfile(model_cfg):
        out.append(f"  [skip] config not found: {model_cfg}")
        return out
    try:
        cfg = json.load(open(model_cfg))
    except Exception as e:
        out.append(f"  [error] failed to read {model_cfg}: {e}")
        return out
    wanted = [
        "architectures",
        "num_hidden_layers",
        "hidden_size",
        "hc_mult",
        "first_k_dense_replace",
        "num_routed_experts",
        "num_experts_per_tok",
        "n_shared_experts",
        "compress_ratios",
        "index_source_layer_ids",
        "candidate_source_layer_id",
        "swa_window_size",
        "sliding_window",
    ]
    engram_keys = sorted(k for k in cfg if "engram" in k.lower())
    seen = set()
    for k in engram_keys + wanted:
        if k in cfg and k not in seen:
            seen.add(k)
            val = cfg[k]
            s = json.dumps(val, ensure_ascii=False)
            if len(s) > 200:
                s = s[:197] + "..."
            out.append(f"  {k}: {s}")
    return out


def _extract_dir_meta(root_dir: str, out_dir: str) -> List[str]:
    out = ["", "=== 2. Profiler Output Files & Metadata ==="]
    out.append(f"  root_dir: {root_dir}")
    out.append(f"  out_dir : {out_dir}")
    if os.path.isdir(out_dir):
        for name in sorted(os.listdir(out_dir)):
            p = os.path.join(out_dir, name)
            if os.path.isfile(p):
                out.append(f"  {name:38s} {os.path.getsize(p)/1024:10.1f} KB")
    for info_path in sorted(glob.glob(os.path.join(root_dir, "profiler_info_*.json")))[:2]:
        out.append(f"\n  -- {os.path.basename(info_path)} --")
        try:
            data = json.load(open(info_path))
            txt = json.dumps(data, indent=2, ensure_ascii=False)
            for line in txt.splitlines()[:35]:
                out.append("  " + line)
        except Exception as e:
            out.append(f"  [error] {e}")
    step_csv = os.path.join(out_dir, "step_trace_time.csv")
    if os.path.isfile(step_csv):
        out.append("\n  -- step_trace_time.csv (first 25 lines) --")
        with open(step_csv) as f:
            for i, line in enumerate(f):
                if i >= 25:
                    break
                out.append("  " + line.rstrip())
    return out


def _extract_comm_json(out_dir: str) -> List[str]:
    p = os.path.join(out_dir, "communication.json")
    if not os.path.isfile(p):
        return []
    out = ["", "=== 3. Collective Communication Summary (communication.json) ==="]
    try:
        data = json.load(open(p))
    except Exception as e:
        out.append(f"  [error] {e}")
        return out
    items: List[Tuple[float, str]] = []
    # Handles both {step: {op_name: {"Communication Time Info": ...}}} and flat dicts
    def walk(obj: Any, prefix: str = "") -> None:
        if not isinstance(obj, dict):
            return
        if "Communication Time Info" in obj:
            ti = obj["Communication Time Info"] or {}
            bi = obj.get("Communication Bandwidth Info") or {}
            elapse = _to_float(ti.get("Elapse Time(ms)"))
            transit = _to_float(ti.get("Transit Time(ms)"))
            wait = _to_float(ti.get("Wait Time(ms)"))
            sync = _to_float(ti.get("Synchronization Time(ms)"))
            bw_parts = []
            for k, v in bi.items():
                if isinstance(v, dict) and _to_float(v.get("Transit Size(MB)")) > 0:
                    bw_parts.append(
                        f"{k}:{_to_float(v.get('Transit Size(MB)')):.2f}MB"
                        f"@{_to_float(v.get('Bandwidth(GB/s)')):.1f}GB/s"
                    )
            items.append(
                (
                    elapse,
                    f"  {prefix:52s} elapse={elapse:7.3f}ms transit={transit:7.3f}ms "
                    f"wait={wait:7.3f}ms sync={sync:7.3f}ms | {' '.join(bw_parts)}",
                )
            )
            return
        for k, v in obj.items():
            walk(v, f"{prefix}/{k}" if prefix else str(k))

    walk(data)
    items.sort(key=lambda x: -x[0])
    out.append(f"  total comm entries: {len(items)} (showing top 35 by elapse)")
    for _, line in items[:35]:
        out.append(line)
    return out


def _extract_op_statistic(out_dir: str) -> List[str]:
    p = os.path.join(out_dir, "op_statistic.csv")
    if not os.path.isfile(p):
        return []
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return []
    cols = list(rows[0].keys())
    tkey = _pick_col(cols, ("Total Time(us)", "Total Time"))
    if tkey:
        rows.sort(key=lambda r: _to_float(r.get(tkey)), reverse=True)
    out = ["", f"=== 4. op_statistic.csv (top 40 of {len(rows)}) ==="]
    for r in rows[:40]:
        out.append("  " + " | ".join(f"{k}={v}" for k, v in r.items() if v not in (None, "")))
    return out


def _format_kernel_row(
    idx: int,
    r: Dict[str, str],
    t0_us: float,
    col_start: Optional[str],
    col_dur: Optional[str],
    col_task: Optional[str],
    col_type: Optional[str],
    col_name: str,
    col_in_sh: Optional[str],
    col_out_sh: Optional[str],
    col_in_dt: Optional[str],
) -> str:
    rel_ms = (_to_float(r.get(col_start)) - t0_us) / 1000.0 if col_start else 0.0
    dur = _to_float(r.get(col_dur)) if col_dur else 0.0
    tk = (r.get(col_task) or "?")[:14] if col_task else "?"
    tp = (r.get(col_type) or r.get(col_name) or "?")[:32]
    nm = (r.get(col_name) or "?")[:42]
    in_sh = _short_shape(r.get(col_in_sh) if col_in_sh else "", 56)
    out_sh = _short_shape(r.get(col_out_sh) if col_out_sh else "", 40)
    dt = _short_shape(r.get(col_in_dt) if col_in_dt else "", 28)
    extra = f"in={in_sh}" if in_sh else ""
    if out_sh:
        extra += f" -> out={out_sh}"
    if dt:
        extra += f" [{dt}]"
    name_tag = f" ({nm})" if nm != tp else ""
    return f"    #{idx:05d} t={rel_ms:9.3f}ms dur={dur:8.2f}us [{tk:14s}] {tp}{name_tag} | {extra}"


def _extract_kernel_details(
    out_dir: str,
    anchor_regex: Optional[str],
    max_windows: int,
) -> List[str]:
    p = os.path.join(out_dir, "kernel_details.csv")
    if not os.path.isfile(p):
        return ["", "=== 5. kernel_details.csv ===", "  [skip] kernel_details.csv not found"]

    rows = list(csv.DictReader(open(p)))
    out = ["", f"=== 5. kernel_details.csv Analysis (rows={len(rows)}) ==="]
    if not rows:
        return out

    cols = list(rows[0].keys())
    out.append("  columns: " + ", ".join(cols))
    col_start = _pick_col(cols, ("Start Time(us)", "Start Time"))
    col_dur = _pick_col(cols, ("Duration(us)", "Duration"))
    col_name = _pick_col(cols, ("Name", "Kernel Name")) or cols[0]
    col_type = _pick_col(cols, ("Type", "Op Type")) or col_name
    col_task = _pick_col(cols, ("Task Type", "Accelerator Core"))
    col_in_sh = _pick_col(cols, ("Input Shapes",))
    col_out_sh = _pick_col(cols, ("Output Shapes",))
    col_in_dt = _pick_col(cols, ("Input Data Types",))

    if col_start:
        rows.sort(key=lambda r: _to_float(r.get(col_start)))
    t0_us = _to_float(rows[0].get(col_start)) if col_start else 0.0
    t_end_us = (
        max(_to_float(r.get(col_start)) + _to_float(r.get(col_dur)) for r in rows)
        if col_start and col_dur
        else 0.0
    )
    span_ms = (t_end_us - t0_us) / 1000.0
    total_us = sum(_to_float(r.get(col_dur)) for r in rows) if col_dur else 0.0
    out.append(
        f"  total kernel sum: {total_us/1000:.2f} ms | wall span: {span_ms:.2f} ms"
        + (f" | busy ratio: {100.0*(total_us/1000)/span_ms:.1f}%" if span_ms > 0 else "")
    )

    by_task = defaultdict(lambda: [0, 0.0])
    by_type = defaultdict(lambda: [0, 0.0])
    ai_cpu = defaultdict(lambda: [0, 0.0, ""])
    engram_kw = (
        "bitwisexor", "floormod", "mod", "leftshift", "gather", "index",
        "rsqrt", "sqrt", "sigmoid", "maskedfill", "copysign", "engram",
        "allreduce", "allgather", "reducescatter", "searchsorted", "repeatinterleave",
    )
    engram_agg = defaultdict(lambda: [0, 0.0, ""])

    for r in rows:
        d = _to_float(r.get(col_dur)) if col_dur else 0.0
        tk = (r.get(col_task) or "?") if col_task else "?"
        tp = r.get(col_type) or r.get(col_name) or "?"
        nm = r.get(col_name) or "?"
        sh = _short_shape(r.get(col_in_sh) if col_in_sh else "", 72)
        by_task[tk][0] += 1
        by_task[tk][1] += d
        by_type[(tk, tp)][0] += 1
        by_type[(tk, tp)][1] += d
        if "cpu" in tk.lower():
            e = ai_cpu[(tp, sh)]
            e[0] += 1
            e[1] += d
            e[2] = nm[:50]
        low = (tp + " " + nm).lower()
        if any(k in low for k in engram_kw):
            e = engram_agg[(tk, tp, sh)]
            e[0] += 1
            e[1] += d
            e[2] = nm[:50]

    out.append("\n  -- 5.1 Breakdown by Task Type --")
    for tk, (cnt, dur) in sorted(by_task.items(), key=lambda x: -x[1][1]):
        pct = 100.0 * dur / total_us if total_us else 0.0
        out.append(f"    {tk:18s}: count={cnt:6d}, sum={dur/1000:8.2f} ms ({pct:5.2f}%)")

    out.append("\n  -- 5.2 Top 45 (TaskType, OpType) by Duration --")
    for (tk, tp), (cnt, dur) in sorted(by_type.items(), key=lambda x: -x[1][1])[:45]:
        pct = 100.0 * dur / total_us if total_us else 0.0
        out.append(
            f"    [{tk:14s}] {tp:42s}: count={cnt:5d}, sum={dur/1000:8.2f} ms "
            f"({pct:5.2f}%), avg={dur/cnt:8.1f} us"
        )

    out.append("\n  -- 5.3 All AI_CPU Kernels (Top 30 by Duration) --")
    if not ai_cpu:
        out.append("    (none)")
    else:
        for (tp, sh), (cnt, dur, nm) in sorted(ai_cpu.items(), key=lambda x: -x[1][1])[:30]:
            out.append(
                f"    {tp:34s} x{cnt:<4d} sum={dur/1000:7.2f}ms avg={dur/cnt:8.1f}us | shape={sh}"
            )

    out.append("\n  -- 5.4 Engram-Candidate Kernels (Top 55 by Duration) --")
    for (tk, tp, sh), (cnt, dur, nm) in sorted(engram_agg.items(), key=lambda x: -x[1][1])[:55]:
        out.append(
            f"    [{tk:14s}] {tp:30s} x{cnt:<4d} sum={dur/1000:7.2f}ms "
            f"avg={dur/cnt:7.1f}us | shape={sh}"
        )

    # 5.5 Sequential Timeline Windows around Engram fingerprints
    out.append("\n  -- 5.5 Sequential Timeline Windows (Engram Fingerprints) --")

    def dump_window(title: str, center_idx: int, before: int, after: int) -> None:
        lo = max(0, center_idx - before)
        hi = min(len(rows), center_idx + after + 1)
        win_dur = sum(_to_float(rows[j].get(col_dur)) for j in range(lo, hi)) if col_dur else 0.0
        out.append(f"\n  [{title}] rows #{lo}..#{hi-1} (center=#{center_idx}, sum_dur={win_dur/1000:.3f} ms)")
        for j in range(lo, hi):
            marker = ">>" if j == center_idx else "  "
            out.append(
                marker
                + _format_kernel_row(
                    j, rows[j], t0_us, col_start, col_dur, col_task, col_type,
                    col_name, col_in_sh, col_out_sh, col_in_dt,
                )[2:]
            )

    # (a) EngramHasher fingerprint: BitwiseXor
    xor_indices = [
        i for i, r in enumerate(rows)
        if "bitwisexor" in ((r.get(col_type) or "") + (r.get(col_name) or "")).lower()
    ]
    out.append(f"  Found BitwiseXor occurrences: {len(xor_indices)} (first 10 indices: {xor_indices[:10]})")
    picked_xor: List[int] = []
    for idx in xor_indices:
        if not picked_xor or idx - picked_xor[-1] > 40:
            picked_xor.append(idx)
        if len(picked_xor) >= max_windows:
            break
    for k, idx in enumerate(picked_xor, 1):
        dump_window(f"EngramHasher Window #{k} (BitwiseXor)", idx, before=8, after=32)

    # (b) EngramGate fingerprint: Sigmoid preceded within 12 ops by Sqrt (unique to signed_root -> sigmoid)
    gate_indices: List[int] = []
    for i, r in enumerate(rows):
        low = ((r.get(col_type) or "") + " " + (r.get(col_name) or "")).lower()
        if "sigmoid" in low and "silu" not in low:
            # Look back up to 12 kernels for sqrt (not rsqrt only)
            prev_ops = [
                ((rows[j].get(col_type) or "") + " " + (rows[j].get(col_name) or "")).lower()
                for j in range(max(0, i - 12), i)
            ]
            if any(("sqrt" in op and "rsqrt" not in op) for op in prev_ops):
                if not gate_indices or i - gate_indices[-1] > 50:
                    gate_indices.append(i)
    out.append(
        f"\n  Found EngramGate (Sqrt->Sigmoid) occurrences: {len(gate_indices)} "
        f"(first 10 indices: {gate_indices[:10]})"
    )
    for k, idx in enumerate(gate_indices[:max_windows], 1):
        # Show wide lookback (-38..+8) to capture _owned_rows -> AllGather/AllReduce -> wkv -> engram_gate!
        dump_window(f"Engram Layer Window #{k} (Embed->Comm->wkv->Gate)", idx, before=38, after=8)

    # (c) Optional custom regex anchor
    if anchor_regex:
        pat = re.compile(anchor_regex, re.IGNORECASE)
        hits: List[int] = []
        for i, r in enumerate(rows):
            blob = f"{r.get(col_type, '')} {r.get(col_name, '')} {r.get(col_in_sh, '')}"
            if pat.search(blob):
                if not hits or i - hits[-1] > 40:
                    hits.append(i)
        out.append(f"\n  Found custom anchor /{anchor_regex}/ occurrences: {len(hits)}")
        for k, idx in enumerate(hits[:max_windows], 1):
            dump_window(f"Custom Anchor #{k}", idx, before=15, after=25)

    return out


def _extract_trace_python_engram(out_dir: str) -> List[str]:
    """Lightweight scan of trace_view.json for explicit 'engram' markers (if recorded)."""
    p = os.path.join(out_dir, "trace_view.json")
    if not os.path.isfile(p):
        return []
    size_mb = os.path.getsize(p) / (1024 * 1024)
    out = ["", f"=== 6. trace_view.json Engram Markers (file={size_mb:.1f} MB) ==="]
    # Avoid loading gigantic JSON if > 250 MB; stream regex line/chunk scan instead.
    if size_mb > 250:
        out.append("  [skip] trace_view.json > 250 MB; relying on kernel_details.csv above.")
        return out
    try:
        raw = json.load(open(p))
        events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    except Exception as e:
        out.append(f"  [error] failed to parse trace_view.json: {e}")
        return out

    hits = defaultdict(lambda: [0, 0.0])
    for ev in events:
        if not isinstance(ev, dict):
            continue
        name = str(ev.get("name", ""))
        cat = str(ev.get("cat", ""))
        if "engram" in name.lower() or "engram" in cat.lower():
            dur = _to_float(ev.get("dur"))
            hits[(cat, name[:80])][0] += 1
            hits[(cat, name[:80])][1] += dur
    if not hits:
        out.append("  (no explicit 'engram' event names found in trace_view.json)")
    else:
        for (cat, name), (cnt, dur) in sorted(hits.items(), key=lambda x: -x[1][1])[:40]:
            out.append(f"  [{cat:16s}] {name:65s} x{cnt:<4d} sum={dur/1000:8.3f}ms")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract compact Ascend profiler summary (<500 KB).")
    ap.add_argument("--prof-dir", required=True, help="Path to *_ascend_pt or ASCEND_PROFILER_OUTPUT")
    ap.add_argument(
        "--model-config",
        default="/home/weights/DeepSeek-V4.1-Flash-1017-w4a8/config.json",
        help="Path to model config.json",
    )
    ap.add_argument("--out", required=True, help="Output summary text file path")
    ap.add_argument("--anchor-regex", default=None, help="Optional extra kernel regex to dump windows")
    ap.add_argument("--max-windows", type=int, default=2, help="Max timeline windows per fingerprint")
    ap.add_argument("--max-kb", type=int, default=280, help="Hard output size cap in KB (must be <500)")
    args = ap.parse_args()

    root_dir, out_dir = _resolve_output_dir(args.prof_dir)
    lines: List[str] = []
    lines.extend(_extract_model_config(args.model_config))
    lines.extend(_extract_dir_meta(root_dir, out_dir))
    lines.extend(_extract_comm_json(out_dir))
    lines.extend(_extract_op_statistic(out_dir))
    lines.extend(_extract_kernel_details(out_dir, args.anchor_regex, args.max_windows))
    lines.extend(_extract_trace_python_engram(out_dir))

    text = "\n".join(lines) + "\n"
    raw_bytes = text.encode("utf-8")
    cap_bytes = args.max_kb * 1024
    if len(raw_bytes) > cap_bytes:
        truncated = raw_bytes[: cap_bytes - 200].decode("utf-8", errors="ignore")
        text = truncated + f"\n\n[TRUNCATED at {args.max_kb} KB limit; original={len(raw_bytes)/1024:.1f} KB]\n"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Wrote {args.out} ({len(text.encode('utf-8'))/1024:.1f} KB, cap={args.max_kb} KB)")


if __name__ == "__main__":
    main()
