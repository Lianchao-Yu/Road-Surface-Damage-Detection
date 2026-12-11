#!/usr/bin/env python3
"""Render a 5-frame Nsight Systems timeline from an exported SQLite report.

The report must contain NVTX ranges named:
    decode/preprocess/infer/post/draw/encode frame=<id>
and CUDA kernel/memcpy activity.
"""

import argparse
import re
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


STAGE_COLORS = {
    "decode": "#2563eb",
    "preprocess": "#f59e0b",
    "infer": "#7c3aed",
    "post": "#10b981",
    "draw": "#64748b",
    "encode": "#ef4444",
}
FRAME_RE = re.compile(r"^(decode|preprocess|infer|post|draw|encode) frame=(\d+)$")


def load_ranges(db):
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "select start, end, text, globalTid from NVTX_EVENTS "
        "where end is not null and text is not null"
    ).fetchall()
    ranges = []
    for start, end, text, tid in rows:
        match = FRAME_RE.match(text)
        if match:
            ranges.append((start, end, match.group(1), int(match.group(2)), tid))
    return conn, ranges


def load_gpu(conn, start, end):
    kernels = conn.execute(
        "select start, end from CUPTI_ACTIVITY_KIND_KERNEL "
        "where end > ? and start < ? order by start", (start, end)
    ).fetchall()
    copies = conn.execute(
        "select start, end from CUPTI_ACTIVITY_KIND_MEMCPY "
        "where end > ? and start < ? order by start", (start, end)
    ).fetchall()
    return kernels, copies


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(a, b) for a, b in out]


def intersect(a, b):
    result = []
    for s1, e1 in a:
        for s2, e2 in b:
            lo, hi = max(s1, s2), min(e1, e2)
            if hi > lo:
                result.append((lo, hi))
    return merge_intervals(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", required=True)
    parser.add_argument("--mode", choices=["sync", "async"], required=True)
    parser.add_argument("--start-frame", type=int, default=100)
    parser.add_argument("--end-frame", type=int, default=104)
    parser.add_argument("--xlim-max", type=float, required=True,
                        help="shared x-axis maximum in ms")
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    conn, ranges = load_ranges(args.sqlite)
    selected = [r for r in ranges if args.start_frame <= r[3] <= args.end_frame]
    if not selected:
        raise SystemExit("no NVTX ranges found for the requested frames")

    encode_ns = sum(e - s for s, e, stage, _, _ in selected if stage == "encode")
    has_encode = encode_ns > 500_000  # 0.5 ms; hide empty encoder tracks

    window_start = min(r[0] for r in selected)
    window_end = max(r[1] for r in selected)
    kernels, copies = load_gpu(conn, window_start, window_end)
    gpu_intervals = merge_intervals([(s, e) for s, e in kernels + copies])
    decode_intervals = merge_intervals(
        [(s, e) for s, e, stage, _, _ in selected if stage == "decode"]
    )
    overlaps = intersect(decode_intervals, gpu_intervals)

    def ms(t):
        return (t - window_start) / 1e6

    window_ms = ms(window_end)
    if args.xlim_max < window_ms:
        raise SystemExit(f"xlim {args.xlim_max} is shorter than window {window_ms:.2f}")

    # Build CPU rows top to bottom. The overlap row is always the bottom row.
    if args.mode == "sync":
        row_labels = ["Main thread"]
    else:
        row_labels = ["CPU Decode", "GPU Worker"]
        if has_encode:
            row_labels.append("Encoder")
    row_labels.append("Decode ∩ GPU")
    row_y = {label: len(row_labels) - 1 - i for i, label in enumerate(row_labels)}

    tid_labels = {}
    for _, _, stage, _, tid in selected:
        if args.mode == "sync":
            tid_labels[tid] = "Main thread"
        elif stage == "decode":
            tid_labels[tid] = "CPU Decode"
        elif stage == "encode":
            tid_labels[tid] = "Encoder"
        else:
            tid_labels[tid] = "GPU Worker"

    fig, (ax_cpu, ax_gpu) = plt.subplots(
        2, 1, figsize=(15, 5.8), sharex=True,
        gridspec_kw={"height_ratios": [3.6, 1.1]},
    )
    fig.subplots_adjust(left=0.13, right=0.985, top=0.84, bottom=0.25, hspace=0.12)

    for start, end, stage, frame, tid in selected:
        if stage == "encode" and not has_encode:
            continue
        label = tid_labels.get(tid, "CPU")
        y = row_y.get(label, 0)
        ax_cpu.barh(
            y, ms(end) - ms(start), left=ms(start), height=0.55,
            color=STAGE_COLORS[stage], edgecolor="white", linewidth=0.4, alpha=0.95,
        )
        if ms(end) - ms(start) > 0.45:
            ax_cpu.text(
                ms(start) + (ms(end) - ms(start)) / 2, y,
                f"{stage[:4]} {frame}", ha="center", va="center",
                fontsize=7, color="white", clip_on=True,
            )

    # Visible overlap row, plus vertical bands.
    overlap_y = row_y["Decode ∩ GPU"]
    for start, end in overlaps:
        ax_cpu.barh(
            overlap_y, ms(end) - ms(start), left=ms(start), height=0.5,
            color="#16a34a", edgecolor="white", linewidth=0.4, alpha=0.95,
        )
        for ax in (ax_cpu, ax_gpu):
            ax.axvspan(ms(start), ms(end), color="#22c55e", alpha=0.22, linewidth=0)

    ax_cpu.set_yticks([row_y[label] for label in row_labels])
    ax_cpu.set_yticklabels(row_labels)
    ax_cpu.set_ylim(-0.65, len(row_labels) - 0.25)
    ax_cpu.grid(axis="x", color="#cbd5e1", linewidth=0.7, alpha=0.7)
    ax_cpu.set_axisbelow(True)

    # GPU execution row.
    for start, end in copies:
        ax_gpu.barh(0, ms(end) - ms(start), left=ms(start), height=0.55,
                    color="#38bdf8", alpha=0.9)
    for start, end in kernels:
        ax_gpu.barh(0, max(ms(end) - ms(start), 0.002), left=ms(start), height=0.55,
                    color="#111827", alpha=0.95)
    ax_gpu.set_yticks([0])
    ax_gpu.set_yticklabels(["GPU execution"])
    ax_gpu.set_ylim(-0.6, 0.6)
    ax_gpu.grid(axis="x", color="#cbd5e1", linewidth=0.7, alpha=0.7)
    ax_gpu.set_axisbelow(True)
    ax_gpu.set_xlabel("time (ms, relative to first selected frame)")

    # Frame boundaries and IDs.
    for frame in range(args.start_frame, args.end_frame + 1):
        starts = [s for s, _, stage, f, _ in selected if stage == "decode" and f == frame]
        if starts:
            ax_cpu.axvline(ms(min(starts)), color="#94a3b8", linestyle="--", linewidth=0.7)
            ax_cpu.text(ms(min(starts)), len(row_labels) - 0.15, f"F{frame}",
                        fontsize=8, color="#475569", ha="left", va="bottom")

    overlap_ms = sum((e - s) for s, e in overlaps) / 1e6
    label = (f"T_overlap = |D ∩ (K ∪ M)| = {overlap_ms:.2f} ms\n"
             f"D = CPU decode, K = GPU kernels, M = GPU memcpy")
    ax_cpu.text(
        0.01, 0.98, label, transform=ax_cpu.transAxes, va="top", ha="left",
        fontsize=9, color="#166534" if overlap_ms > 0.001 else "#475569",
        fontweight="bold",
        bbox={"facecolor": "#dcfce7" if overlap_ms > 0.001 else "#f1f5f9",
              "edgecolor": "#86efac" if overlap_ms > 0.001 else "#cbd5e1", "pad": 4},
    )

    title = args.title or f"{args.mode.upper()} 720p, F{args.start_frame}-F{args.end_frame}"
    fig.suptitle(f"{title} (Nsight Systems, steady state)", fontsize=12, y=0.96)

    legend = [
        Patch(color=STAGE_COLORS["decode"], label="CPU decode"),
        Patch(color=STAGE_COLORS["preprocess"], label="preprocess"),
        Patch(color=STAGE_COLORS["infer"], label="infer"),
        Patch(color=STAGE_COLORS["post"], label="post"),
        Patch(color=STAGE_COLORS["draw"], label="draw"),
    ]
    if has_encode:
        legend.append(Patch(color=STAGE_COLORS["encode"], label="encode"))
    legend.extend([
        Patch(color="#16a34a", label="decode/GPU overlap"),
        Patch(color="#111827", label="GPU kernel"),
        Patch(color="#38bdf8", label="H2D/D2H"),
    ])
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=5, frameon=False, fontsize=8)

    ax_cpu.set_xlim(0, args.xlim_max)
    ax_gpu.set_xlim(0, args.xlim_max)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.15)
    print(f"wrote {output}")
    print(f"window: {window_ms:.2f} ms, xlim: {args.xlim_max:.2f} ms, "
          f"decode/GPU overlap: {overlap_ms:.2f} ms, kernels: {len(kernels)}, "
          f"memops: {len(copies)}, encode_track: {has_encode}")


if __name__ == "__main__":
    main()
