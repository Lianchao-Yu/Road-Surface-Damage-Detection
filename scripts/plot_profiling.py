#!/usr/bin/env python3
"""Generate the final Phase 1/2A/2B profiling charts.

Data source:
  Profiling/phase1.md
  Profiling/phase2A.md
  Profiling/phase2B.md
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/picture")
OUT.mkdir(parents=True, exist_ok=True)

RES = ["720p", "1080p", "1440p", "4K"]
X = np.arange(len(RES))
W = 0.36

COLOR_CPU = "#2563eb"
COLOR_GPU = "#16a34a"
COLOR_ASYNC = "#0d9488"
COLOR_SYNC = "#64748b"
COLOR_ACCENT = "#f59e0b"
COLOR_PURPLE = "#7c3aed"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def annotate_bars(ax, bars, fmt="{:.1f}", dy=1.0, fontsize=7):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize, color="#334155")


def phase1():
    cv_fps = [122.7, 99.2, 81.7, 52.5]
    gpu_fps = [140.5, 109.7, 84.0, 53.7]
    cv_pre = [0.98, 1.21, 1.33, 1.87]
    gpu_pre = [0.45, 0.93, 1.67, 4.04]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))
    b1 = ax1.bar(X - W / 2, cv_fps, W, label="OpenCV u8", color=COLOR_CPU)
    b2 = ax1.bar(X + W / 2, gpu_fps, W, label="GPU fused", color=COLOR_GPU)
    annotate_bars(ax1, b1)
    annotate_bars(ax1, b2)
    ax1.set_xticks(X, RES)
    ax1.set_ylabel("wall-clock throughput (fps)")
    ax1.set_title("Phase 1: CPU vs GPU preprocessing (no encode)")
    ax1.legend(frameon=False)
    ax1.set_ylim(0, 165)

    b3 = ax2.bar(X - W / 2, cv_pre, W, label="OpenCV u8", color=COLOR_CPU)
    b4 = ax2.bar(X + W / 2, gpu_pre, W, label="GPU H2D + preprocess", color=COLOR_GPU)
    annotate_bars(ax2, b3, fmt="{:.2f}", dy=0.08)
    annotate_bars(ax2, b4, fmt="{:.2f}", dy=0.08)
    ax2.set_xticks(X, RES)
    ax2.set_ylabel("preprocess stage (ms, lower is better)")
    ax2.set_title("Preprocessing cost: fixed 640x640 output vs source upload")
    ax2.legend(frameon=False)
    ax2.set_ylim(0, 4.8)

    fig.suptitle("Phase 1 — OpenCV u8 baseline", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "phase1_preprocessing.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def phase2a():
    sync = [64.3, 35.7, 20.9, 9.1]
    async_ = [97.9, 50.9, 28.9, 12.8]
    speedup = [1.52, 1.43, 1.38, 1.41]
    sync_p50 = [14.31, 27.05, 46.88, 114.26]
    sync_p95 = [18.77, 31.70, 58.99, 125.92]
    async_p50 = [18.95, 36.46, 65.33, 151.06]
    async_p95 = [23.53, 43.90, 76.09, 169.41]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    b1 = ax1.bar(X - W / 2, sync, W, label="Sync", color=COLOR_SYNC)
    b2 = ax1.bar(X + W / 2, async_, W, label="Async 2 slots", color=COLOR_ASYNC)
    annotate_bars(ax1, b1)
    annotate_bars(ax1, b2)
    for i, s in enumerate(speedup):
        ax1.text(i, max(sync[i], async_[i]) + 8, f"{s:.2f}x",
                 ha="center", fontsize=8, color="#b45309", fontweight="bold")
    ax1.set_xticks(X, RES)
    ax1.set_ylabel("fps with software encoding")
    ax1.set_title("Throughput: encoder overlap")
    ax1.legend(frameon=False)
    ax1.set_ylim(0, 125)

    ax2.bar(X - W / 2, sync_p50, W, label="Sync p50", color=COLOR_SYNC,
            yerr=[np.array(sync_p95) - np.array(sync_p50)], capsize=2)
    ax2.bar(X + W / 2, async_p50, W, label="Async p50", color=COLOR_ASYNC,
            yerr=[np.array(async_p95) - np.array(async_p50)], capsize=2)
    ax2.set_xticks(X, RES)
    ax2.set_ylabel("end-to-end latency (ms, lower is better)")
    ax2.set_title("Latency: p50 with p95 whiskers")
    ax2.legend(frameon=False)

    fig.suptitle("Phase 2A — Sync vs Async with software encoding", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "phase2a_async_encode.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def phase2b():
    sync = [140.5, 109.7, 84.0, 53.7]
    async_ = [164.3, 142.7, 121.7, 78.7]
    speedup = [1.17, 1.30, 1.45, 1.47]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    b1 = ax1.bar(X - W / 2, sync, W, label="Sync", color=COLOR_SYNC)
    b2 = ax1.bar(X + W / 2, async_, W, label="Async 2 slots", color=COLOR_ASYNC)
    annotate_bars(ax1, b1)
    annotate_bars(ax1, b2)
    for i, s in enumerate(speedup):
        ax1.text(i, max(sync[i], async_[i]) + 7, f"{s:.2f}x",
                 ha="center", fontsize=8, color="#b45309", fontweight="bold")
    ax1.set_xticks(X, RES)
    ax1.set_ylabel("fps without encoding")
    ax1.set_title("No-encode throughput")
    ax1.legend(frameon=False)
    ax1.set_ylim(0, 195)

    labels = ["Decode", "Worker\n(H2D+pre+infer+post)", "GPU kernel", "H2D"]
    values = [9.51, 7.92, 2.02, 3.43]
    colors = [COLOR_CPU, COLOR_PURPLE, "#111827", "#38bdf8"]
    bars = ax2.barh(range(len(labels)), values, color=colors, height=0.58)
    for bar, v in zip(bars, values):
        ax2.text(v + 0.15, bar.get_y() + bar.get_height() / 2,
                 f"{v:.2f} ms", va="center", fontsize=8, color="#334155")
    ax2.set_yticks(range(len(labels)), labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("4K per-frame time (ms)")
    ax2.set_title("4K no-encode bottleneck")
    ax2.set_xlim(0, 11.5)

    fig.suptitle("Phase 2B — No-encode scaling and 4K bottleneck", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "phase2b_noencode_scaling.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def summary():
    phase1_speedup = [1.15, 1.11, 1.03, 1.02]
    phase2a_speedup = [1.52, 1.43, 1.38, 1.41]
    phase2b_speedup = [1.17, 1.30, 1.45, 1.47]
    W3 = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    b1 = ax.bar(X - W3, phase1_speedup, W3, label="Phase 1: GPU vs OpenCV u8",
                color=COLOR_GPU)
    b2 = ax.bar(X, phase2a_speedup, W3, label="Phase 2A: Async vs Sync (encode)",
                color=COLOR_ASYNC)
    b3 = ax.bar(X + W3, phase2b_speedup, W3, label="Phase 2B: Async vs Sync (no encode)",
                color=COLOR_ACCENT)
    annotate_bars(ax, b1, fmt="{:.2f}x", dy=0.03, fontsize=7)
    annotate_bars(ax, b2, fmt="{:.2f}x", dy=0.03, fontsize=7)
    annotate_bars(ax, b3, fmt="{:.2f}x", dy=0.03, fontsize=7)
    ax.axhline(1.0, color="#475569", linewidth=0.8, linestyle=":")
    ax.set_xticks(X, RES)
    ax.set_ylabel("speedup over baseline (higher is better)")
    ax.set_title("Profiling summary: speedups across phases")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_ylim(0, 1.85)
    fig.tight_layout()
    fig.savefig(OUT / "summary_speedups.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    phase1()
    phase2a()
    phase2b()
    summary()
    print(f"wrote charts to {OUT}")
