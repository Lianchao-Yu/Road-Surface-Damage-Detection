#!/usr/bin/env python3
"""Run the reduced Phase 1/2A/2B profiling matrix.

Each cell is run three times. The CSV keeps every run; the summary uses the
median. All performance runs use 300 frames and 10 warmup frames.
"""

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNC = str(ROOT / "build/cuda-trt/road_damage_video")
ASYNC = str(ROOT / "build/cuda-trt/road_damage_async")
VIDEO_DIR = ROOT / "dataset/video/uniform"
OUT_DIR = Path("/tmp/opencode/profiling_bench")

RESOLUTIONS = ["720p", "1080p", "1440p", "4k"]


def parse_sync(text):
    wall = float(re.search(r"wall-clock\s*:\s*([\d.]+)", text).group(1))
    total = re.search(r"total/frame:\s*median=([\d.]+) ms.*?p95=([\d.]+)", text)
    pre = re.search(r"(?:CPU preprocess|H2D\+preprocess):\s*median=([\d.]+) ms.*?p95=([\d.]+)", text)
    decode = re.search(r"decode:\s*median=([\d.]+)", text)
    infer = re.search(r"infer:\s*median=([\d.]+)", text)
    encode = re.search(r"encode:\s*median=([\d.]+)", text)
    return {
        "fps": wall,
        "p50_ms": float(total.group(1)),
        "p95_ms": float(total.group(2)),
        "preprocess_ms": float(pre.group(1)) if pre else 0.0,
        "decode_ms": float(decode.group(1)) if decode else 0.0,
        "infer_ms": float(infer.group(1)) if infer else 0.0,
        "encode_ms": float(encode.group(1)) if encode else 0.0,
    }


def parse_async(text):
    wall = float(re.search(r"wall-clock\s*:\s*([\d.]+)", text).group(1))
    pipe = re.search(r"pipeline\s*:\s*p50=([\d.]+) ms, p95=([\d.]+)", text)
    stages = re.search(
        r"stages\s*:\s*decode p50=([\d.]+) ms, infer p50=([\d.]+) ms, "
        r"post p50=([\d.]+) ms, draw p50=([\d.]+) ms, encode p50=([\d.]+)",
        text,
    )
    return {
        "fps": wall,
        "p50_ms": float(pipe.group(1)),
        "p95_ms": float(pipe.group(2)),
        "preprocess_ms": 0.0,
        "decode_ms": float(stages.group(1)) if stages else 0.0,
        "infer_ms": float(stages.group(2)) if stages else 0.0,
        "encode_ms": float(stages.group(5)) if stages else 0.0,
    }


def command(group, resolution):
    video = str(VIDEO_DIR / f"test1_{resolution}.mp4")
    base = ["--video", video, "--engine", "models/best.engine",
            "--max-frames", "300", "--warmup", "10"]
    if group == "phase1_cv":
        return [SYNC, *base, "--preprocess", "cv", "--no-write"], "sync"
    if group == "phase1_gpu":
        return [SYNC, *base, "--preprocess", "gpu", "--no-write"], "sync"
    if group == "phase2a_sync_enc":
        out = str(OUT_DIR / f"sync_{resolution}.mp4")
        return [SYNC, *base, "--preprocess", "gpu", "--out", out], "sync"
    if group == "phase2a_async2_enc":
        out = str(OUT_DIR / f"async_{resolution}.mp4")
        return [ASYNC, *base, "--slots", "2", "--out", out], "async"
    if group == "phase2b_async2_noenc":
        return [ASYNC, *base, "--slots", "2", "--no-write"], "async"
    raise ValueError(group)


GROUPS = [
    "phase1_cv",
    "phase1_gpu",
    "phase2a_sync_enc",
    "phase2a_async2_enc",
    "phase2b_async2_noenc",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default=str(ROOT / "Profiling/measurements.csv"))
    args = parser.parse_args()

    for binary in (SYNC, ASYNC):
        if not os.path.exists(binary):
            sys.exit(f"missing binary: {binary}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for group in GROUPS:
        for resolution in RESOLUTIONS:
            for run in range(1, args.runs + 1):
                cmd, kind = command(group, resolution)
                print(f"{group:24s} {resolution:6s} run {run}/{args.runs}", flush=True)
                result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                if result.returncode != 0:
                    sys.exit(f"failed: {' '.join(cmd)}\n{result.stderr}")
                parsed = parse_sync(result.stdout) if kind == "sync" else parse_async(result.stdout)
                rows.append({
                    "group": group,
                    "resolution": resolution,
                    "run": run,
                    "fps": parsed["fps"],
                    "p50_ms": parsed["p50_ms"],
                    "p95_ms": parsed["p95_ms"],
                    "preprocess_ms": parsed["preprocess_ms"],
                    "decode_ms": parsed["decode_ms"],
                    "infer_ms": parsed["infer_ms"],
                    "encode_ms": parsed["encode_ms"],
                })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {out}")
    print("\nMedian summary:")
    print(f"{'group':24s} {'res':6s} {'fps':>8s} {'p50':>8s} {'p95':>8s} {'pre':>8s} {'inf':>8s} {'enc':>8s}")
    for group in GROUPS:
        for resolution in RESOLUTIONS:
            cells = [r for r in rows if r["group"] == group and r["resolution"] == resolution]
            med = lambda key: statistics.median(float(r[key]) for r in cells)
            print(f"{group:24s} {resolution:6s} {med('fps'):8.1f} {med('p50_ms'):8.2f} "
                  f"{med('p95_ms'):8.2f} {med('preprocess_ms'):8.2f} "
                  f"{med('infer_ms'):8.2f} {med('encode_ms'):8.2f}")


if __name__ == "__main__":
    main()
