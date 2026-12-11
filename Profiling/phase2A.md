# Phase 2A: Async Overlap With Software Encoding

**Date:** 2026-12-10

**Scope:** Sync vs async three-stage pipeline with software `mpeg4` encoding.
The GPU worker bundles H2D, preprocessing, TensorRT and postprocess; the encoder
runs on its own thread.

## Test Setup

| Item | Configuration |
|---|---|
| CPU / GPU | i7-12700H / RTX 4060 Laptop, 8 GB |
| Platform | WSL2, CUDA 13.5, TensorRT 11.4 |
| Model | `models/best.engine` (YOLO, 4 classes) |
| Decode / encode | FFmpeg software H.264 / OpenCV software mpeg4 |
| Async | `road_damage_async`, 2 slots |
| Input | `dataset/video/uniform/test1_{720p,1080p,1440p,4k}.mp4` |
| Measurement | 300 frames, 10 warmup, 3 runs, median wall-clock |

## Results

| Resolution | Sync | Async 2 slots | Speedup | Sync p50 / p95 | Async p50 / p95 |
|---|---:|---:|---:|---:|---:|
| 720p | 64.3 fps | 97.9 fps | 1.52x | 14.31 / 18.77 ms | 18.95 / 23.53 ms |
| 1080p | 35.7 fps | 50.9 fps | 1.43x | 27.05 / 31.70 ms | 36.46 / 43.90 ms |
| 1440p | 20.9 fps | 28.9 fps | 1.38x | 46.88 / 58.99 ms | 65.33 / 76.09 ms |
| 4K | 9.1 fps | 12.8 fps | 1.41x | 114.26 / 125.92 ms | 151.06 / 169.41 ms |

## Conclusions

- Async overlap gives 1.38x-1.52x throughput, but latency rises because queueing
  adds one or more frames.
- Software encoding is the dominant cost at 4K. Sync encode is 69.3 ms/frame;
  async encode is about 74 ms/frame, and 4K throughput is about 13 fps. More GPU
  optimization cannot fix this.
- 2 slots are the default. Extra slots raise latency without a consistent
  throughput gain when one encoder is the limit.
- At 720p/1080p the encoder and GPU worker are closer in cost, so overlap pays
  off most.

## Notes

- 300-frame runs; full raw data in `Profiling/measurements.csv`.
- Async p50 includes queue wait and is not comparable to sync p50; compare
  throughput.
- OpenCV `mpeg4` is a baseline encoder, not a production encoder.
