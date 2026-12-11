# Phase 1: CPU vs GPU Preprocessing (OpenCV Baseline)

**Date:** 2026-12-10

**Scope:** Single-stream video inference, software H.264 decode, no encoding.
The CPU baseline is OpenCV `cv::resize` on 8-bit BGR (u8), not the hand-written
reference.

## Test Setup

| Item | Configuration |
|---|---|
| CPU / GPU | i7-12700H / RTX 4060 Laptop, 8 GB |
| Platform | WSL2, CUDA 13.5, TensorRT 11.4 |
| Model | `models/best.engine` (YOLO, 4 classes) |
| CPU baseline | `--preprocess cv` (OpenCV u8) |
| GPU baseline | `--preprocess gpu` (fused kernel, H2D included) |
| Input | `dataset/video/uniform/test1_{720p,1080p,1440p,4k}.mp4` |
| Measurement | 300 frames, 10 warmup, 3 runs, median wall-clock |
| Encode | disabled (`--no-write`) |

## Results

| Resolution | OpenCV u8 | GPU | Speedup | OpenCV preprocess | GPU H2D+pre | OpenCV p50 | GPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 720p | 122.7 fps | 140.5 fps | 1.15x | 0.98 ms | 0.45 ms | 7.01 ms | 6.00 ms |
| 1080p | 99.2 fps | 109.7 fps | 1.11x | 1.21 ms | 0.93 ms | 8.61 ms | 7.92 ms |
| 1440p | 81.7 fps | 84.0 fps | 1.03x | 1.33 ms | 1.67 ms | 10.92 ms | 10.50 ms |
| 4K | 52.5 fps | 53.7 fps | 1.02x | 1.87 ms | 4.04 ms | 17.03 ms | 17.08 ms |

## Conclusions

- OpenCV u8 is a much stronger CPU baseline than the old hand-written path.
  GPU preprocessing is only 1.02x-1.15x faster end to end.
- At 720p/1080p the GPU stage is faster (0.45 vs 0.98 ms, 0.93 vs 1.21 ms).
- At 4K the GPU H2D (4.04 ms) costs more than OpenCV preprocessing (1.87 ms),
  and total latency is effectively tied.
- The GPU path still has lower `infer` time because it avoids uploading the
  4.9 MB NCHW tensor, but at 4K that saving is offset by source-frame upload.
- Optimize the 4K upload path before expecting GPU preprocessing to win at 4K.

## Notes

- OpenCV u8 uses fixed-point interpolation, so its detections can differ
  slightly from the FP32 reference; this table is a performance baseline.
- 300-frame runs include startup variance; the full raw data is in
  `Profiling/measurements.csv`.
- The lower resolutions are downscales of the 4K source, not native sensor data.
