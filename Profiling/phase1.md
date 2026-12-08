# Phase 1 Video Pipeline Performance Analysis: CPU vs GPU Preprocessing

**Date:** 2026-11-24 (original); re-run 2026-12-07 on the 4K corpus
**Scope:** Single-stream video inference with software H.264 decode and software
`mpeg4` encode. This version replaces the retired 720x1280 `test1.mp4` results
with the new 3-scene x 4-resolution corpus.

## **1. Test Setup**

| Item | Configuration |
|---|---|
| CPU | Intel Core i7-12700H, 10 cores / 20 threads |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| Platform | WSL2, Ubuntu, CUDA 13.5, TensorRT 11.4 |
| Video decode | FFmpeg `libavcodec`, software H.264 |
| Video encode | OpenCV `VideoWriter`, software `mpeg4` |
| Model | `models/best.engine` (YOLO, 4 classes) |
| CPU preprocess | `preprocess_bgr8_to_nchw_f32_letterbox`, `--preprocess cpu` |
| GPU preprocess | `launchFusedPreprocess`, `--preprocess gpu` |
| Input | `dataset/video/uniform/test1_{720p,1080p,1440p,4k}.mp4`, 900 frames each |
| Measurement | 10 warmup frames, wall-clock after init, one run per cell |

Commands:

```bash
./build/cuda-trt/road_damage_video --video dataset/video/uniform/test1_4k.mp4 \
  --engine models/best.engine --preprocess cpu --no-write --warmup 10
./build/cuda-trt/road_damage_video --video dataset/video/uniform/test1_4k.mp4 \
  --engine models/best.engine --preprocess gpu --no-write --warmup 10
```

The CPU path builds the 640x640 NCHW tensor on the host and lets `TensorInfer`
upload it; the GPU path writes the tensor directly into the engine input buffer.
`pipeline` excludes video encoding; the encoding pass is reported separately.
Stage timings use the test1 scene; the other two scenes share the same
resolution/frame structure and are covered by the Phase 2B parity run.

## **2. No-Encode Pipeline: CPU vs GPU**

CPU preprocessing (hand-written reference):

| Resolution | Decode | Preprocess | Infer | Post | Draw | Pipeline | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 720p | 0.51 ms | 5.09 ms | 4.99 ms | 0.03 ms | 0.45 ms | 11.23 ms | 85.8 |
| 1080p | 0.98 ms | 5.06 ms | 5.22 ms | 0.03 ms | 0.85 ms | 12.27 ms | 79.5 |
| 1440p | 1.71 ms | 5.10 ms | 5.67 ms | 0.03 ms | 1.48 ms | 14.12 ms | 69.8 |
| 4K | 3.79 ms | 5.18 ms | 7.35 ms | 0.03 ms | 2.27 ms | 19.59 ms | 50.0 |

GPU preprocessing (fused K1, H2D included in the preprocess stage):

| Resolution | Decode | H2D + preprocess | Infer | Post | Draw | Pipeline | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 720p | 0.51 ms | 0.46 ms | 3.32 ms | 0.04 ms | 0.44 ms | 4.93 ms | 178.9 |
| 1080p | 1.31 ms | 1.00 ms | 3.60 ms | 0.04 ms | 0.93 ms | 7.13 ms | 129.4 |
| 1440p | 1.91 ms | 1.73 ms | 4.17 ms | 0.05 ms | 1.70 ms | 9.99 ms | 92.7 |
| 4K | 4.46 ms | 3.92 ms | 4.83 ms | 0.06 ms | 2.60 ms | 16.74 ms | 56.5 |

## **3. Speedup Summary**

| Resolution | Preprocess stage | Pipeline (no encode) | Total (with soft encode) |
|---|---:|---:|---:|
| 720p | 11.0x | 2.28x | 1.55x |
| 1080p | 5.1x | 1.72x | 1.29x |
| 1440p | 2.95x | 1.41x | 1.19x |
| 4K | 1.32x | 1.17x | 0.94x |

CPU preprocessing is essentially resolution-independent (about 5.1 ms) because
it always produces the same 640x640 tensor; the cost is dominated by the fixed
output size, not the source size. The GPU stage grows from 0.46 ms to 3.92 ms
because it uploads the full source frame. The fused kernel itself is only
50.8 us at 4K, so the GPU stage is transfer-bound.

Consequently the GPU advantage shrinks with resolution: the preprocessing stage
is 11.0x faster at 720p but only 1.3x at 4K (stage including H2D), and the whole
pipeline drops from 2.28x to 1.17x.

## **4. End-to-End With Software Encoding**

| Resolution | CPU total | CPU fps | GPU total | GPU fps |
|---|---:|---:|---:|---:|
| 720p | 18.84 ms | 51.2 | 12.16 ms | 80.6 |
| 1080p | 32.93 ms | 31.5 | 25.54 ms | 40.4 |
| 1440p | 52.01 ms | 20.2 | 43.68 ms | 23.5 |
| 4K | 92.37-92.71 ms | 10.9-11.0 | 98.94-104.72 ms | 9.4-10.4 |

At 4K the synchronous GPU path is no longer faster than the CPU path. This is
reproducible across two runs and is caused by the about 55 ms software encode
between frames: the GPU and PCIe link go idle and lose their boosted state, so
the next H2D (17.3 ms) and TensorRT execution (19-23 ms) are much slower than in
the back-to-back no-encode runs (3.9 ms and 4.8 ms). The async pipeline avoids
this by overlapping encoding with GPU work (Phase 2A/2B).

## **5. Detection Consistency (CPU vs GPU)**

| Resolution | Frames | Detections | Matched | Max score delta | Max box delta | Note |
|---|---:|---:|---:|---:|---:|---|
| 720p | 900 | 134 | 133 | 8.1e-4 | 0.11 px | one near-tie pair |
| 1080p | 900 | 143 | 143 | 2.4e-4 | 0.19 px | |
| 1440p | 900 | 139 | 139 | 4.6e-4 | 0.27 px | |
| 4K | 900 | 153 | 152 | 6.7e-4 | 0.36 px | one near-tie pair |

The unmatched pairs have the same class and nearly identical scores, consistent
with near-tie NMS selection after small CPU/GPU interpolation differences.

## **6. Observations**

- The CPU reference stays at about 5.1 ms/frame across resolutions, while the
  GPU stage scales with the source frame because of H2D.
- The fused kernel is negligible (50.8 us at 4K); the GPU preprocessing stage is
  transfer-bound, not compute-bound.
- At 720p/1080p the GPU path is clearly faster (2.28x/1.72x pipeline). At 4K the
  advantage falls to 1.17x, and with software encoding the synchronous GPU path
  is slightly slower than the CPU path because of GPU/PCIe idle between frames.
- Async encoding overlap (Phase 2A) is the mechanism that removes that idle; it
  restores the GPU advantage at 4K.

## **7. Caveats**

- Measurements are from WSL2, a single stream, software decode/encode, and one
  run per cell. Normal run-to-run variance is roughly 5-10%; 4K encoded runs
  varied by about 6% between two runs.
- The 720p/1080p/1440p inputs are Lanczos downscales of the same 4K source.
  They are valid for performance scaling, not for claims about native sensor
  output at those resolutions.
- The CPU path uploads a fixed 4.9 MB NCHW tensor; the GPU path uploads the full
  source frame. This is the main reason the GPU advantage narrows at 4K.
- The OpenCV `mpeg4` software encoder is a baseline, not a production encoder.
