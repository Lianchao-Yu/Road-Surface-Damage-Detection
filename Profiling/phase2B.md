# Phase 2B: 4K Corpus, Resolution Scaling and Sync/Async Parity

**Date:** 2026-12-07

## Plan

- 使用 RT-DETR 再走一次测试（optional）
- 测试高分辨率视频性能（Nsight Systems、GPU Profiling、异步执行验证）
- 迁移部署至 NVIDIA Orin NX

| 测试分辨率 | Sync | Async 2-slots | Async 4-slots |
|:---:|:---|:---|:---|
| 720p | 已测试 | 已测试 | 待测 |
| 1080p | 已测试 | 已测试 | 待测 |
| 1440p | 已测试 | 已测试 | 待测 |
| 4K | 已测试 | 已测试 | 待测 |

**Scope:** New 12-video corpus (3 scenes x 4 resolutions), per-frame sync/async
parity, and resolution scaling of the two video pipelines. Decode is software
H.264. Performance runs use `--no-write`, so the numbers cover decode + GPU
pipeline only and exclude software encoding.

## **1. Test Setup**

| Item | Configuration |
|---|---|
| CPU | Intel Core i7-12700H, 10 cores / 20 threads |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| Platform | WSL2, Ubuntu, CUDA 13.5, TensorRT 11.4 |
| Build | `build/cuda-trt`, working tree on top of `7be1bee` |
| Model | `models/best.engine` (YOLO, 4 classes) |
| Preprocess | `launchFusedPreprocess`, letterbox 640x640 |
| Thresholds | conf 0.25, IoU 0.45 |
| Measurement | 900 frames per run, 10 warmup frames, wall-clock after init |
| Runs | One run per cell (first pass, not repeated yet) |

Commands:

```bash
# Correctness: sync vs async per video (also registered as CTest SyncAsyncParity)
VIDEO=dataset/video/uniform/test1_720p.mp4 \
  ./scripts/verify_sync_async_parity.sh \
    build/cuda-trt/road_damage_video \
    build/cuda-trt/road_damage_async \
    build/cuda-trt/tools/compare_detections

# Throughput / latency
./build/cuda-trt/road_damage_video --video "$V" --engine models/best.engine \
  --no-write --warmup 10
./build/cuda-trt/road_damage_async --video "$V" --engine models/best.engine \
  --slots 2 --no-write --warmup 10
```

The default video of `verify_sync_async_parity.sh` is now
`dataset/video/uniform/test1_720p.mp4`, so the CTest integration runs in a few
seconds instead of decoding the 4K source.

## **2. Video Corpus**

The three original recordings are 3840x2160 HEVC, 8-bit 4:2:0, BT.709, about
40 Mbps, 32.3-32.9 s, with AAC audio. Each source was trimmed to the first 30 s
and re-encoded to H.264 CRF 18, yuv420p, no audio, CFR 30 fps, exactly 900
frames. Every resolution was scaled directly from the 4K source with Lanczos;
resolutions were not chained.

| Source | Scene | 720p | 1080p | 1440p | 4K |
|---|---|---:|---:|---:|---:|
| test1 | Night sidewalk in front of storefronts; dark and motion-blurred | 29 MB | 70 MB | 122 MB | 251 MB |
| test2 | Alley / driveway between buildings at dusk | 28 MB | 77 MB | 136 MB | 271 MB |
| test3 | Residential road with visible cracks and leaves | 37 MB | 83 MB | 137 MB | 267 MB |

All 12 files: 900 frames, 30.000 s, 30 fps, 1280x720 / 1920x1080 / 2560x1440 /
3840x2160, under `dataset/video/uniform/`.

## **3. Correctness: Sync vs Async Parity**

Every file was processed by both pipelines and compared per frame by class and
IoU. All 12 cells pass with zero unmatched detections and zero score/box delta.

| Source | Resolution | Frames | Detections | Left only | Right only | Max score delta | Max box delta | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| test1 | 720p | 900 | 134 | 0 | 0 | 0 | 0 | PASS |
| test1 | 1080p | 900 | 143 | 0 | 0 | 0 | 0 | PASS |
| test1 | 1440p | 900 | 139 | 0 | 0 | 0 | 0 | PASS |
| test1 | 4K | 900 | 153 | 0 | 0 | 0 | 0 | PASS |
| test2 | 720p | 900 | 238 | 0 | 0 | 0 | 0 | PASS |
| test2 | 1080p | 900 | 260 | 0 | 0 | 0 | 0 | PASS |
| test2 | 1440p | 900 | 262 | 0 | 0 | 0 | 0 | PASS |
| test2 | 4K | 900 | 256 | 0 | 0 | 0 | 0 | PASS |
| test3 | 720p | 900 | 519 | 0 | 0 | 0 | 0 | PASS |
| test3 | 1080p | 900 | 537 | 0 | 0 | 0 | 0 | PASS |
| test3 | 1440p | 900 | 535 | 0 | 0 | 0 | 0 | PASS |
| test3 | 4K | 900 | 533 | 0 | 0 | 0 | 0 | PASS |

Identical inputs and a deterministic engine mean the two pipelines produce
bit-identical detections at every resolution; only scheduling differs.

## **4. Performance: Sync vs Async (2 Slots)**

`p50` for sync is the per-frame total (decode + H2D/preprocess + infer +
postprocess + draw). `p50` for async is end-to-end including queue wait, so it
is not directly comparable to the sync number; throughput (fps) is the fair
comparison.

| Source | Res | Sync p50 | Sync p95 | Sync fps | Async p50 | Async p95 | Async fps | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| test1 | 720p | 4.93 ms | 7.53 ms | 178.9 | 7.91 ms | 11.39 ms | 225.8 | 1.26x |
| test1 | 1080p | 7.13 ms | 10.40 ms | 129.4 | 9.41 ms | 14.23 ms | 184.5 | 1.43x |
| test1 | 1440p | 9.99 ms | 14.72 ms | 92.7 | 12.58 ms | 18.92 ms | 141.0 | 1.52x |
| test1 | 4K | 16.74 ms | 22.40 ms | 56.5 | 18.66 ms | 23.18 ms | 93.8 | 1.66x |
| test2 | 720p | 4.99 ms | 8.23 ms | 178.7 | 7.85 ms | 10.89 ms | 228.8 | 1.28x |
| test2 | 1080p | 6.93 ms | 10.80 ms | 128.6 | 10.33 ms | 14.90 ms | 173.0 | 1.35x |
| test2 | 1440p | 10.27 ms | 14.38 ms | 89.0 | 12.69 ms | 18.17 ms | 139.3 | 1.56x |
| test2 | 4K | 20.01 ms | 25.22 ms | 47.8 | 19.26 ms | 24.75 ms | 87.3 | 1.83x |
| test3 | 720p | 5.32 ms | 8.47 ms | 169.1 | 7.92 ms | 11.59 ms | 223.7 | 1.32x |
| test3 | 1080p | 7.44 ms | 11.10 ms | 121.7 | 10.66 ms | 15.61 ms | 171.1 | 1.41x |
| test3 | 1440p | 11.22 ms | 15.19 ms | 85.2 | 12.97 ms | 17.62 ms | 140.3 | 1.65x |
| test3 | 4K | 18.28 ms | 23.19 ms | 52.4 | 18.54 ms | 23.68 ms | 91.2 | 1.74x |

Representative stage timings for test1 (median):

| Pipeline | Decode | H2D + preprocess | Infer | Draw | Total |
|---|---:|---:|---:|---:|---:|
| Sync 720p | 0.51 ms | 0.46 ms | 3.32 ms | 0.44 ms | 4.93 ms |
| Sync 4K | 4.46 ms | 3.92 ms | 4.83 ms | 2.60 ms | 16.74 ms |
| Async 720p | 0.92 ms | 3.67 ms (incl. H2D + preprocess) | - | - | 7.91 ms e2e |
| Async 4K | 9.82 ms | 8.09 ms (incl. H2D + preprocess) | - | - | 18.66 ms e2e |

## **5. Observations**

### Throughput gain.
Async is faster in every cell, from 1.26x at 720p to 1.83x at 4K, despite this
run having no encoding to overlap. The gain grows with resolution because the
independent decode thread hides more of the decode cost as frames get larger.

### Resolution scaling.
For test1, sync throughput falls 178.9 -> 129.4 -> 92.7 -> 56.5 fps from 720p
to 4K; async falls 225.8 -> 184.5 -> 141.0 -> 93.8 fps. Even at 4K the async
pipeline stays above 30 fps without encoding, which leaves headroom for the
1080p30 real-time target once encoding is added or overlapped.

### Latency tradeoff.
Async p50 is higher at low resolutions (about 7.9 ms vs 4.9-5.3 ms sync)
because it includes queue wait with 2 slots. At 4K the GPU pipeline becomes the
limit and the two latencies converge (18.5-19.3 ms async vs 16.7-20.0 ms sync).
Use 2 slots for latency, more slots only for offline throughput.

### Decode and the pinned copy.
Async decode p50 rises from 0.92 ms at 720p to 9.82 ms at 4K, roughly twice the
sync decode time at 4K (4.46 ms). The difference is mostly the extra CPU copy
from the FFmpeg frame into the pinned `FrameSlot` buffer. At 4K this copy is no
longer negligible: decode (9.82 ms) is now the largest async stage, ahead of
the 8.09 ms H2D + preprocess + infer stage. Decoding directly into the pinned
slot (or NVDEC) is the next decode-side optimization.

### Detections vs resolution.
Within each scene the detection count changes with resolution (test1
134 -> 153, test3 519 -> 533). That is expected: the model sees more detail at
higher resolution. It also confirms that the parity check must be run per file,
not across resolutions.

## **6. Caveats**

- One run per cell on WSL2, where run-to-run variance is roughly 5-10%. The
  numbers are a first-pass baseline, not final medians.
- `--no-write` excludes software encoding. Phase 2A showed encoding dominates
  the end-to-end cost, so `--out` runs will be substantially slower.
- The lower resolutions are Lanczos downscales of a single 4K master. They are
  valid for controlled performance scaling but are not native 720p/1080p sensor
  output, so they must not be used to claim detection accuracy at those
  resolutions.
- Scenes are night/dusk and not a labelled accuracy set; detection counts are
  not quality metrics.
- Only 2 slots were measured. Four slots, repeated runs, and encode-on runs
  remain open.

## **7. Next Steps**

1. Repeat each cell 3 times and report median/p95 with variance.
2. Add async 4 slots and encode-on measurements for the same corpus.
3. Profile 4K with Nsight Systems to quantify decode/GPU overlap and the pinned
   copy.
4. Re-run the corpus with the RT-DETR engine once its C++ path is connected.
5. Port a reduced matrix (720p/1080p, 2 slots, 10 min) to Orin NX.
