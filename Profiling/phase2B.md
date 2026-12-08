# Phase 2B: 4K Corpus, Resolution Scaling and Sync/Async Parity

**Date:** 2026-12-07

## Plan

- 使用 RT-DETR 再走一次测试（optional）
- 测试高分辨率视频性能（Nsight Systems、GPU Profiling、异步执行验证）
- 迁移部署至 NVIDIA Orin NX

| 测试分辨率 | Sync | Async 2-slots | Async 4-slots |
|:---:|:---|:---|:---|
| 720p | 已测试 | 已测试 | 已测试 |
| 1080p | 已测试 | 已测试 | 已测试 |
| 1440p | 已测试 | 已测试 | 已测试 |
| 4K | 已测试 | 已测试 | 已测试 |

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
4-slot parity was spot-checked on `test1_720p` (134 detections) and `test1_4k`
(153 detections): both PASS with zero unmatched detections.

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

Representative stage timings for test1 (median). The async pipeline measures
one worker stage that bundles H2D + preprocess + TensorRT; postprocess and draw
are measured separately since the Phase 2B instrumentation update.

Sync stages:

| Pipeline | Decode | H2D + preprocess | Infer | Postprocess | Draw | Total |
|---|---:|---:|---:|---:|---:|---:|
| Sync 720p | 0.51 ms | 0.46 ms | 3.32 ms | 0.04 ms | 0.44 ms | 4.93 ms |
| Sync 1080p | 1.31 ms | 1.00 ms | 3.60 ms | 0.04 ms | 0.93 ms | 7.13 ms |
| Sync 1440p | 1.91 ms | 1.73 ms | 4.17 ms | 0.05 ms | 1.70 ms | 9.99 ms |
| Sync 4K | 4.46 ms | 3.92 ms | 4.83 ms | 0.06 ms | 2.60 ms | 16.74 ms |

Stage medians are independent distributions, so they do not sum exactly to the
total median; the total also includes the gaps between timing points and the
loop/statistics overhead (about 0.2-0.9 ms per frame, larger at 4K).

Async stages (2 slots, `--no-write`):

| Pipeline | Decode | H2D + pre + infer | Postprocess | Draw | E2E p50 | Wall ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Async 720p | 0.92 ms | 3.65 ms | 0.03 ms | 0.07 ms | 7.78 ms | 4.55 ms |
| Async 1080p | 2.28 ms | 4.58 ms | 0.03 ms | 0.08 ms | 10.02 ms | 5.59 ms |
| Async 1440p | 4.25 ms | 5.42 ms | 0.04 ms | 0.09 ms | 11.62 ms | 6.55 ms |
| Async 4K | 9.82 ms | 7.98 ms | 0.06 ms | 0.13 ms | 18.52 ms | 10.91 ms |

Async draw is much cheaper than sync draw (0.13 ms vs 2.60 ms at 4K) because the
worker draws directly on the pinned BGR frame, while the sync path first copies
the 4K frame into an OpenCV canvas. Postprocess and draw together are under
0.2 ms at 4K, so the async worker is dominated by H2D + preprocess + infer.

## **4.1 Async 4 Slots (First Pass)**

The same corpus was also run with `--slots 4`. The 4-slot configuration adds
queue depth and latency, but in this decode-bound (no-encode) setup it does not
show a consistent throughput gain.

| Source | Res | 2-slot p50 | 2-slot fps | 4-slot p50 | 4-slot fps | FPS change |
|---|---|---:|---:|---:|---:|---:|
| test1 | 720p | 7.91 | 225.8 | 14.45 | 235.1 | +4% |
| test1 | 1080p | 9.41 | 184.5 | 17.11 | 197.4 | +7% |
| test1 | 1440p | 12.58 | 141.0 | 22.18 | 158.7 | +13% |
| test1 | 4K | 18.66 | 93.8 | 20.06 | 86.2 | -8% |
| test2 | 720p | 7.85 | 228.8 | 15.27 | 234.8 | +3% |
| test2 | 1080p | 10.33 | 173.0 | 17.37 | 186.3 | +8% |
| test2 | 1440p | 12.69 | 139.3 | 24.45 | 141.9 | +2% |
| test2 | 4K | 19.26 | 87.3 | 23.02 | 75.4 | -14% |
| test3 | 720p | 7.92 | 223.7 | 19.28 | 179.3 | -20% |
| test3 | 1080p | 10.66 | 171.1 | 19.27 | 180.1 | +5% |
| test3 | 1440p | 12.97 | 140.3 | 28.71 | 121.5 | -13% |
| test3 | 4K | 18.54 | 91.2 | 21.24 | 78.3 | -14% |

The negative cells were re-run. Repeated 4K/720p values show the spread:

| Cell | Runs (fps) | Median |
|---|---|---:|
| test1 4K, 2 slots | 93.8 / 91.7 / 92.0 | 92.0 |
| test1 4K, 4 slots | 86.2 / 96.2 / 97.7 | 96.2 |
| test2 4K, 4 slots | 75.4 / 84.3 / 102.5 | 84.3 |
| test3 4K, 4 slots | 78.3 / 94.8 / 96.3 | 94.8 |
| test3 720p, 4 slots | 179.3 / 211.7 / 233.7 | 211.7 |

Run-to-run spread reaches about 35% in the repeated cells (test2 4K, 4 slots:
75.4-102.5 fps), so the single-run negative cells are not evidence of a 4-slot
regression. The stable conclusions are: 4 slots roughly double p50 latency, and
they give no consistent throughput gain because the pipeline is decode-bound.
Two slots remain the default; 3-4 slots only for offline runs, and only after
the decode path improves.

## **4.2 Nsight Systems: 4K Async Timeline**

Captured `test1_4k.mp4`, 600 frames, 2 slots, `--no-write`:

```bash
nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none \
  --force-overwrite=true -o Nsight/phase2b_4k_async_2slots \
  ./build/cuda-trt/road_damage_async \
    --video dataset/video/uniform/test1_4k.mp4 --engine models/best.engine \
    --slots 2 --max-frames 600 --no-write --warmup 10
```

| Metric | Value |
|---|---|
| GPU kernels | 153,604 instances (about 256 per frame), 1.20 s total |
| GPU kernel busy | about 2.0 ms/frame; 13.4% of the captured span |
| Preprocess kernel | 600 instances, 30.5 ms total, 50.8 us/frame (2.5% of kernel time) |
| H2D | 602 copies, 1.92 s total, 3.19 ms/frame |
| D2H | 601 copies, 19.7 ms total, 32.7 us/frame |
| Stream synchronize | 606 calls, 248 ms |
| CPU waits | `pthread_cond_wait` 79.3%, `poll` 12.7% |

Interpretation:

- **The 4K async pipeline is decode-bound, not GPU-bound.** The decoder needs
  9.82 ms/frame while the GPU kernels only need about 2.0 ms/frame, so the GPU
  is idle most of the time. Optimizing TensorRT or the preprocess kernel will
  not raise 4K throughput until the decode path improves. Once decode drops to
  the sync cost (about 4.5 ms), the worker (about 8.2 ms) becomes the next
  limit, so H2D and launch overhead would then matter.
- **H2D is the second-largest stage.** A 4K frame is 12.4 MB and takes
  3.19 ms (about 3.9 GB/s). It is enqueued on the same stream as TensorRT, so it
  serializes with inference. A double-buffered input would hide it, but decode
  still dominates.
- **Decode cost is mostly the pinned copy.** The async decode thread measures
  9.82 ms versus 4.46 ms for the sync decode; the difference is the CPU copy
  from the FFmpeg frame into the pinned `FrameSlot`.
- **Postprocess and draw are not the issue.** In async they cost 0.06 ms and
  0.13 ms at 4K. The 2.60 ms sync draw is mostly the full-frame copy into the
  OpenCV canvas, which the async path avoids by drawing in place.
- **Overlap is working.** Serial decode + worker would be about 18.0 ms/frame
  (`9.82 + 8.17`), roughly 56 fps; the measured pipeline runs at about
  10.9 ms/frame (about 92 fps), so the two threads overlap and save about
  7.1 ms/frame.
- **CPU launch overhead is visible.** About 256 kernel launches per frame;
  `cudaStreamSynchronize` alone accounts for 248 ms over 606 calls. CUDA Graphs
  would trim launch overhead, but decode is the current limit.
- **Queue backpressure dominates CPU time**, consistent with the decoder being
  the slowest stage.

Note: Nsight instrumentation slows the run, so the captured wall time is not
comparable to the unprofiled fps; the per-frame GPU/H2D/CPU figures are.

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
Four slots raise p50 to 14-29 ms without a consistent throughput gain, so use
2 slots for latency and 3-4 slots only for offline runs after the decode path
improves.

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

- One run per cell for sync/2-slot, plus 3 runs for the five re-checked
  4-slot/4K cells. Run-to-run variance is roughly 5-10% at 720p/1080p and up to
  about 35% in the repeated 4K cells, so the tables are a first-pass baseline,
  not final medians.
- `--no-write` excludes software encoding. Phase 2A showed encoding dominates
  the end-to-end cost, so `--out` runs will be substantially slower.
- The lower resolutions are Lanczos downscales of a single 4K master. They are
  valid for controlled performance scaling but are not native 720p/1080p sensor
  output, so they must not be used to claim detection accuracy at those
  resolutions.
- Scenes are night/dusk and not a labelled accuracy set; detection counts are
  not quality metrics.
- Four slots were measured once per cell, with targeted repeats only for the
  outlier cells; a full 3-run sweep is still pending.

## **7. Next Steps**

1. Repeat every cell 3 times and report median/p95 with variance; the observed
   4K spread (up to about 35%) makes this the top priority.
2. Add encode-on measurements for the same corpus.
3. Profile 4K with Nsight Systems (done: section 4.2); next, try removing the
   pinned copy / NVDEC and re-run the same capture to quantify the gain.
4. Re-run the corpus with the RT-DETR engine once its C++ path is connected.
5. Port a reduced matrix (720p/1080p, 2 slots, 10 min) to Orin NX.
