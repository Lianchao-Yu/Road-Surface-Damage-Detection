# Phase 2A Async Video Pipeline Performance Analysis

**Date:** 2026-11-27 (original); re-run 2026-12-07 on the 4K corpus

**Scope:** Three-stage asynchronous overlap for the single-stream YOLO pipeline:
decode, GPU worker (H2D + preprocess + inference + postprocess + draw), and
encode. Video decode and encode remain software implementations. This version
replaces the retired 720x1280 `test1.mp4` results with the new 3-scene x
4-resolution corpus.

## **1. Test Setup**

| Item | Configuration |
|---|---|
| CPU | Intel Core i7-12700H, 10 cores / 20 threads |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| Platform | WSL2, Ubuntu, CUDA 13.5, TensorRT 11.4 |
| Video decode | FFmpeg `libavcodec`, software H.264 |
| Video encode | OpenCV `VideoWriter`, software `mpeg4` |
| Model | `models/best.engine` (YOLO, 4 classes) |
| Preprocess | `launchFusedPreprocess`, output directly into TensorRT input buffer |
| Async implementation | `rd_pipeline`, `road_damage_async` |
| Sync baseline | `road_damage_video`, GPU preprocessing |
| Input | `dataset/video/uniform/test1_{720p,1080p,1440p,4k}.mp4`, 900 frames each |
| Measurement | 10 warmup frames, wall-clock after init, one run per cell |

```bash
./build/cuda-trt/road_damage_async --video dataset/video/uniform/test1_4k.mp4 \
  --engine models/best.engine --slots 2 --out /tmp/async_4k.mp4 --warmup 10
./build/cuda-trt/road_damage_async --video dataset/video/uniform/test1_4k.mp4 \
  --engine models/best.engine --slots 2 --no-write --warmup 10
```

The async pipeline uses:

```text
Decoder
  -> free_queue -> infer_queue
GPU worker: H2D -> preprocess -> TensorRT -> postprocess -> draw
  -> encode_queue
Encoder
  -> free_queue
```

`FrameSlot` owns the host BGR frame, device staging buffer, metadata and stage
timings. TensorRT input/output buffers remain backend-owned and are reused.
Throughput and stage tables use the test1 scene; per-frame parity covers all
three scenes in section 6.

## **2. Pinned Memory / H2D Path**

| Buffer | Allocation | Current use |
|---|---|---|
| `FrameSlot::h_bgr` | `cudaMallocHost` | Decoder copies BGR frame into it |
| `FrameSlot::d_bgr` | `cudaMalloc` | H2D destination / preprocess input |
| TensorRT input | backend `cudaMalloc` | Preprocess output |

```text
FFmpeg pageable frame
  -> CPU memcpy into pinned FrameSlot::h_bgr
  -> cudaMemcpyAsync to FrameSlot::d_bgr
```

The H2D source is pinned, but the CPU copy from the FFmpeg buffer into the slot
remains. At 4K it becomes the dominant decode-side cost (section 7).

## **3. End-to-End Results With Encoding**

### Throughput

| Resolution | Sync fps | Async 2 fps | Speedup | Async 3 fps | Speedup | Async 4 fps | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 720p | 80.6 | 136.3 | 1.69x | 138.4 | 1.72x | 145.9 | 1.81x |
| 1080p | 40.4 | 69.4 | 1.72x | 62.1 | 1.54x | 70.0 | 1.73x |
| 1440p | 23.5 | 37.9 | 1.61x | 33.4 | 1.42x | 36.3 | 1.55x |
| 4K | 10.4 | 16.2 | 1.55x | 15.2 | 1.46x | 15.6 | 1.50x |

### Latency (p50 / p95)

| Resolution | Sync | Async 2 | Async 3 | Async 4 |
|---|---:|---:|---:|---:|
| 720p | 12.16 / 14.04 ms | 13.70 / 17.08 ms | 20.75 / 24.52 ms | 26.08 / 30.31 ms |
| 1080p | 25.54 / 28.35 ms | 27.68 / 32.06 ms | 46.12 / 61.97 ms | 55.90 / 61.85 ms |
| 1440p | 43.68 / 49.31 ms | 51.65 / 57.97 ms | 86.54 / 102.15 ms | 107.49 / 120.52 ms |
| 4K | 98.94 / 107.53 ms | 122.10 / 135.26 ms | 184.41 / 210.57 ms | 247.91 / 270.42 ms |

### Stage medians (sync vs async 2 slots)

| Resolution | Sync decode | Sync infer | Sync encode | Async decode | Async infer | Async encode |
|---|---:|---:|---:|---:|---:|---:|
| 720p | 0.61 ms | 4.44 ms | 6.01 ms | 0.84 ms | 3.83 ms | 6.45 ms |
| 1080p | 1.05 ms | 7.37 ms | 13.63 ms | 2.02 ms | 5.61 ms | 13.81 ms |
| 1440p | 1.99 ms | 11.46 ms | 24.32 ms | 3.86 ms | 7.34 ms | 25.81 ms |
| 4K | 4.57 ms | 19.43 ms | 55.15 ms | 7.15 ms | 19.78 ms | 61.33 ms |

With encoding, the sync GPU infer stage is inflated at 1440p/4K because the GPU
idles during the 24-55 ms encode and loses its boosted state. The async worker
overlaps encode with GPU work, but at 4K the encode thread itself becomes the
limit: 61.33 ms/frame means about 16.3 fps, and the measured 16.2 fps confirms
that 4K async is encode-bound. The async infer stage is also higher than its
no-encode value at 4K (19.78 vs 7.98 ms) because the worker finishes early and
waits behind the encoder, so the GPU drops out of boost between frames.

## **4. Slot Count Tradeoff**

| Resolution | 2 fps | 3 fps | 4 fps | 2 p50 | 3 p50 | 4 p50 |
|---|---:|---:|---:|---:|---:|---:|
| 720p | 136.3 | 138.4 | 145.9 | 13.70 ms | 20.75 ms | 26.08 ms |
| 1080p | 69.4 | 62.1 | 70.0 | 27.68 ms | 46.12 ms | 55.90 ms |
| 1440p | 37.9 | 33.4 | 36.3 | 51.65 ms | 86.54 ms | 107.49 ms |
| 4K | 16.2 | 15.2 | 15.6 | 122.10 ms | 184.41 ms | 247.91 ms |

More slots add queue depth and increase end-to-end latency, but give no
consistent throughput gain. With encoding the pipeline is limited by the
encoder, so extra slots only buffer more frames. Two slots remain the default
for both latency and throughput.

## **5. Results Without Encoding**

| Resolution | Sync fps | Async 2 fps | Async 3 fps | Async 4 fps | Best speedup |
|---|---:|---:|---:|---:|---:|
| 720p | 178.9 | 219.8 | 232.7 | 235.1 | 1.31x |
| 1080p | 129.4 | 178.9 | 190.3 | 197.4 | 1.53x |
| 1440p | 92.7 | 152.8 | 150.0 | 158.7 | 1.71x |
| 4K | 56.5 | 91.6 | 95.8 | 96.2* | 1.70x |

\* 4K 4-slot single run measured 86.2 fps; repeated runs measured 75.4-102.5
fps, median 96.2, so the 4K 4-slot cell is within noise.

Async 2-slot stage medians:

| Resolution | Decode | H2D + pre + infer | Post | Draw | E2E p50 | Wall ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| 720p | 0.92 ms | 3.65 ms | 0.03 ms | 0.07 ms | 7.78 ms | 4.55 ms |
| 1080p | 2.28 ms | 4.58 ms | 0.03 ms | 0.08 ms | 10.02 ms | 5.59 ms |
| 1440p | 4.25 ms | 5.42 ms | 0.04 ms | 0.09 ms | 11.62 ms | 6.55 ms |
| 4K | 9.82 ms | 7.98 ms | 0.06 ms | 0.13 ms | 18.52 ms | 10.91 ms |

Async draw is much cheaper than sync draw (0.13 vs 2.60 ms at 4K) because the
worker draws directly on the pinned BGR frame, while the sync path copies the
4K frame into an OpenCV canvas first.

### Nsight Systems 4K

`Nsight/phase2b_4k_async_2slots.nsys-rep` (600 frames, 2 slots):

- GPU kernels: about 2.0 ms/frame, 13.4% of the captured span; the GPU is idle
  most of the time.
- H2D: 3.19 ms/frame (12.4 MB, about 3.9 GB/s).
- Preprocess kernel: 50.8 us/frame (2.5% of kernel time).
- Decode thread: 9.82 ms/frame, the largest stage.

At 4K without encoding the pipeline is decode-bound: decode 9.82 ms vs worker
8.17 ms, while GPU compute is only about 2.0 ms/frame. Removing the pinned copy
(or NVDEC) is the highest-leverage next step.

## **6. Detection and Output Validation**

All 12 corpus files (3 scenes x 4 resolutions, 900 frames each) were processed
by both pipelines and compared per frame by class and IoU. All pass with zero
unmatched detections and zero score/box delta (test1 shown):

| Resolution | Frames | Detections | Unmatched | Max delta | Result |
|---|---:|---:|---:|---:|---|
| 720p | 900 | 134 | 0 | 0 | PASS |
| 1080p | 900 | 143 | 0 | 0 | PASS |
| 1440p | 900 | 139 | 0 | 0 | PASS |
| 4K | 900 | 153 | 0 | 0 | PASS |

4-slot parity was spot-checked on `test1_720p` and `test1_4k`: both PASS with
zero unmatched detections. With encoding, every async run reported
`decoded=900 inferred=900 encoded=900` and wrote a complete output video.

```bash
./scripts/verify_sync_async_parity.sh \
  build/cuda-trt/road_damage_video \
  build/cuda-trt/road_damage_async \
  build/cuda-trt/tools/compare_detections
```

The check is registered in CTest as `SyncAsyncParity` (label `integration`).

## **7. Observations**

### Where the gain comes from.
With encoding, async improves throughput by 1.55x-1.72x (2 slots) because the
encoder runs while the GPU worker processes the next frame. The gain is largest
at 720p/1080p where encode (6-14 ms) and GPU work (4-8 ms) are comparable; at
4K the encode thread is 61 ms and the pipeline is encode-bound.

Without encoding, async improves by 1.23x-1.70x. The gain grows with resolution
because the independent decode thread hides more of the decode cost; at 4K the
pipeline is decode-bound.

Against the Phase 1 sync CPU baseline (no encode), async GPU is 2.56x / 2.25x /
2.19x / 1.83x faster at 720p / 1080p / 1440p / 4K.

### Latency tradeoff.
Async p50 is slightly higher than sync at low resolutions (13.7 vs 12.2 ms at
720p) and grows with slots: 2 slots add one frame of queueing, 4 slots add
several. At 4K async p50 is 122 ms vs 99 ms sync, but throughput is 1.55x
higher. Use 2 slots for latency; 3-4 slots only for offline runs, and only when
the encoder is not the limit.

### The 4K encode bottleneck.
At 4K the software `mpeg4` encoder costs 55-61 ms/frame, more than the entire
GPU pipeline. Async overlaps it but cannot beat it: 16.2 fps is essentially
1000/61.3. Further GPU optimization will not raise 4K encoded throughput;
NVENC or encoding a downscaled output is required.

### The 4K decode bottleneck (no encode).
Without encoding, decode is 9.82 ms/frame versus 8.17 ms for the worker. Most of
the decode cost is the CPU copy from the FFmpeg frame into the pinned slot
(9.82 ms async vs 4.46 ms sync decode). Decode-into-pinned or NVDEC is the next
step.

### Slot count.
2/3/4 slots do not differ consistently in throughput, while p50 roughly doubles
from 2 to 4 slots. The blocking queues make extra slots pure latency, not extra
parallelism, because there is one GPU worker and one encoder.

### Detection consistency.
Sync and async are bit-identical on every corpus file and resolution; only
scheduling differs. The CPU-vs-GPU near-ties and their tolerances are documented
in Phase 1.

## **8. FrameSlot Lifecycle and Thread-Safety Audit**

- Slot objects are owned by `slot_storage`; queues carry non-owning pointers.
- Flow: `free_queue -> infer_queue -> encode_queue -> free_queue`.
- Each queue has a mutex/condition variable and a single producer/consumer.
- One GPU worker means one TensorRT context; inference calls are serialized.
- `stop_requested`/`failed` are atomics; statistics and error strings are mutex
  protected.
- Worker threads are joined before slots, source, writer and backend resources
  are released.

Remaining risks:

- The public `init()/run()/stop()` API is not safe for concurrent control calls.
- A blocking `source->read()` cannot be cancelled by `stop()`; MP4 is fine, RTSP
  will need an interrupt callback/timeout.
- Worker exceptions are not propagated; errors are reported through
  `failed/last_err`.
- No explicit slot-state assertions or debug checks exist yet.
- No per-slot CUDA event is needed now because `TensorInfer` synchronizes, but
  one would be required for future asynchronous inference.

## **9. P0 Checklist**

| Task | Status | Notes |
|---|---|---|
| Pinned memory / async H2D | Done | `FrameSlot::h_bgr` uses `cudaMallocHost`; the FFmpeg-to-pinned copy remains |
| Uniform benchmark measurement | Done | Wall-clock after init for both apps |
| Nsight Systems timeline | Done | 4K capture `Nsight/phase2b_4k_async_2slots.nsys-rep` |
| FrameSlot lifecycle / thread safety | Partial | Ownership and join order audited; stress tests and state assertions pending |
| Per-frame correctness comparison | Done | 12/12 corpus videos match, 0 unmatched; CTest `SyncAsyncParity` |
| Queue latency tuning | Partial | 2/3/4 slots measured; 2 slots is the default |

## **10. Caveats**

- Measurements are from WSL2, single-stream video, software decode/encode.
- One run per cell; run-to-run variance is roughly 5-10% at 720p/1080p and up to
  about 35% in the repeated 4K 4-slot cells.
- At 4K the sync GPU stage timings with encoding are inflated by GPU/PCIe idle
  between frames; the no-encode table is the clean comparison.
- The 720p/1080p/1440p inputs are downscales of the same 4K source; they are not
  native sensor output.
- The pipeline is three-stage overlap, not full four-stage overlap.
- No RTSP, NVDEC, NVENC, or multi-stream batching is included.

## **11. Next Steps**

1. Repeat every cell 3 times and report medians with variance.
2. Implement decode-into-pinned or NVDEC, then re-profile the 4K no-encode path.
3. Evaluate NVENC or a downscaled output for the 4K encode-bound case.
4. Add slot-state assertions and queue stress tests.
5. Re-run with RT-DETR and port a reduced matrix to Orin NX.
