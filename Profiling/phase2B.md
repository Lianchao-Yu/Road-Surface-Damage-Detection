# Phase 2B: No-Encode Scaling, Parity and 4K Bottleneck

**Date:** 2026-12-10

**Scope:** No-encoding path, resolution scaling, sync/async parity and the 4K
bottleneck. Software H.264 decode only.

## Test Setup

| Item | Configuration |
|---|---|
| CPU / GPU | i7-12700H / RTX 4060 Laptop, 8 GB |
| Platform | WSL2, CUDA 13.5, TensorRT 11.4 |
| Model | `models/best.engine` (YOLO, 4 classes) |
| Sync | `road_damage_video --preprocess gpu --no-write` |
| Async | `road_damage_async --slots 2 --no-write` |
| Input | `dataset/video/uniform/test1_{720p,1080p,1440p,4k}.mp4` |
| Measurement | 300 frames, 10 warmup, 3 runs, median wall-clock |

## Results

| Resolution | Sync GPU | Async 2 slots | Speedup | Sync p50 | Async p50 |
|---|---:|---:|---:|---:|---:|
| 720p | 140.5 fps | 164.3 fps | 1.17x | 6.00 ms | 9.59 ms |
| 1080p | 109.7 fps | 142.7 fps | 1.30x | 7.92 ms | 11.40 ms |
| 1440p | 84.0 fps | 121.7 fps | 1.45x | 10.50 ms | 13.10 ms |
| 4K | 53.7 fps | 78.7 fps | 1.47x | 17.08 ms | 19.39 ms |

## 4K Bottleneck

Representative 4K async stage medians:

```text
decode : 9.51 ms
worker : 7.92 ms (H2D + preprocess + infer + post)
GPU    : about 2.0 ms of kernel time
```

At 4K without encoding the pipeline is decode-bound. The extra pinned-slot copy
is a large part of decode: about 9.5 ms async vs 4.5 ms in the sync path.
TensorRT and preprocessing are not the limit.

## Parity

All 12 corpus videos (3 scenes x 4 resolutions, 900 frames each) pass sync vs
async parity with zero unmatched detections and zero score/box delta. The CTest
`SyncAsyncParity` covers one representative video.

## Nsight

```text
Nsight/phase2b_4k_async_2slots.nsys-rep
Nsight/phase2b_4k_async_2slots_stats.txt
```

| Metric | Value |
|---|---|
| GPU kernel time | about 2.02 ms/frame |
| GPU busy | about 6.3% of captured span |
| H2D | 302 copies, 3.43 ms/frame |
| Preprocess kernel | 300 launches, 50.8 us/frame |
| D2H | 301 copies, 33.9 us/frame |
| CPU wait | 86.7% `pthread_cond_wait` |

The 300-frame 4K capture shows a large amount of GPU idle time while the
decoder runs.

### Sync vs Async 5-frame timeline

NVTX ranges carry frame IDs (`decode/preprocess/infer/post/draw/encode
frame=N`). The 720p captures use 120 frames; the timeline plots steady-state
F100-F104 with a shared 0-55 ms x-axis:

| File | Mode | 5-frame window | CPU Decode || GPU Execution |
|---|---|---:|---:|
| `Nsight/sync_720p_timeline.png` | Sync | 51.73 ms | 0.00 ms |
| `Nsight/async_720p_timeline.png` | Async 2 slots | 52.15 ms | 3.39 ms |

The overlap is computed as:

```text
T_overlap = |D ∩ (K ∪ M)|
D = union of CPU decode ranges
K = union of GPU kernel ranges
M = union of GPU memcpy ranges
```

The green overlap row and bands mark the measured intersection. Earlier F3-F7
used startup frames, which made the async window look much longer; at F100-F104
both windows are about 52 ms. The empty Encoder track is omitted because the
captures use `--no-write`. Full reports:
`Nsight/sync_720p_120f.nsys-rep` and `Nsight/async_720p_120f.nsys-rep`.

## Conclusions

- Without encoding, async gains grow with resolution because decode overlaps
  GPU work: 1.17x at 720p, 1.47x at 4K.
- 4K is decode-bound. The next useful optimization is decode-into-pinned or
  NVDEC, not another TensorRT/preprocess change.
- With encoding enabled, 4K becomes encode-bound; see Phase 2A.
- Two slots remain the default. More slots add queue latency without a
  consistent throughput gain.

## Notes

- Performance table uses test1; parity covers all three scenes.
- Lower resolutions are downscales of the 4K source, not native sensor data.
- The Nsight capture uses 300 frames and instrumentation overhead; compare its
  per-frame GPU/H2D figures, not its wall time.
- The report was generated with Nsight Systems 2026.5.1 for GUI compatibility.
