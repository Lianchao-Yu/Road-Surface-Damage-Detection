# CUDA-Accelerated Road Damage Inference Pipeline

A C++17 / CUDA / TensorRT video inference prototype for road damage detection on
an NVIDIA RTX 4060 Laptop GPU. The project covers software video I/O, GPU
preprocessing, TensorRT inference, CPU postprocessing, and sync/async pipelines.

## Overview

```text
MP4 / RTSP
  -> FFmpeg software H.264 decode
  -> CUDA letterbox preprocessing
  -> TensorRT YOLO inference
  -> CPU postprocessing
  -> annotated video / evidence
```

The model is a fine-tuned YOLO11n with four classes:

```text
D00, D10, D20, D40
```

Two execution paths are provided:

- **Sync:** decode -> preprocess -> infer -> postprocess -> encode in one loop.
- **Async:** decoder, GPU worker, and encoder run in parallel with bounded
  queues and reusable frame slots.

## System Design

Both modes share the same core stages: software decode, GPU letterbox
preprocessing, TensorRT inference, CPU postprocessing, and optional encoding.
The difference is how the stages are scheduled.

### Sync Pipeline

A single thread runs decode, preprocess, inference, postprocess and encode in
sequence. It is the correctness baseline and has the simplest resource model,
but the GPU idles while the CPU performs software encoding.

<p align="center">
  <img src="results/SystemLevelDesign/Phase1_syncPipeline.drawio.svg"
       alt="Sync pipeline" width="100%">
</p>

Source: `results/SystemLevelDesign/Phase1_syncPipeline.drawio.svg`.

### Async Pipeline

Decode, GPU work and encoding run on separate threads. A bounded queue connects
each pair of stages, and a fixed pool of `FrameSlot` objects carries the frame
buffers and metadata. The decoder can prepare the next frame while the GPU worker
runs inference and the encoder writes the previous result. Two slots are the
default latency/throughput balance.

<p align="center">
  <img src="results/SystemLevelDesign/Phase2_Async.drawio.svg"
       alt="Async pipeline" width="100%">
</p>

Source: `results/SystemLevelDesign/Phase2_Async.drawio.svg`.

## Key Results

Measured on WSL2 with an RTX 4060 Laptop GPU, CUDA 13.5 and TensorRT 11.4.
Median wall-clock speedups over three runs. Each performance cell uses 300
frames and 10 warmup frames.

| Phase | Comparison | 720p | 1080p | 1440p | 4K |
|---|---|---:|---:|---:|---:|
| 1 | GPU preprocessing vs OpenCV u8 | 1.15x | 1.11x | 1.03x | 1.02x |
| 2A | Async vs sync, software encoding | 1.52x | 1.43x | 1.38x | 1.41x |
| 2B | Async vs sync, no encoding | 1.17x | 1.30x | 1.45x | 1.47x |

The main findings:

- OpenCV u8 is a strong CPU baseline. GPU preprocessing only becomes clearly
  faster at 720p/1080p; at 4K the H2D transfer dominates.
- With software encoding, async overlap gives about 1.4x-1.5x throughput, but the
  encoder becomes the bottleneck at 4K.
- Without encoding, async overlap gives about 1.2x-1.5x throughput; 4K is
  decode-bound, not GPU-bound.

## Result Charts

### Phase 1: OpenCV CPU baseline vs GPU preprocessing

![Phase 1 preprocessing](results/picture/phase1_preprocessing.png)

Left: end-to-end throughput without encoding. Right: preprocessing stage cost.
The GPU stage includes H2D. At 4K the GPU upload (4.04 ms) is more expensive than
OpenCV preprocessing (1.87 ms), so the total is effectively tied.

### Phase 2A: Sync vs async with software encoding

![Phase 2A async encoding](results/picture/phase2a_async_encode.png)

Async overlaps the software encoder with GPU work, improving throughput by
1.38x-1.52x. The latency panel shows p50 with p95 whiskers: queueing increases
end-to-end latency even though throughput improves.

### Phase 2B: No-encode scaling and 4K bottleneck

![Phase 2B no-encode scaling](results/picture/phase2b_noencode_scaling.png)

Without encoding, async overlap improves throughput by 1.17x-1.47x. The right
panel shows why 4K is decode-bound: decode takes 9.51 ms/frame while the GPU
worker takes 7.92 ms and GPU kernels take only about 2.02 ms.

### Summary

![Summary speedups](results/picture/summary_speedups.png)

Speedups across all three phases. Phase 2A measures encoder overlap; Phase 2B
measures decode/pipeline overlap without encoding.

## Nsight Timeline

Steady-state frames **F100-F104**, both plots use the same 0-55 ms x-axis.

### Sync

![Sync timeline](results/picture/sync_720p_timeline.png)

Decode and GPU execution are serialized on the main thread. Measured overlap:
`T_overlap = 0.00 ms`.

### Async

![Async timeline](results/picture/async_720p_timeline.png)

The decoder and GPU worker overlap. Measured overlap: `T_overlap = 3.39 ms`.

Overlap definition:

```text
T_overlap = |D ∩ (K ∪ M)|

D = union of CPU decode ranges
K = union of GPU kernel ranges
M = union of GPU memcpy ranges
```

The timelines are rendered from Nsight SQLite exports, not captured from the
GUI. The raw reports are in `Nsight/`:

```text
Nsight/sync_720p_120f.nsys-rep
Nsight/async_720p_120f.nsys-rep
Nsight/phase2b_4k_async_2slots.nsys-rep
```

## Build

```bash
cmake --preset cuda-trt
cmake --build --preset cuda-trt
ctest --preset cuda-trt
```

## Run

```bash
# Sync with OpenCV CPU preprocessing (performance baseline)
./build/cuda-trt/road_damage_video \
  --video dataset/video/uniform/test1_720p.mp4 \
  --preprocess cv --no-write --warmup 10

# Sync with GPU preprocessing
./build/cuda-trt/road_damage_video \
  --video dataset/video/uniform/test1_720p.mp4 \
  --preprocess gpu --no-write --warmup 10

# Async pipeline, two slots
./build/cuda-trt/road_damage_async \
  --video dataset/video/uniform/test1_720p.mp4 \
  --slots 2 --no-write --warmup 10
```

Add `--out output.mp4` to write an annotated video. `road_damage_video` also
supports `--preprocess cpu|cv|cv-float|gpu`.

## Reproduce Results

```bash
# Three runs per cell, CSV in Profiling/measurements.csv
python3 scripts/bench_profiling.py --runs 3

# Generate the result charts in results/picture
python3 scripts/plot_profiling.py

# Render Nsight timelines from exported SQLite
python3 scripts/render_nsight_timeline.py \
  --sqlite /tmp/sync_720p_120f.sqlite --mode sync \
  --start-frame 100 --end-frame 104 --xlim-max 55 \
  --output results/picture/sync_720p_timeline.png
```

## Project Layout

```text
include/road_damage/     public headers
src/app/                 sync and async video applications
src/cpu/                 CPU preprocessing and YOLO postprocessing
src/cuda/                fused CUDA preprocessing
src/io/                  FFmpeg video source
src/pipeline/            async pipeline and frame queues
src/inference/           TensorRT backend
tools/                   yolo_infer and video_probe
tests/                   unit and integration tests
scripts/                 benchmarking and timeline rendering
Profiling/               Phase 1/2A/2B reports and raw measurements
Nsight/                  Nsight reports and timelines
results/picture/         generated charts
```

## Validation

- CPU/CUDA preprocessing compared against a hand-written and OpenCV reference.
- Sync/async parity checked per frame on a 3-scene x 4-resolution corpus.
- CTest includes `SyncAsyncParity`; the current suite passes 34/34.

## Limitations

- Single stream; no RTSP reconnect, multi-stream batching, or NVDEC/NVENC.
- Software H.264 decode and software `mpeg4` encode.
- Lower resolutions are Lanczos downscales of the 4K source, not native sensor
  output.
- The async pipeline is three-stage overlap; preprocess, inference and
  postprocess remain in one GPU worker.
- RT-DETR C++ inference/postprocessing is not integrated.

## Documentation

- `Profiling/phase1.md`: CPU vs GPU preprocessing.
- `Profiling/phase2A.md`: sync vs async with encoding.
- `Profiling/phase2B.md`: no-encode scaling, parity and 4K bottleneck.
- `Nsight/README.md`: Nsight reports, NVTX ranges and timeline details.
