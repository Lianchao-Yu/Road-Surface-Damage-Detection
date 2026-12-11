# Nsight Deliverables

Final Nsight Systems files for the closed Phase 1/2 project.

## Reports

| File | Content |
|---|---|
| `sync_720p_120f.nsys-rep` | Sync pipeline, 720p, 120 frames |
| `async_720p_120f.nsys-rep` | Async 2-slot pipeline, 720p, 120 frames |
| `sync_720p_120f_stats.txt` | Sync kernel/API/memory/NVTX summary |
| `async_720p_120f_stats.txt` | Async kernel/API/memory/NVTX summary |
| `phase2b_4k_async_2slots.nsys-rep` | 4K async 2-slot no-encode report |
| `phase2b_4k_async_2slots_stats.txt` | 4K report stats |

Reports use Nsight Systems **2026.5.1** so they open in the matching GUI.

## NVTX Ranges

Every stage range carries the frame ID:

```text
decode frame=<id>
preprocess frame=<id>
infer frame=<id>
post frame=<id>
draw frame=<id>
encode frame=<id>
```

The async report also has an outer `gpu frame=<id>` range on the GPU worker.

## Steady-State Timelines

The PNGs use frames **F100-F104**, not startup frames.

| File | Frames | Window | CPU Decode || GPU Execution |
|---|---|---:|---:|
| `sync_720p_timeline.png` | F100-F104 | 51.73 ms | 0.00 ms |
| `async_720p_timeline.png` | F100-F104 | 52.15 ms | 3.39 ms |

Both figures use the same x-axis range, **0-55 ms**.

Overlap definition:

```text
T_overlap = |D ∩ (K ∪ M)|
D = union of CPU decode ranges
K = union of GPU kernel ranges
M = union of GPU memcpy ranges
```

The previous F3-F7 timeline used startup frames. Async took 103 ms for five
frames because the pipeline was still filling; at steady state both windows are
about 52 ms. The green row and bands show the measured overlap. The Encoder
track is omitted when encoding is disabled (`--no-write`).

Nsight Systems GUI cannot run headless in this WSL setup, so the PNGs are
rendered from the report SQLite data. Open the `.nsys-rep` files on Windows for
interactive inspection.

## Reproduce

```bash
nsys profile --trace=cuda,nvtx,osrt \
  --resolve-symbols=false \
  -o /tmp/sync_720p_120f \
  ./build/cuda-trt/road_damage_video \
    --video dataset/video/uniform/test1_720p.mp4 \
    --engine models/best.engine --preprocess gpu \
    --max-frames 120 --warmup 10 --no-write

nsys profile --trace=cuda,nvtx,osrt \
  --resolve-symbols=false \
  -o /tmp/async_720p_120f \
  ./build/cuda-trt/road_damage_async \
    --video dataset/video/uniform/test1_720p.mp4 \
    --engine models/best.engine --slots 2 \
    --max-frames 120 --warmup 10 --no-write

nsys export --type sqlite \
  --output=/tmp/sync_720p_120f.sqlite \
  Nsight/sync_720p_120f.nsys-rep

python3 scripts/render_nsight_timeline.py \
  --sqlite /tmp/sync_720p_120f.sqlite --mode sync \
  --start-frame 100 --end-frame 104 --xlim-max 55 \
  --output Nsight/sync_720p_timeline.png
```
