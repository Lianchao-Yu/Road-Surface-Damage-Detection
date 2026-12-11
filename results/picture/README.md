# Profiling Charts

Generated from the data in:

- `Profiling/phase1.md`
- `Profiling/phase2A.md`
- `Profiling/phase2B.md`

Reproduce:

```bash
python3 scripts/plot_profiling.py
```

| File | Content |
|---|---|
| `phase1_preprocessing.png` | OpenCV u8 vs GPU preprocessing throughput and stage cost |
| `phase2a_async_encode.png` | Sync vs async throughput and latency with software encoding |
| `phase2b_noencode_scaling.png` | No-encode scaling and the 4K bottleneck |
| `summary_speedups.png` | Speedup comparison across all three phases |
| `sync_720p_timeline.png` | Nsight 5-frame timeline, F100-F104 |
| `async_720p_timeline.png` | Nsight 5-frame timeline, F100-F104 |

The timeline images use the Nsight SQLite export from
`Nsight/sync_720p_120f.nsys-rep` and `Nsight/async_720p_120f.nsys-rep`.
