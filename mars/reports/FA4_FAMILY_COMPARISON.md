# FA4 on Mars GPU — Performance Comparison Report

> Date: 2026-12-24. Measured sequentially on an idle Mars GPU, fp16, upstream grid limited to the range
> supported by the independent FA4 codegen kernel: `head_dim` ∈ {64,128}, hidden=2048,
> `seqlen` ∈ {512,1024,2048,4096,8192}, `batch=16384/seqlen`, causal on/off (**20 shape points**).
> Warmup 3 + median of 10 runs per point (excluding initial one-time `htcc` compile).

## Implementations compared

| Label | What it is |
|---|---|
| **FA4-Mars (this repo)** | This repository `flash-attn-4-mars` (0.2.0): independent FA4 kernel implementation via bundled codegen (CuTeDSL-style DSL → C++ → `htcc` with SDK `hctlass`/`cute`). Not routed to FA2 and does not call vendor libraries. |
| **FA4 API prototype (baseline)** | Earlier FA4 API prototype (`mars-hctlass-dsl` `fa4/` subpackage): same public API shape, baseline codegen kernel (BM64/BN64, 4 warps, no smem swizzle or LDS prefetch optimizations). Serves as the API-prototype baseline. |
| **FA2 native (vendor wheel)** | Vendor prebuilt FlashAttention-2 wheel (`flash_attn` 2.6.3 `+mars...`) — external reference baseline (used here only to measure throughput reference). |
| **FA3 native (vendor binary)** | Vendor prebuilt FlashAttention-3 binary (`flash_attn_3_cuda`) — external reference baseline. |

## Summary

| Implementation | Peak TFLOPS (20 shapes) | Mean TFLOPS (20 shapes) | Mean S≤4096 TFLOPS (12 shapes) |
|---|---|---|---|
| **FA4-Mars (this repo)** | **22.0** | **17.0** | **16.0** |
| FA4 API prototype (baseline) | 10.1 | 7.8 | 7.5 |
| FA2 native (vendor wheel) | 136.8 | 97.8 | 92.1 |
| FA3 native (vendor binary) | 131.1 | 74.4 | 69.4 |

Key findings (honest):
1. **This repo is 2.17× faster than the early FA4 API prototype** (mean 17.0 vs 7.8 TFLOPS on the 20-shape grid;
   peak 22.0 vs 10.1 TFLOPS). The gain comes from the smem swizzle (`Swizzle<3,3,3>`), LDS software prefetch,
   and D=128 BN=32 / 2-stage KV ring optimizations in this repo.
2. **Still well below mature native FA2 / FA3 kernels**: native FA2 averages 97.8 TFLOPS and native FA3 74.4 TFLOPS
   on the same 20 shapes (peaks 136.8 and 131.1 TFLOPS). This independent codegen FA4 kernel reaches ~22 TFLOPS
   (~16% of native FA2 on average; ~9% of the 239 TFLOPS MMA hardware peak). We do not claim parity with native kernels.
3. **Correctness & API coverage**: 47/47 PASS on the real-card test matrix (fp16/bf16, D64/D128, causal, tail blocks,
   LSE, sliding window, softcap, GQA, cross-attention, qkvpacked, varlen, combine). Backward is intentionally not
   implemented in this forward-only package.

## Per-shape results (TFLOPS, fp16)

| head_dim | causal | S | FA4-Mars (this repo) | FA4 API prototype (baseline) | FA2 native (vendor wheel) | FA3 native (vendor binary) |
|---|---|---|---|---|---|---|
| 64 | 0 | 512 | 15.5 | 8.7 | 74.6 | 66.3 |
| 64 | 0 | 1024 | 18.2 | 9.2 | 89.4 | 67.5 |
| 64 | 0 | 2048 | 20.2 | 9.7 | 99.6 | 38.1 |
| 64 | 0 | 4096 | 21.4 | 10.0 | 105.7 | 61.2 |
| 64 | 0 | 8192 | 22.0 | 10.1 | 109.6 | 65.6 |
| 64 | 1 | 512 | 7.6 | 4.2 | 47.3 | 31.8 |
| 64 | 1 | 1024 | 11.1 | 5.8 | 67.4 | 48.6 |
| 64 | 1 | 2048 | 14.8 | 7.4 | 85.8 | 57.6 |
| 64 | 1 | 4096 | 18.0 | 8.5 | 105.5 | 63.9 |
| 64 | 1 | 8192 | 20.0 | 9.2 | 105.3 | 76.4 |
| 128 | 0 | 512 | 16.1 | 7.8 | 84.0 | 81.7 |
| 128 | 0 | 1024 | 18.4 | 8.1 | 106.4 | 102.7 |
| 128 | 0 | 2048 | 20.2 | 8.5 | 122.1 | 117.3 |
| 128 | 0 | 4096 | 21.4 | 8.7 | 130.4 | 125.6 |
| 128 | 0 | 8192 | 22.0 | 8.8 | 136.8 | 131.1 |
| 128 | 1 | 512 | 7.8 | 3.7 | 54.7 | 38.7 |
| 128 | 1 | 1024 | 11.5 | 5.2 | 78.6 | 49.6 |
| 128 | 1 | 2048 | 15.2 | 6.5 | 102.5 | 70.2 |
| 128 | 1 | 4096 | 18.2 | 7.5 | 119.3 | 90.0 |
| 128 | 1 | 8192 | 20.2 | 8.1 | 130.3 | 103.9 |

## Reproduction and raw data

- Benchmark script: `mars/benchmarks/bench_fa4_family.py` (set `FA4_MARS_SRC` or install the package).
- Raw results: `mars/benchmarks/fa4_family_*.jsonl`.
- Charts: `mars/reports/charts/fa4_family_vs_seqlen.{svg,png}`, `mars/reports/charts/fa4_family_peak_mean.{svg,png}`.
