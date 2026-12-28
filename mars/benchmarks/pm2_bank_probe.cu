// pm2_bank_probe.cu — smem bank-conflict probe matrix for FA4 V staging.
//
// Standalone real-machine probe (NOT part of the package; no torch). Measures
// the relative cost of V smem staging store/load patterns x swizzle variants
// with a fixed-loop methodology (bw.cu precedent: host cudaEvent timing over
// repeated grid launches; smem bank structure on this platform has NO
// documented evidence — this probe is the定界 instrument, plan §8.1/PM2).
//
// Matrix (per (BN,HD) in {(64,64),(32,128)}, NTHR=256, GRID=208, R=32 reps):
//   STORE modes:
//     rm    : physical [N,D] (d-contiguous), vectorized 128-bit stores
//             (gmem input [N,D])            — current FA4_V_STORE=rm path
//     vt    : physical [D,N] (n-contiguous), scalar 16-bit transpose stores
//             (gmem input [N,D])            — current FA4_V_STORE=vt path
//     vtvec : physical [D,N], vectorized 128-bit stores
//             (gmem input pre-transposed [D,N]) — plan §8.2 gmem-pretranspose
//             option (needs V^T materialized upstream)
//   SWIZZLES (offset transform on element offsets):
//     0 none      : off
//     1 sw333     : off ^ ((off & 0x1C0) >> 3)          (current Sw<3,3,3>)
//     2 dimgrp16  : 16B-chunk XOR keyed on (d>>3)&7     (lucebox-style, §8.1)
//     3 fa2       : off ^ (((off >> 6) & 3) << 4)       (FA2-Mars Sw<2,4,2>)
//   LOAD patterns (B-fragment access; fragment layout per F7/CDNA-MFMA:
//   lane l, value u -> d = ntile*16 + l%16, n_seq = ktile*16 + 4*(l/16) + u):
//     rm physical : scalar 16-bit loads (4 values HD apart — strided)
//     vt physical : 64-bit loads (4 consecutive n_seq — contiguous)
//
// Checks (smoke-level; PM1 on the real kernel remains the numerical
// authority): store phase verifies every logical (d,n) sits at its swizzled
// physical offset; load phase verifies fragment reads match the oracle.
// Value pattern = (n*13 + d*7) & 2047 (half-exact); the value space is not
// injective over the full domain, so a pathological store collision could
// in principle mask itself — accepted for a relative-throughput probe.
//
// Build (real machine):  htcc -x hpcc -O2 -std=c++17 pm2_bank_probe.cu \
//     -o pm2_bank_probe -lruntime_cu
// Compile check (SDK present, no GPU): same command; run requires a GPU.
#include <cuda_runtime.h>
#include <hctlass/numeric_types.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using hct = hctlass::half_t;
typedef __NATIVE_VECTOR__(4, int) fa4_probe_vec4_t;

__device__ __forceinline__ int pm2_swz(int off, int d, int W) {
  if (W == 0) return off;
  if (W == 1) return off ^ ((off & 0x1C0) >> 3);
  if (W == 2) {
    const int c = off >> 3;
    const int k = (d >> 3) & 7;
    return ((c ^ k) << 3) | (off & 7);
  }
  return off ^ (((off >> 6) & 3) << 4);  // W == 3
}

__device__ __forceinline__ float pm2_h2f(hct v) {
  return static_cast<float>(v);
}

__device__ __forceinline__ hct pm2_val(int d, int n) {
  return static_cast<hct>((n * 13 + d * 7) & 2047);
}

static inline hct pm2_val_host(int d, int n) {
  return static_cast<hct>((n * 13 + d * 7) & 2047);
}

// ---------------------------------------------------------------------------
// Store kernel: timed fixed-loop staging store + oracle check.
// gmem: M==2 (vtvec): [HD, BN] d-major; M==0/1: [BN, HD] n-major.
// ---------------------------------------------------------------------------
template <int BN, int HD, int NTHR, int M, int W, int R>
__global__ void pm2_store_kernel(const hct *__restrict__ g,
                                 float *__restrict__ cyc,
                                 int *__restrict__ chk) {
  extern __shared__ hct smem[];
  const int tidx = threadIdx.x;
  constexpr int CPR = HD / 8;
  constexpr int TOT = BN * HD / 8;
  constexpr int NCHUNK = (TOT + NTHR - 1) / NTHR;

  int sink = 0;
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < NCHUNK; ++c) {
      const int chunk = tidx + c * NTHR;
      if (chunk >= TOT) break;
      if constexpr (M == 2) {
        const int d = chunk / (BN / 8);
        const int n0 = (chunk % (BN / 8)) * 8;
        fa4_probe_vec4_t v = __builtin_htc_ldg_b128(
            (fa4_probe_vec4_t *)(g + (long)d * BN + n0), 0, -1, true, true, false,
            false);
        *(fa4_probe_vec4_t *)(smem + pm2_swz(d * BN + n0, d, W)) = v;
      } else {
        const int n = chunk / CPR;
        const int d0 = (chunk % CPR) * 8;
        fa4_probe_vec4_t v = __builtin_htc_ldg_b128(
            (fa4_probe_vec4_t *)(g + (long)n * HD + d0), 0, -1, true, true, false,
            false);
        if constexpr (M == 0) {
          *(fa4_probe_vec4_t *)(smem + pm2_swz(n * HD + d0, d0, W)) = v;
        } else {
          const hct *e = (const hct *)&v;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            smem[pm2_swz((d0 + j) * BN + n, d0 + j, W)] = e[j];
          }
        }
      }
    }
  }
  for (int i = tidx; i < BN * HD; i += NTHR) sink += (int)pm2_h2f(smem[i]);
  if (sink == 0x7fffffff) cyc[0] = 1.0f;

  int bad = 0;
  for (int i = tidx; i < BN * HD; i += NTHR) {
    int d, n, phys;
    if constexpr (M == 0) {
      n = i / HD; d = i % HD;
    } else {
      d = i / BN; n = i % BN;
    }
    phys = i;  // physical index equals the logical linear index per layout
    const int slot = pm2_swz(phys, d, W);
    if (pm2_h2f(smem[slot]) != pm2_h2f(pm2_val(d, n))) ++bad;
  }
  if (bad) atomicAdd(chk, bad);
}

// ---------------------------------------------------------------------------
// Load kernel: init smem (untimed swizzled stores) + timed B-fragment loads
// + oracle check. P: 0 = rm physical (scalar), 1 = vt physical (64-bit).
// ---------------------------------------------------------------------------
template <int BN, int HD, int NTHR, int P, int W, int R>
__global__ void pm2_load_kernel(const hct *__restrict__ g,
                                float *__restrict__ cyc,
                                int *__restrict__ chk) {
  extern __shared__ hct smem[];
  const int tidx = threadIdx.x;
  const int lane = tidx & 63;

  for (int i = tidx; i < BN * HD; i += NTHR) {
    int d, n;
    if constexpr (P == 0) {
      n = i / HD; d = i % HD;
    } else {
      d = i / BN; n = i % BN;
    }
    smem[pm2_swz(i, d, W)] = pm2_val(d, n);
  }
  __syncthreads();

  float acc = 0.0f;
  for (int r = 0; r < R; ++r) {
    for (int ntile = 0; ntile < HD / 16; ++ntile) {
      const int d = ntile * 16 + (lane & 15);
      for (int ktile = 0; ktile < BN / 16; ++ktile) {
        const int kbase = ktile * 16 + 4 * (lane >> 4);
        if constexpr (P == 0) {
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int n_seq = kbase + u;
            acc += pm2_h2f(smem[pm2_swz(n_seq * HD + d, d, W)]);
          }
        } else {
          const unsigned long long q =
              *(const unsigned long long *)
                  (smem + pm2_swz(d * BN + kbase, d, W));
          const hct *e = (const hct *)&q;
#pragma unroll
          for (int u = 0; u < 4; ++u) acc += pm2_h2f(e[u]);
        }
      }
    }
  }
  if (acc == 1234567.0f) cyc[1] = 1.0f;

  int bad = 0;
  for (int ntile = 0; ntile < HD / 16; ++ntile) {
    const int d = ntile * 16 + (lane & 15);
    for (int ktile = 0; ktile < BN / 16; ++ktile) {
      const int kbase = ktile * 16 + 4 * (lane >> 4);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int n_seq = kbase + u;
        hct got;
        if constexpr (P == 0) {
          got = smem[pm2_swz(n_seq * HD + d, d, W)];
        } else {
          const unsigned long long q =
              *(const unsigned long long *)
                  (smem + pm2_swz(d * BN + kbase, d, W));
          got = ((const hct *)&q)[u];
        }
        if (pm2_h2f(got) != pm2_h2f(pm2_val(d, n_seq))) ++bad;
      }
    }
  }
  if (bad) atomicAdd(chk, bad);
}

// ---------------------------------------------------------------------------
// Host driver
// ---------------------------------------------------------------------------
#define CK(x)                                                             \
  do {                                                                    \
    cudaError_t e_ = (x);                                                 \
    if (e_ != cudaSuccess) {                                              \
      printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_),          \
             __FILE__, __LINE__);                                         \
      exit(2);                                                            \
    }                                                                     \
  } while (0)

constexpr int GRID = 208;
constexpr int NTHR = 256;
constexpr int R = 32;
constexpr int LAUNCHES = 20;

template <int BN, int HD, int M, int W>
void run_store(const hct *g, float *cyc, int *chk, const char *tag) {
  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  int dev;
  CK(cudaGetDevice(&dev));
  int max_smem = 0;
  CK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  CK(cudaFuncSetAttribute(pm2_store_kernel<BN, HD, NTHR, M, W, R>,
                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                          max_smem));
  CK(cudaMemset(chk, 0, 4));
  CK(cudaEventRecord(t0));
  for (int i = 0; i < LAUNCHES; ++i)
    pm2_store_kernel<BN, HD, NTHR, M, W, R>
        <<<GRID, NTHR, BN * HD * 2>>>(g, cyc, chk);
  CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, t0, t1));
  int bad = 0;
  CK(cudaMemcpy(&bad, chk, 4, cudaMemcpyDeviceToHost));
  printf("store %-10s bn%03d hd%03d swz%d: %9.3f ms/%d  chk=%d\n", tag, BN, HD,
         W, ms / LAUNCHES, LAUNCHES, bad);
  CK(cudaEventDestroy(t0));
  CK(cudaEventDestroy(t1));
}

template <int BN, int HD, int P, int W>
void run_load(float *cyc, int *chk, const char *tag) {
  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  int dev;
  CK(cudaGetDevice(&dev));
  int max_smem = 0;
  CK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  CK(cudaFuncSetAttribute(pm2_load_kernel<BN, HD, NTHR, P, W, R>,
                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                          max_smem));
  CK(cudaMemset(chk, 0, 4));
  CK(cudaEventRecord(t0));
  for (int i = 0; i < LAUNCHES; ++i)
    pm2_load_kernel<BN, HD, NTHR, P, W, R><<<GRID, NTHR, BN * HD * 2>>>(nullptr, cyc, chk);
  CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, t0, t1));
  int bad = 0;
  CK(cudaMemcpy(&bad, chk, 4, cudaMemcpyDeviceToHost));
  printf("load  %-10s bn%03d hd%03d swz%d: %9.3f ms/%d  chk=%d\n", tag, BN, HD,
         W, ms / LAUNCHES, LAUNCHES, bad);
  CK(cudaEventDestroy(t0));
  CK(cudaEventDestroy(t1));
}

template <int BN, int HD>
void run_group(hct *g_nd, hct *g_dn, float *cyc, int *chk) {
  const char *store_tags[3] = {"rm", "vt", "vtvec"};
  // store matrix: 3 modes x 4 swizzles
  for (int w = 0; w < 4; ++w) {
    if (w == 0) {
      run_store<BN, HD, 0, 0>(g_nd, cyc, chk, store_tags[0]);
      run_store<BN, HD, 1, 0>(g_nd, cyc, chk, store_tags[1]);
      run_store<BN, HD, 2, 0>(g_dn, cyc, chk, store_tags[2]);
    } else if (w == 1) {
      run_store<BN, HD, 0, 1>(g_nd, cyc, chk, store_tags[0]);
      run_store<BN, HD, 1, 1>(g_nd, cyc, chk, store_tags[1]);
      run_store<BN, HD, 2, 1>(g_dn, cyc, chk, store_tags[2]);
    } else if (w == 2) {
      run_store<BN, HD, 0, 2>(g_nd, cyc, chk, store_tags[0]);
      run_store<BN, HD, 1, 2>(g_nd, cyc, chk, store_tags[1]);
      run_store<BN, HD, 2, 2>(g_dn, cyc, chk, store_tags[2]);
    } else {
      run_store<BN, HD, 0, 3>(g_nd, cyc, chk, store_tags[0]);
      run_store<BN, HD, 1, 3>(g_nd, cyc, chk, store_tags[1]);
      run_store<BN, HD, 2, 3>(g_dn, cyc, chk, store_tags[2]);
    }
  }
  // load matrix: rm-physical scalar x4, vt-physical u64 x4
  const char *load_tags[2] = {"rm-scalar", "vt-u64"};
  for (int w = 0; w < 4; ++w) {
    if (w == 0) {
      run_load<BN, HD, 0, 0>(cyc, chk, load_tags[0]);
      run_load<BN, HD, 1, 0>(cyc, chk, load_tags[1]);
    } else if (w == 1) {
      run_load<BN, HD, 0, 1>(cyc, chk, load_tags[0]);
      run_load<BN, HD, 1, 1>(cyc, chk, load_tags[1]);
    } else if (w == 2) {
      run_load<BN, HD, 0, 2>(cyc, chk, load_tags[0]);
      run_load<BN, HD, 1, 2>(cyc, chk, load_tags[1]);
    } else {
      run_load<BN, HD, 0, 3>(cyc, chk, load_tags[0]);
      run_load<BN, HD, 1, 3>(cyc, chk, load_tags[1]);
    }
  }
}

int main() {
  int dev = 0;
  CK(cudaSetDevice(dev));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));
  printf("device: %s  smem opt-in max: %d B\n", prop.name,
         prop.sharedMemPerBlockOptin);

  hct *g_nd = nullptr;  // [N, HD]
  hct *g_dn = nullptr;  // [HD, N]
  float *cyc = nullptr;
  int *chk = nullptr;
  CK(cudaMalloc(&g_nd, 128 * 128 * 2));
  CK(cudaMalloc(&g_dn, 128 * 128 * 2));
  CK(cudaMalloc(&cyc, 16));
  CK(cudaMalloc(&chk, 16));

  // group 1: (BN,HD) = (64,64)
  {
    std::vector<hct> h(64 * 64);
    for (int n = 0; n < 64; ++n)
      for (int d = 0; d < 64; ++d) h[n * 64 + d] = pm2_val_host(d, n);
    CK(cudaMemcpy(g_nd, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    for (int d = 0; d < 64; ++d)
      for (int n = 0; n < 64; ++n) h[d * 64 + n] = pm2_val_host(d, n);
    CK(cudaMemcpy(g_dn, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    printf("--- group (64,64) ---\n");
    run_group<64, 64>(g_nd, g_dn, cyc, chk);
  }
  // group 2: (BN,HD) = (32,128)
  {
    std::vector<hct> h(32 * 128);
    for (int n = 0; n < 32; ++n)
      for (int d = 0; d < 128; ++d) h[n * 128 + d] = pm2_val_host(d, n);
    CK(cudaMemcpy(g_nd, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    for (int d = 0; d < 128; ++d)
      for (int n = 0; n < 32; ++n) h[d * 32 + n] = pm2_val_host(d, n);
    CK(cudaMemcpy(g_dn, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    printf("--- group (32,128) ---\n");
    run_group<32, 128>(g_nd, g_dn, cyc, chk);
  }

  CK(cudaFree(g_nd));
  CK(cudaFree(g_dn));
  CK(cudaFree(cyc));
  CK(cudaFree(chk));
  printf("pm2_bank_probe done\n");
  return 0;
}