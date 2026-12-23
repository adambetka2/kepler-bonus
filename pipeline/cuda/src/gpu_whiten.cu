#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

extern "C" {
#include "gpu.h"
}

namespace {

constexpr int MAX_DEVICES = 16;
constexpr int MAX_PLAN_BITS = 28;
constexpr int LOCAL_MAX = 1024;
constexpr int FFT_THREADS = 256;
constexpr int MAD_WIN = 15001;
constexpr size_t MAX_TPL_CACHE_BYTES = (size_t)1024 << 20;
constexpr double TPL_IDLE_SECONDS = 30.0;
constexpr size_t MAX_SINGLE_TPL_BYTES = (size_t)64 << 20;
constexpr int64_t MAX_BATCH_SPEC_ELEMS = (int64_t)16 << 20;

struct DeviceFftPlan {
    bool ready = false;
    int64_t size = 0;
    int64_t half = 0;
    double *cos_table = nullptr;
    double *sin_table = nullptr;
    int32_t *reverse = nullptr;
    double *stage_cos = nullptr;
    double *stage_forward = nullptr;
    double *stage_inverse = nullptr;
};

DeviceFftPlan g_plans[MAX_DEVICES][MAX_PLAN_BITS + 1];
std::mutex g_plan_lock;
/* Every thread's cached templates on a device, and their budget: a quarter of its memory. */
std::atomic<size_t> g_tpl_bytes[MAX_DEVICES];
std::atomic<size_t> g_tpl_cap[MAX_DEVICES];

double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int log2_int64(int64_t v) {
    int b = 0;
    while (((int64_t)1 << b) < v)
        b++;
    return b;
}

const DeviceFftPlan *get_device_plan(int dev, const GpuFftTables *t) {
    if (dev < 0 || dev >= MAX_DEVICES || t->size < 512)
        return nullptr;
    int bits = log2_int64(t->size);
    if (bits > MAX_PLAN_BITS)
        return nullptr;
    std::lock_guard<std::mutex> guard(g_plan_lock);
    DeviceFftPlan &p = g_plans[dev][bits];
    if (p.ready)
        return &p;
    int64_t m = t->half;
    std::vector<int32_t> rev32((size_t)m);
    for (int64_t i = 0; i < m; i++)
        rev32[(size_t)i] = (int32_t)t->reverse[i];
    bool ok = cudaMalloc(&p.cos_table, sizeof(double) * (size_t)(m + 1)) == cudaSuccess &&
        cudaMalloc(&p.sin_table, sizeof(double) * (size_t)(m + 1)) == cudaSuccess &&
        cudaMalloc(&p.reverse, sizeof(int32_t) * (size_t)m) == cudaSuccess &&
        cudaMalloc(&p.stage_cos, sizeof(double) * (size_t)m) == cudaSuccess &&
        cudaMalloc(&p.stage_forward, sizeof(double) * (size_t)m) == cudaSuccess &&
        cudaMalloc(&p.stage_inverse, sizeof(double) * (size_t)m) == cudaSuccess &&
        cudaMemcpy(p.cos_table, t->cos_table, sizeof(double) * (size_t)(m + 1),
            cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(p.sin_table, t->sin_table, sizeof(double) * (size_t)(m + 1),
            cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(p.reverse, rev32.data(), sizeof(int32_t) * (size_t)m, cudaMemcpyHostToDevice) ==
            cudaSuccess &&
        cudaMemcpy(p.stage_cos, t->stage_cos, sizeof(double) * (size_t)m, cudaMemcpyHostToDevice) ==
            cudaSuccess &&
        cudaMemcpy(p.stage_forward, t->stage_forward, sizeof(double) * (size_t)m,
            cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(p.stage_inverse, t->stage_inverse, sizeof(double) * (size_t)m,
            cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) {
        cudaFree(p.cos_table);
        cudaFree(p.sin_table);
        cudaFree(p.reverse);
        cudaFree(p.stage_cos);
        cudaFree(p.stage_forward);
        cudaFree(p.stage_inverse);
        p = DeviceFftPlan{};
        return nullptr;
    }
    p.size = t->size;
    p.half = m;
    p.ready = true;
    return &p;
}

/* Exact IEEE-754 GPU MAD weights for all windows >= 2 and n <= GPU_MAD_MAX_N (131072). */
constexpr int SORT_LOCAL = 2048;
constexpr int SORT_THREADS = 512;
constexpr int SLIDE_THREADS = 64;
constexpr int CHUNK_A = 128;
constexpr int CHUNK_B = 256;
constexpr int CHUNK_C = 256;

struct DecSortTask {
    int32_t wave;
    int32_t m;
    int32_t p2;
    int32_t sort_off;
};

struct SlideChunk {
    int32_t m;
    int32_t win;
    int32_t i0;
    int32_t i1;
    int32_t sort_off;
    int32_t out_off;
    int32_t decimated;
};

struct InterpTask {
    int32_t out_slot;
    int32_t med_off;
    int32_t m;
};

__device__ __forceinline__ double sample_dec_abs(
    const double *x, int n, int m, int j, int *had_zero) {
    double step = (double)n / (double)(m - 1);
    double t = (j == m - 1) ? (double)n : (double)j * step;
    int k = (int)t;
    double val = k >= n - 1 ? x[n - 1]
        : t == (double)k    ? x[k]
                            : (x[k + 1] - x[k]) * (t - (double)k) + x[k];
    double av = fabs(val);
    if (!isfinite(av)) {
        atomicOr(had_zero, 1);
        av = 0.0;
    }
    return av;
}

__device__ __forceinline__ void bitonic_block_sort(
    double *s_val, int32_t *s_idx, int base, int local_n) {
    for (int k = 2; k <= local_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = (int)threadIdx.x; i < local_n; i += SORT_THREADS) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = (((base + i) & k) == 0);
                    double vi = s_val[i], vj = s_val[ixj];
                    if ((asc && vi > vj) || (!asc && vi < vj)) {
                        s_val[i] = vj;
                        s_val[ixj] = vi;
                        int32_t ti = s_idx[i];
                        s_idx[i] = s_idx[ixj];
                        s_idx[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void bitonic_small_undec_kernel(int n, const double *waves, const int32_t *wave_ids,
    double *sorted_out, int32_t *rank_out, int *had_zero) {
    __shared__ double s_val[SORT_LOCAL];
    __shared__ int32_t s_idx[SORT_LOCAL];
    int b = (int)blockIdx.x;
    const double *x = waves + (size_t)wave_ids[b] * (size_t)n;
    for (int i = (int)threadIdx.x; i < n; i += SORT_THREADS) {
        double av = fabs(x[i]);
        if (!isfinite(av)) {
            atomicOr(had_zero, 1);
            av = 0.0;
        }
        s_val[i] = av;
        s_idx[i] = i;
    }
    __syncthreads();
    bitonic_block_sort(s_val, s_idx, 0, n);
    size_t off = (size_t)b * (size_t)n;
    for (int i = (int)threadIdx.x; i < n; i += SORT_THREADS) {
        sorted_out[off + i] = s_val[i];
        rank_out[off + s_idx[i]] = i;
    }
}

__global__ void bitonic_small_dec_kernel(int n, const double *waves, const DecSortTask *tasks,
    double *sorted_out, int32_t *rank_out, int *had_zero) {
    __shared__ double s_val[SORT_LOCAL];
    __shared__ int32_t s_idx[SORT_LOCAL];
    DecSortTask t = tasks[blockIdx.x];
    const double *x = waves + (size_t)t.wave * (size_t)n;
    for (int i = (int)threadIdx.x; i < t.p2; i += SORT_THREADS) {
        if (i < t.m) {
            s_val[i] = sample_dec_abs(x, n, t.m, i, had_zero);
            s_idx[i] = i;
        } else {
            s_val[i] = INFINITY;
            s_idx[i] = -1;
        }
    }
    __syncthreads();
    bitonic_block_sort(s_val, s_idx, 0, t.p2);
    size_t off = (size_t)t.sort_off;
    for (int i = (int)threadIdx.x; i < t.m; i += SORT_THREADS) {
        sorted_out[off + i] = s_val[i];
        int32_t orig = s_idx[i];
        if (orig >= 0)
            rank_out[off + orig] = i;
    }
}

__global__ void bitonic_large_undec_init_kernel(int n, const double *waves, const int32_t *wave_ids,
    double *val_buf, int32_t *idx_buf, int *had_zero) {
    __shared__ double s_val[SORT_LOCAL];
    __shared__ int32_t s_idx[SORT_LOCAL];
    int base = (int)blockIdx.x * SORT_LOCAL;
    int b = (int)blockIdx.y;
    const double *x = waves + (size_t)wave_ids[b] * (size_t)n;
    for (int i = (int)threadIdx.x; i < SORT_LOCAL; i += SORT_THREADS) {
        int gi = base + i;
        double av = fabs(x[gi]);
        if (!isfinite(av)) {
            atomicOr(had_zero, 1);
            av = 0.0;
        }
        s_val[i] = av;
        s_idx[i] = gi;
    }
    __syncthreads();
    bitonic_block_sort(s_val, s_idx, base, SORT_LOCAL);
    size_t off = (size_t)b * (size_t)n + (size_t)base;
    for (int i = (int)threadIdx.x; i < SORT_LOCAL; i += SORT_THREADS) {
        val_buf[off + i] = s_val[i];
        idx_buf[off + i] = s_idx[i];
    }
}

__global__ void bitonic_large_dec_init_kernel(int n, int p2, const double *waves,
    const DecSortTask *tasks, double *val_buf, int32_t *idx_buf, int *had_zero) {
    __shared__ double s_val[SORT_LOCAL];
    __shared__ int32_t s_idx[SORT_LOCAL];
    int base = (int)blockIdx.x * SORT_LOCAL;
    int b = (int)blockIdx.y;
    DecSortTask t = tasks[b];
    const double *x = waves + (size_t)t.wave * (size_t)n;
    for (int i = (int)threadIdx.x; i < SORT_LOCAL; i += SORT_THREADS) {
        int gi = base + i;
        if (gi < t.m) {
            s_val[i] = sample_dec_abs(x, n, t.m, gi, had_zero);
            s_idx[i] = gi;
        } else {
            s_val[i] = INFINITY;
            s_idx[i] = -1;
        }
    }
    __syncthreads();
    bitonic_block_sort(s_val, s_idx, base, SORT_LOCAL);
    size_t off = (size_t)b * (size_t)p2 + (size_t)base;
    for (int i = (int)threadIdx.x; i < SORT_LOCAL; i += SORT_THREADS) {
        val_buf[off + i] = s_val[i];
        idx_buf[off + i] = s_idx[i];
    }
}

__global__ void bitonic_wide_step_kernel(
    int batches, int p2, int k, int j, double *val_buf, int32_t *idx_buf) {
    int half_p2 = p2 >> 1;
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batches * (size_t)half_p2;
    if (gid >= total)
        return;
    int batch = (int)(gid / (size_t)half_p2);
    int p = (int)(gid - (size_t)batch * (size_t)half_p2);
    int mask = j - 1;
    int low = p & mask;
    int a = ((p - low) << 1) + low;
    int b = a + j;
    bool asc = ((a & k) == 0);
    size_t off = (size_t)batch * (size_t)p2;
    double va = val_buf[off + a], vb = val_buf[off + b];
    if ((asc && va > vb) || (!asc && va < vb)) {
        val_buf[off + a] = vb;
        val_buf[off + b] = va;
        int32_t ia = idx_buf[off + a];
        idx_buf[off + a] = idx_buf[off + b];
        idx_buf[off + b] = ia;
    }
}

__global__ void bitonic_local_merge_kernel(int p2, int k, double *val_buf, int32_t *idx_buf) {
    __shared__ double s_val[SORT_LOCAL];
    __shared__ int32_t s_idx[SORT_LOCAL];
    int base = (int)blockIdx.x * SORT_LOCAL;
    int b = (int)blockIdx.y;
    size_t off = (size_t)b * (size_t)p2 + (size_t)base;
    for (int i = (int)threadIdx.x; i < SORT_LOCAL; i += SORT_THREADS) {
        s_val[i] = val_buf[off + i];
        s_idx[i] = idx_buf[off + i];
    }
    __syncthreads();
    for (int j = SORT_LOCAL >> 1; j > 0; j >>= 1) {
        for (int i = (int)threadIdx.x; i < SORT_LOCAL; i += SORT_THREADS) {
            int ixj = i ^ j;
            if (ixj > i) {
                bool asc = (((base + i) & k) == 0);
                double vi = s_val[i], vj = s_val[ixj];
                if ((asc && vi > vj) || (!asc && vi < vj)) {
                    s_val[i] = vj;
                    s_val[ixj] = vi;
                    int32_t ti = s_idx[i];
                    s_idx[i] = s_idx[ixj];
                    s_idx[ixj] = ti;
                }
            }
        }
        __syncthreads();
    }
    for (int i = (int)threadIdx.x; i < SORT_LOCAL; i += SORT_THREADS) {
        val_buf[off + i] = s_val[i];
        idx_buf[off + i] = s_idx[i];
    }
}

__global__ void invert_rank_uniform_kernel(
    int batches, int n, const int32_t *idx_buf, int32_t *rank_out) {
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batches * (size_t)n;
    if (gid >= total)
        return;
    int b = (int)(gid / (size_t)n);
    int i = (int)(gid - (size_t)b * (size_t)n);
    size_t off = (size_t)b * (size_t)n;
    int32_t orig = idx_buf[off + i];
    if (orig >= 0)
        rank_out[off + orig] = i;
}

__global__ void invert_rank_dec_kernel(int batches, int p2, const DecSortTask *tasks,
    const double *val_buf, const int32_t *idx_buf, double *sorted_out, int32_t *rank_out) {
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batches * (size_t)p2;
    if (gid >= total)
        return;
    int b = (int)(gid / (size_t)p2);
    int i = (int)(gid - (size_t)b * (size_t)p2);
    DecSortTask t = tasks[b];
    if (i >= t.m)
        return;
    size_t in_off = (size_t)b * (size_t)p2 + (size_t)i;
    size_t out_off = (size_t)t.sort_off;
    sorted_out[out_off + i] = val_buf[in_off];
    int32_t orig = idx_buf[in_off];
    if (orig >= 0)
        rank_out[out_off + orig] = i;
}

__device__ __forceinline__ int reflected_idx(int q, int half, int m) {
    if (q >= half)
        return q - half;
    if (m == 1)
        return 0;
    int period = 2 * m - 2;
    int idx = (half - q) % period;
    if (idx >= m)
        idx = period - idx;
    return idx;
}

__device__ __forceinline__ int next_set_32(
    const uint32_t *bits, const uint32_t *sum, int words, int swords, int x) {
    int nx = x + 1;
    int w = nx >> 5;
    if (w >= words)
        return -1;
    uint32_t m = bits[w] & (~0u << (nx & 31));
    if (m)
        return (w << 5) + (__ffs(m) - 1);
    w++;
    if (w >= words)
        return -1;
    int sw = w >> 5;
    uint32_t sm = sum[sw] & (~0u << (w & 31));
    while (!sm) {
        if (++sw >= swords)
            return -1;
        sm = sum[sw];
    }
    w = (sw << 5) + (__ffs(sm) - 1);
    return (w << 5) + (__ffs(bits[w]) - 1);
}

__device__ __forceinline__ int prev_set_32(const uint32_t *bits, const uint32_t *sum, int x) {
    if (x <= 0)
        return -1;
    int px = x - 1;
    int w = px >> 5;
    uint32_t m = bits[w] & (~0u >> (31 - (px & 31)));
    if (m)
        return (w << 5) + (31 - __clz(m));
    w--;
    if (w < 0)
        return -1;
    int sw = w >> 5;
    uint32_t sm = sum[sw] & (~0u >> (31 - (w & 31)));
    while (!sm) {
        if (--sw < 0)
            return -1;
        sm = sum[sw];
    }
    w = (sw << 5) + (31 - __clz(sm));
    return (w << 5) + (31 - __clz(bits[w]));
}

__device__ __forceinline__ void emit_mad_val(int decimated, double *sig2_out, double *med_out,
    int out_off, int i, double mv, int *had_zero) {
    double s = 1.4826 * mv;
    if (s == 0.0) {
        atomicOr(had_zero, 1);
        if (decimated)
            med_out[(size_t)out_off + i] = 0.0;
        else
            sig2_out[(size_t)out_off + i] = 0.0;
    } else if (decimated) {
        med_out[(size_t)out_off + i] = s;
    } else {
        sig2_out[(size_t)out_off + i] = 1.0 / (s * s);
    }
}

/* Subcase A: m <= half (m <= 7500), arbitrary multiplicity in int32 shared count array. */
__global__ void slide_kernel_A(const SlideChunk *chunks, const double *sorted_all,
    const int32_t *rank_all, double *sig2_out, double *med_out, int *had_zero) {
    extern __shared__ uint32_t sm[];
    SlideChunk ch = chunks[blockIdx.x];
    int m = ch.m, W = ch.win, half = W >> 1;
    int words = (m + 31) >> 5;
    int swords = (words + 31) >> 5;
    int32_t *s_cnt = reinterpret_cast<int32_t *>(sm);
    uint32_t *s_bits = sm + m;
    uint32_t *s_sum = s_bits + words;
    int32_t *s_super = reinterpret_cast<int32_t *>(s_sum + swords);

    for (int j = (int)threadIdx.x; j < m; j += SLIDE_THREADS)
        s_cnt[j] = 0;
    __syncthreads();

    const int32_t *rk = rank_all + ch.sort_off;
    const double *sv = sorted_all + ch.sort_off;
    int q_hi0 = ch.i0 + half;
    int q_lo0 = q_hi0 >= W ? q_hi0 - W + 1 : 0;
    for (int q = q_lo0 + (int)threadIdx.x; q <= q_hi0; q += SLIDE_THREADS)
        atomicAdd(&s_cnt[rk[reflected_idx(q, half, m)]], 1);
    __syncthreads();

    int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    for (int sw = warp; sw < swords; sw += SLIDE_THREADS / 32) {
        int w = (sw << 5) + lane;
        uint32_t mask = 0u;
        int wcnt = 0;
        if (w < words) {
            int base = w << 5;
            int lim = base + 32 < m ? base + 32 : m;
            for (int r = base; r < lim; r++) {
                int c = s_cnt[r];
                if (c > 0) {
                    mask |= 1u << (r - base);
                    wcnt += c;
                }
            }
            s_bits[w] = mask;
        }
        unsigned nz = __ballot_sync(0xffffffffu, mask != 0u);
        for (int d = 16; d >= 1; d >>= 1)
            wcnt += __shfl_down_sync(0xffffffffu, wcnt, d);
        if (lane == 0) {
            s_sum[sw] = nz;
            s_super[sw] = wcnt;
        }
    }
    __syncthreads();

    if (threadIdx.x != 0)
        return;

    int target = q_hi0 < W ? ((q_hi0 + 1) >> 1) : half;
    int below = 0, sw = 0;
    while (sw + 1 < swords && below + s_super[sw] <= target)
        below += s_super[sw++];
    int w = sw << 5;
    int w_end = w + 32 < words ? w + 32 : words;
    int cur = 0;
    for (; w < w_end; w++) {
        uint32_t bm = s_bits[w];
        while (bm) {
            int b = __ffs(bm) - 1;
            bm &= bm - 1;
            int r = (w << 5) + b;
            int rc = s_cnt[r];
            if (below + rc > target) {
                cur = r;
                w = w_end;
                break;
            }
            below += rc;
        }
    }
    emit_mad_val(ch.decimated, sig2_out, med_out, ch.out_off, ch.i0, sv[cur], had_zero);

    for (int i = ch.i0 + 1; i < ch.i1; i++) {
        int r_pos = i + half;
        if (r_pos >= W) {
            int y = rk[reflected_idx(r_pos - W, half, m)];
            if (--s_cnt[y] == 0) {
                int yw = y >> 5;
                uint32_t nb = s_bits[yw] & ~(1u << (y & 31));
                s_bits[yw] = nb;
                if (nb == 0u)
                    s_sum[yw >> 5] &= ~(1u << (yw & 31));
            }
            if (y < cur) {
                below--;
            } else if (y == cur && s_cnt[cur] == 0) {
                int nxt = next_set_32(s_bits, s_sum, words, swords, y);
                if (nxt >= 0) {
                    cur = nxt;
                } else {
                    cur = prev_set_32(s_bits, s_sum, y);
                    if (cur >= 0)
                        below -= s_cnt[cur];
                }
            }
        }
        int x = rk[i];
        if (s_cnt[x]++ == 0) {
            int xw = x >> 5;
            uint32_t prev = s_bits[xw];
            s_bits[xw] = prev | (1u << (x & 31));
            if (prev == 0u)
                s_sum[xw >> 5] |= 1u << (xw & 31);
        }
        if (cur < 0) {
            cur = x;
            below = 0;
        } else if (x < cur) {
            below++;
        }
        int tgt = r_pos < W ? ((r_pos + 1) >> 1) : half;
        while (tgt < below) {
            cur = prev_set_32(s_bits, s_sum, cur);
            below -= s_cnt[cur];
        }
        while (tgt >= below + s_cnt[cur]) {
            below += s_cnt[cur];
            cur = next_set_32(s_bits, s_sum, words, swords, cur);
        }
        emit_mad_val(ch.decimated, sig2_out, med_out, ch.out_off, i, sv[cur], had_zero);
    }
}

/* Subcase B: m > half && i0 >= W (interior chunks, every rank has count 0 or 1). */
__global__ void slide_kernel_B(const SlideChunk *chunks, const double *sorted_all,
    const int32_t *rank_all, double *sig2_out, double *med_out, int *had_zero) {
    extern __shared__ uint32_t sm[];
    SlideChunk ch = chunks[blockIdx.x];
    int m = ch.m, W = ch.win, half = W >> 1;
    int words = (m + 31) >> 5;
    int swords = (words + 31) >> 5;
    uint32_t *s_bits = sm;
    uint32_t *s_sum = s_bits + words;
    int32_t *s_super = reinterpret_cast<int32_t *>(s_sum + swords);

    for (int w = (int)threadIdx.x; w < words; w += SLIDE_THREADS)
        s_bits[w] = 0u;
    __syncthreads();

    const int32_t *rk = rank_all + ch.sort_off;
    const double *sv = sorted_all + ch.sort_off;
    int j_lo = ch.i0 - W + 1;
    int j_hi = ch.i0;
    for (int j = j_lo + (int)threadIdx.x; j <= j_hi; j += SLIDE_THREADS) {
        int r = rk[j];
        atomicOr(&s_bits[r >> 5], 1u << (r & 31));
    }
    __syncthreads();

    int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    for (int sw = warp; sw < swords; sw += SLIDE_THREADS / 32) {
        int w = (sw << 5) + lane;
        uint32_t mask = w < words ? s_bits[w] : 0u;
        int wcnt = __popc(mask);
        unsigned nz = __ballot_sync(0xffffffffu, mask != 0u);
        for (int d = 16; d >= 1; d >>= 1)
            wcnt += __shfl_down_sync(0xffffffffu, wcnt, d);
        if (lane == 0) {
            s_sum[sw] = nz;
            s_super[sw] = wcnt;
        }
    }
    __syncthreads();

    if (threadIdx.x != 0)
        return;

    int target = half;
    int below = 0, sw = 0;
    while (sw + 1 < swords && below + s_super[sw] <= target)
        below += s_super[sw++];
    int w = sw << 5;
    int w_end = w + 32 < words ? w + 32 : words;
    while (w + 1 < w_end) {
        int wc = __popc(s_bits[w]);
        if (below + wc > target)
            break;
        below += wc;
        w++;
    }
    uint32_t bm = s_bits[w];
    int rem = target - below;
    int cur = 0;
    while (bm) {
        int b = __ffs(bm) - 1;
        if (rem == 0) {
            cur = (w << 5) + b;
            break;
        }
        bm &= bm - 1;
        rem--;
        below++;
    }
    emit_mad_val(ch.decimated, sig2_out, med_out, ch.out_off, ch.i0, sv[cur], had_zero);

    for (int i = ch.i0 + 1; i < ch.i1; i++) {
        int y = rk[i - W];
        int yw = y >> 5;
        uint32_t nb = s_bits[yw] & ~(1u << (y & 31));
        s_bits[yw] = nb;
        if (nb == 0u)
            s_sum[yw >> 5] &= ~(1u << (yw & 31));
        if (y < cur) {
            below--;
        } else if (y == cur) {
            int nxt = next_set_32(s_bits, s_sum, words, swords, y);
            if (nxt >= 0) {
                cur = nxt;
            } else {
                cur = prev_set_32(s_bits, s_sum, y);
                if (cur >= 0)
                    below--;
            }
        }
        int x = rk[i];
        int xw = x >> 5;
        uint32_t prev = s_bits[xw];
        s_bits[xw] = prev | (1u << (x & 31));
        if (prev == 0u)
            s_sum[xw >> 5] |= 1u << (xw & 31);
        if (cur < 0) {
            cur = x;
            below = 0;
        } else if (x < cur) {
            below++;
        }
        while (target < below) {
            cur = prev_set_32(s_bits, s_sum, cur);
            below--;
        }
        while (target >= below + 1) {
            below++;
            cur = next_set_32(s_bits, s_sum, words, swords, cur);
        }
        emit_mad_val(ch.decimated, sig2_out, med_out, ch.out_off, i, sv[cur], had_zero);
    }
}

/* Subcase C: m > half && i0 < W (left-edge chunks, every rank has count in {0, 1, 2}). */
__global__ void slide_kernel_C(const SlideChunk *chunks, const double *sorted_all,
    const int32_t *rank_all, double *sig2_out, double *med_out, int *had_zero) {
    extern __shared__ uint32_t sm[];
    SlideChunk ch = chunks[blockIdx.x];
    int m = ch.m, W = ch.win, half = W >> 1;
    int words = (m + 31) >> 5;
    int swords = (words + 31) >> 5;
    uint32_t *s_bits = sm;
    uint32_t *s_dup = s_bits + words;
    uint32_t *s_sum = s_dup + words;
    int32_t *s_super = reinterpret_cast<int32_t *>(s_sum + swords);

    for (int w = (int)threadIdx.x; w < words; w += SLIDE_THREADS) {
        s_bits[w] = 0u;
        s_dup[w] = 0u;
    }
    __syncthreads();

    const int32_t *rk = rank_all + ch.sort_off;
    const double *sv = sorted_all + ch.sort_off;
    int q_hi0 = ch.i0 + half;
    int q_lo0 = q_hi0 >= W ? q_hi0 - W + 1 : 0;
    for (int q = q_lo0 + (int)threadIdx.x; q <= q_hi0; q += SLIDE_THREADS) {
        int r = rk[reflected_idx(q, half, m)];
        uint32_t bit = 1u << (r & 31);
        uint32_t old = atomicOr(&s_bits[r >> 5], bit);
        if (old & bit)
            atomicOr(&s_dup[r >> 5], bit);
    }
    __syncthreads();

    int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    for (int sw = warp; sw < swords; sw += SLIDE_THREADS / 32) {
        int w = (sw << 5) + lane;
        uint32_t mask = w < words ? s_bits[w] : 0u;
        int wcnt = __popc(mask) + (w < words ? __popc(s_dup[w]) : 0);
        unsigned nz = __ballot_sync(0xffffffffu, mask != 0u);
        for (int d = 16; d >= 1; d >>= 1)
            wcnt += __shfl_down_sync(0xffffffffu, wcnt, d);
        if (lane == 0) {
            s_sum[sw] = nz;
            s_super[sw] = wcnt;
        }
    }
    __syncthreads();

    if (threadIdx.x != 0)
        return;

    auto rcnt = [&](int r) -> int {
        uint32_t bit = 1u << (r & 31);
        int w = r >> 5;
        return ((s_bits[w] & bit) != 0u) + ((s_dup[w] & bit) != 0u);
    };

    int target = q_hi0 < W ? ((q_hi0 + 1) >> 1) : half;
    int below = 0, sw = 0;
    while (sw + 1 < swords && below + s_super[sw] <= target)
        below += s_super[sw++];
    int w = sw << 5;
    int w_end = w + 32 < words ? w + 32 : words;
    while (w + 1 < w_end) {
        int wc = __popc(s_bits[w]) + __popc(s_dup[w]);
        if (below + wc > target)
            break;
        below += wc;
        w++;
    }
    int cur = 0;
    uint32_t bm = s_bits[w];
    uint32_t dm = s_dup[w];
    while (bm) {
        int b = __ffs(bm) - 1;
        uint32_t bit = 1u << b;
        int c = 1 + ((dm & bit) != 0u);
        if (below + c > target) {
            cur = (w << 5) + b;
            break;
        }
        below += c;
        bm &= bm - 1;
    }
    emit_mad_val(ch.decimated, sig2_out, med_out, ch.out_off, ch.i0, sv[cur], had_zero);

    for (int i = ch.i0 + 1; i < ch.i1; i++) {
        int r_pos = i + half;
        if (r_pos >= W) {
            int y = rk[reflected_idx(r_pos - W, half, m)];
            int yw = y >> 5;
            uint32_t bit = 1u << (y & 31);
            bool gone = false;
            if (s_dup[yw] & bit) {
                s_dup[yw] &= ~bit;
            } else {
                uint32_t nb = s_bits[yw] & ~bit;
                s_bits[yw] = nb;
                if (nb == 0u)
                    s_sum[yw >> 5] &= ~(1u << (yw & 31));
                gone = true;
            }
            if (y < cur) {
                below--;
            } else if (y == cur && gone) {
                int nxt = next_set_32(s_bits, s_sum, words, swords, y);
                if (nxt >= 0) {
                    cur = nxt;
                } else {
                    cur = prev_set_32(s_bits, s_sum, y);
                    if (cur >= 0)
                        below -= rcnt(cur);
                }
            }
        }
        int x = rk[i];
        int xw = x >> 5;
        uint32_t xbit = 1u << (x & 31);
        uint32_t prev = s_bits[xw];
        if (prev & xbit) {
            s_dup[xw] |= xbit;
        } else {
            s_bits[xw] = prev | xbit;
            if (prev == 0u)
                s_sum[xw >> 5] |= 1u << (xw & 31);
        }
        if (cur < 0) {
            cur = x;
            below = 0;
        } else if (x < cur) {
            below++;
        }
        int tgt = r_pos < W ? ((r_pos + 1) >> 1) : half;
        while (tgt < below) {
            cur = prev_set_32(s_bits, s_sum, cur);
            below -= rcnt(cur);
        }
        while (tgt >= below + rcnt(cur)) {
            below += rcnt(cur);
            cur = next_set_32(s_bits, s_sum, words, swords, cur);
        }
        emit_mad_val(ch.decimated, sig2_out, med_out, ch.out_off, i, sv[cur], had_zero);
    }
}

__global__ void interp_inv_sq_kernel(
    int n, const InterpTask *tasks, const double *med_all, double *sig2_out, int *had_zero) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n)
        return;
    InterpTask t = tasks[blockIdx.y];
    int m = t.m;
    const double *fp = med_all + t.med_off;
    double step = (double)n / (double)(m - 1);
    double xi = (double)i;
    int j = (int)(xi / step);
    if (j >= m - 1)
        j = m - 2;
    while (j + 1 < m) {
        double xpn = (j + 1 == m - 1) ? (double)n : (double)(j + 1) * step;
        if (xpn <= xi)
            j++;
        else
            break;
    }
    while (j > 0 && (double)j * step > xi)
        j--;
    double xpj = (j == m - 1) ? (double)n : (double)j * step;
    double v;
    if (j == m - 1 || xi == xpj) {
        v = fp[j];
    } else {
        double xpn = (j + 1 == m - 1) ? (double)n : (double)(j + 1) * step;
        double slope = (fp[j + 1] - fp[j]) / (xpn - xpj);
        v = slope * (xi - xpj) + fp[j];
    }
    double *dst = sig2_out + (size_t)t.out_slot * (size_t)n;
    if (v == 0.0) {
        atomicOr(had_zero, 1);
        dst[i] = 0.0;
    } else {
        dst[i] = 1.0 / (v * v);
    }
}

/* Exact IEEE-754 radix-2 local stages (half = 1..LOCAL_N/2) in shared memory. */
template <int LOCAL_N>
__device__ void local_butterflies(
    double *s_re, double *s_im, const double *stage_cos, const double *stage_sin) {
    for (int half = 1; half < LOCAL_N; half <<= 1) {
        const double *wc = stage_cos + (half - 1);
        const double *ws = stage_sin + (half - 1);
        int mask = half - 1;
        for (int p = (int)threadIdx.x; p < LOCAL_N / 2; p += FFT_THREADS) {
            int k = p & mask;
            int a = ((p - k) << 1) + k;
            int b = a + half;
            double wr = wc[k], wi = ws[k];
            double br = s_re[b], bi = s_im[b];
            double xr = br * wr - bi * wi;
            double xi = br * wi + bi * wr;
            double ar = s_re[a], ai = s_im[a];
            s_re[b] = ar - xr;
            s_im[b] = ai - xi;
            s_re[a] = ar + xr;
            s_im[a] = ai + xi;
        }
        __syncthreads();
    }
}

enum LoadMode {
    LOAD_SIG2_AND_PROD_MULTI = 0, /* 0..U-1: sig2[u]*tr[u_lvl[u]]; U..2U-1: sig2[u] */
    LOAD_TPL_REV_PAIR = 1,        /* 0..L-1: rev(tpl); L..2L-1: rev(tpl)^2 */
    LOAD_CHI2_QUAD = 2 /* 0..B-1: wave*sig2; B..2B-1: sig2; 2B..3B-1: rev; 3B..4B-1: rev^2 */
};

template <int LOCAL_N, int MODE>
__global__ void rfft_pack_local_kernel(int m, int n, int count_a, const double *src_a,
    const double *src_b, const double *src_c, const int32_t *u_levels, const int32_t *rev,
    const double *stage_cos, const double *stage_fwd, double *zr, double *zi) {
    __shared__ double s_re[LOCAL_N];
    __shared__ double s_im[LOCAL_N];
    int chunk = (int)blockIdx.x;
    int batch = (int)blockIdx.y;
    int base = chunk * LOCAL_N;
    int half_n = n >> 1;

    for (int t = (int)threadIdx.x; t < LOCAL_N; t += FFT_THREADS) {
        int src = rev[base + t];
        double v0 = 0.0, v1 = 0.0;
        if (src < half_n) {
            int j0 = src << 1;
            int j1 = j0 + 1;
            if constexpr (MODE == LOAD_SIG2_AND_PROD_MULTI) {
                int u = batch < count_a ? batch : batch - count_a;
                const double *s = src_a + (size_t)u * n;
                if (batch < count_a) {
                    const double *tr = src_b + (size_t)u_levels[u] * n;
                    v0 = s[j0] * tr[j0];
                    v1 = s[j1] * tr[j1];
                } else {
                    v0 = s[j0];
                    v1 = s[j1];
                }
            } else if constexpr (MODE == LOAD_TPL_REV_PAIR) {
                int l = batch < count_a ? batch : batch - count_a;
                const double *tp = src_a + (size_t)l * n;
                double a0 = tp[n - 1 - j0];
                double a1 = tp[n - 1 - j1];
                if (batch < count_a) {
                    v0 = a0;
                    v1 = a1;
                } else {
                    v0 = a0 * a0;
                    v1 = a1 * a1;
                }
            } else {
                int kind = batch / count_a;
                int l = batch - kind * count_a;
                size_t off = (size_t)l * n;
                if (kind == 0) {
                    v0 = src_a[off + j0] * src_b[off + j0];
                    v1 = src_a[off + j1] * src_b[off + j1];
                } else if (kind == 1) {
                    v0 = src_b[off + j0];
                    v1 = src_b[off + j1];
                } else {
                    double a0 = src_c[off + (n - 1 - j0)];
                    double a1 = src_c[off + (n - 1 - j1)];
                    if (kind == 2) {
                        v0 = a0;
                        v1 = a1;
                    } else {
                        v0 = a0 * a0;
                        v1 = a1 * a1;
                    }
                }
            }
        }
        s_re[t] = v0;
        s_im[t] = v1;
    }
    __syncthreads();
    local_butterflies<LOCAL_N>(s_re, s_im, stage_cos, stage_fwd);
    size_t out_off = (size_t)batch * m + base;
    for (int t = (int)threadIdx.x; t < LOCAL_N; t += FFT_THREADS) {
        zr[out_off + t] = s_re[t];
        zi[out_off + t] = s_im[t];
    }
}

__global__ void fft_wide_stage_kernel(int batches, int m, int half, const double *stage_cos,
    const double *stage_sin, double *zr, double *zi) {
    int half_m = m >> 1;
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batches * half_m;
    if (gid >= total)
        return;
    int batch = (int)(gid / (size_t)half_m);
    int p = (int)(gid - (size_t)batch * half_m);
    int mask = half - 1;
    int k = p & mask;
    int a = ((p - k) << 1) + k;
    int b = a + half;
    const double *wc = stage_cos + (half - 1);
    const double *ws = stage_sin + (half - 1);
    double wr = wc[k], wi = ws[k];
    size_t off = (size_t)batch * m;
    double br = zr[off + b], bi = zi[off + b];
    double xr = br * wr - bi * wi;
    double xi = br * wi + bi * wr;
    double ar = zr[off + a], ai = zi[off + a];
    zr[off + b] = ar - xr;
    zi[off + b] = ai - xi;
    zr[off + a] = ar + xr;
    zi[off + a] = ai + xi;
}

__global__ void rfft_unpack_kernel(int batches, int m, const double *cos_table,
    const double *sin_table, const double *zr, const double *zi, double *out_re, double *out_im) {
    int bins = m + 1;
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batches * bins;
    if (gid >= total)
        return;
    int batch = (int)(gid / (size_t)bins);
    int j = (int)(gid - (size_t)batch * bins);
    size_t in_off = (size_t)batch * m;
    int idx_a = (j == m) ? 0 : j;
    int idx_b = (j == 0) ? 0 : (m - j);
    double ar = zr[in_off + idx_a], ai = zi[in_off + idx_a];
    double br = zr[in_off + idx_b], bi = -zi[in_off + idx_b];
    double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
    double orr = 0.5 * (ai - bi), oi = -0.5 * (ar - br);
    double wr = cos_table[j], wi = -sin_table[j];
    out_re[gid] = er + (wr * orr - wi * oi);
    out_im[gid] = ei + (wr * oi + wi * orr);
}

template <int LOCAL_N>
__global__ void irfft_pack_local_kernel(int m, const double *in_re, const double *in_im,
    const int32_t *rev, const double *cos_table, const double *sin_table, const double *stage_cos,
    const double *stage_inv, double *zr, double *zi) {
    __shared__ double s_re[LOCAL_N];
    __shared__ double s_im[LOCAL_N];
    int chunk = (int)blockIdx.x;
    int batch = (int)blockIdx.y;
    int base = chunk * LOCAL_N;
    int bins = m + 1;
    const double *re = in_re + (size_t)batch * bins;
    const double *im = in_im + (size_t)batch * bins;

    for (int t = (int)threadIdx.x; t < LOCAL_N; t += FFT_THREADS) {
        int k = rev[base + t];
        double ar = re[k], ai = k == 0 ? 0.0 : im[k];
        double br = re[m - k], bi = -(m - k == m ? 0.0 : im[m - k]);
        double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
        double dr = 0.5 * (ar - br), di = 0.5 * (ai - bi);
        double wr = cos_table[k], wi = sin_table[k];
        double orr = dr * wr - di * wi, oi = dr * wi + di * wr;
        s_re[t] = er - oi;
        s_im[t] = ei + orr;
    }
    __syncthreads();
    local_butterflies<LOCAL_N>(s_re, s_im, stage_cos, stage_inv);
    size_t out_off = (size_t)batch * m + base;
    for (int t = (int)threadIdx.x; t < LOCAL_N; t += FFT_THREADS) {
        zr[out_off + t] = s_re[t];
        zi[out_off + t] = s_im[t];
    }
}

__global__ void irfft_gather_kernel(int batches, int m, int n, int count, const int32_t *need,
    const double *zr, const double *zi, double *out) {
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batches * count;
    if (gid >= total)
        return;
    int batch = (int)(gid / (size_t)count);
    int j = (int)(gid - (size_t)batch * count);
    int pos = ((n - 1) >> 1) + need[j];
    size_t off = (size_t)batch * m + (pos >> 1);
    double val = (pos & 1) ? zi[off] : zr[off];
    out[gid] = val * (1.0 / (double)m);
}

__global__ void irfft_gather_chi2_kernel(int b_lvl, int level_base, int total_levels, int m, int n,
    int count, const int32_t *need, const double *zr, const double *zi, double *num_out,
    double *den_out) {
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)(2 * b_lvl) * count;
    if (gid >= total)
        return;
    int batch = (int)(gid / (size_t)count);
    int j = (int)(gid - (size_t)batch * count);
    int is_den = batch >= b_lvl ? 1 : 0;
    int l = is_den ? batch - b_lvl : batch;
    int level = level_base + l;
    double scale = ldexp(1.0, -(level + 1 < total_levels ? level + 1 : total_levels - 1));
    int pos = ((n - 1) >> 1) + need[j];
    size_t off = (size_t)batch * m + (pos >> 1);
    double val = ((pos & 1) ? zi[off] : zr[off]) * (1.0 / (double)m);
    double *dst = is_den ? den_out : num_out;
    dst[(size_t)level * count + j] = scale * val;
}

/* Accumulate levels [l_begin, l_end) in exact ascending order in registers. */
__global__ void accum_chunk_kernel(int active, int bins, int total_levels, int l_begin, int l_end,
    int chunk_u_count, int u_base, const int32_t *level_u_off, const int32_t *u_of,
    const double *prod_re, const double *prod_im, const double *sig2_re, const double *sig2_im,
    const double *const *kr_ptrs, const double *const *ki_ptrs, const double *const *sqr_ptrs,
    const double *const *sqi_ptrs, bool per_level_tpl, double *acc_re, double *acc_im) {
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t active_bins = (size_t)active * bins;
    if (gid >= active_bins)
        return;
    int k = (int)(gid / (size_t)bins);
    int b = (int)(gid - (size_t)k * bins);
    double nr = (l_begin == 0) ? 0.0 : acc_re[gid];
    double ni = (l_begin == 0) ? 0.0 : acc_im[gid];
    double dr = (l_begin == 0) ? 0.0 : acc_re[active_bins + gid];
    double di = (l_begin == 0) ? 0.0 : acc_im[active_bins + gid];
    const double *kr_k = kr_ptrs[k];
    const double *ki_k = ki_ptrs[k];
    const double *sqr_k = sqr_ptrs[k];
    const double *sqi_k = sqi_ptrs[k];
    for (int l = l_begin; l < l_end; l++) {
        int u_local = (level_u_off[l] - u_base) + u_of[l * active + k];
        size_t u_idx = (size_t)u_local * bins + b;
        size_t t_idx = per_level_tpl ? (size_t)b : (size_t)l * bins + b;
        double weight = ldexp(1.0, -(l + 1 < total_levels ? l + 1 : total_levels - 1));
        double wr = weight * kr_k[t_idx];
        double wi = weight * ki_k[t_idx];
        double pr = prod_re[u_idx], pi = prod_im[u_idx];
        nr += pr * wr - pi * wi;
        ni += pr * wi + pi * wr;
        double sr = weight * sqr_k[t_idx];
        double si = weight * sqi_k[t_idx];
        double s2r = sig2_re[u_idx], s2i = sig2_im[u_idx];
        dr += s2r * sr - s2i * si;
        di += s2r * si + s2i * sr;
    }
    acc_re[gid] = nr;
    acc_im[gid] = ni;
    acc_re[active_bins + gid] = dr;
    acc_im[active_bins + gid] = di;
}

__global__ void chi2_cmul_kernel(int b_lvl, int bins, const double *spec_re, const double *spec_im,
    double *out_re, double *out_im) {
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)(2 * b_lvl) * bins;
    if (gid >= total)
        return;
    int batch = (int)(gid / (size_t)bins);
    int b = (int)(gid - (size_t)batch * bins);
    int is_den = batch >= b_lvl ? 1 : 0;
    int l = is_den ? batch - b_lvl : batch;
    size_t a_idx = (size_t)(is_den ? b_lvl + l : l) * bins + b;
    size_t k_idx = (size_t)(is_den ? 3 * b_lvl + l : 2 * b_lvl + l) * bins + b;
    double ar = spec_re[a_idx], ai = spec_im[a_idx];
    double br = spec_re[k_idx], bi = spec_im[k_idx];
    out_re[gid] = ar * br - ai * bi;
    out_im[gid] = ar * bi + ai * br;
}

template <int MODE>
void launch_rfft_batch(const DeviceFftPlan *p, int batches, int count_a, const double *src_a,
    const double *src_b, const double *src_c, const int32_t *u_levels, double *zr, double *zi,
    double *out_re, double *out_im, cudaStream_t stream) {
    int m = (int)p->half;
    int local_n = m >= LOCAL_MAX ? LOCAL_MAX : m;
    dim3 grid((unsigned)(m / local_n), (unsigned)batches);
    if (local_n == 1024)
        rfft_pack_local_kernel<1024, MODE><<<grid, FFT_THREADS, 0, stream>>>(m, m, count_a, src_a,
            src_b, src_c, u_levels, p->reverse, p->stage_cos, p->stage_forward, zr, zi);
    else if (local_n == 512)
        rfft_pack_local_kernel<512, MODE><<<grid, FFT_THREADS, 0, stream>>>(m, m, count_a, src_a,
            src_b, src_c, u_levels, p->reverse, p->stage_cos, p->stage_forward, zr, zi);
    else
        rfft_pack_local_kernel<256, MODE><<<grid, FFT_THREADS, 0, stream>>>(m, m, count_a, src_a,
            src_b, src_c, u_levels, p->reverse, p->stage_cos, p->stage_forward, zr, zi);

    int half_m = m >> 1;
    unsigned wide_blocks = (unsigned)(((size_t)batches * half_m + FFT_THREADS - 1) / FFT_THREADS);
    for (int half = local_n; half < m; half <<= 1)
        fft_wide_stage_kernel<<<wide_blocks, FFT_THREADS, 0, stream>>>(
            batches, m, half, p->stage_cos, p->stage_forward, zr, zi);

    unsigned unpack_blocks =
        (unsigned)(((size_t)batches * (m + 1) + FFT_THREADS - 1) / FFT_THREADS);
    rfft_unpack_kernel<<<unpack_blocks, FFT_THREADS, 0, stream>>>(
        batches, m, p->cos_table, p->sin_table, zr, zi, out_re, out_im);
}

void launch_irfft_batch(const DeviceFftPlan *p, int batches, const double *in_re,
    const double *in_im, double *zr, double *zi, cudaStream_t stream) {
    int m = (int)p->half;
    int local_n = m >= LOCAL_MAX ? LOCAL_MAX : m;
    dim3 grid((unsigned)(m / local_n), (unsigned)batches);
    if (local_n == 1024)
        irfft_pack_local_kernel<1024><<<grid, FFT_THREADS, 0, stream>>>(m, in_re, in_im, p->reverse,
            p->cos_table, p->sin_table, p->stage_cos, p->stage_inverse, zr, zi);
    else if (local_n == 512)
        irfft_pack_local_kernel<512><<<grid, FFT_THREADS, 0, stream>>>(m, in_re, in_im, p->reverse,
            p->cos_table, p->sin_table, p->stage_cos, p->stage_inverse, zr, zi);
    else
        irfft_pack_local_kernel<256><<<grid, FFT_THREADS, 0, stream>>>(m, in_re, in_im, p->reverse,
            p->cos_table, p->sin_table, p->stage_cos, p->stage_inverse, zr, zi);

    int half_m = m >> 1;
    unsigned wide_blocks = (unsigned)(((size_t)batches * half_m + FFT_THREADS - 1) / FFT_THREADS);
    for (int half = local_n; half < m; half <<= 1)
        fft_wide_stage_kernel<<<wide_blocks, FFT_THREADS, 0, stream>>>(
            batches, m, half, p->stage_cos, p->stage_inverse, zr, zi);
}

struct CachedTpl {
    uint64_t id = 0;
    uint64_t stamp = 0;
    double used = 0.0;
    size_t bytes = 0;
    double *re = nullptr;
    double *im = nullptr;
    double *sq_re = nullptr;
    double *sq_im = nullptr;
};

struct WhitenGpuState {
    int dev = -1;
    cudaStream_t stream = nullptr;
    char *d_buf = nullptr;
    size_t d_cap = 0;
    char *h_pin = nullptr;
    size_t h_cap = 0;
    char *d_mad_buf = nullptr;
    size_t d_mad_cap = 0;
    char *h_mad_pin = nullptr;
    size_t h_mad_cap = 0;
    std::vector<CachedTpl> tpl_cache;
    size_t tpl_bytes = 0;
    uint64_t tpl_clock = 0;
    /* The running job's templates: never evicted while its kernels may read them. */
    const uint64_t *pinned_ids = nullptr;
    int64_t pinned_count = 0;

    ~WhitenGpuState() {
        if (dev >= 0) {
            cudaSetDevice(dev);
            for (auto &e : tpl_cache) {
                cudaFree(e.re);
                g_tpl_bytes[dev] -= e.bytes;
            }
            if (d_buf)
                cudaFree(d_buf);
            if (h_pin)
                cudaFreeHost(h_pin);
            if (d_mad_buf)
                cudaFree(d_mad_buf);
            if (h_mad_pin)
                cudaFreeHost(h_mad_pin);
            if (stream)
                cudaStreamDestroy(stream);
        }
    }

    bool init(int device) {
        if (dev == device && stream)
            return true;
        dev = device;
        cudaSetDevice(dev);
        if (!stream && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            return false;
        size_t free_mem = 0, total_mem = 0;
        if (g_tpl_cap[dev].load() == 0 && cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess)
            g_tpl_cap[dev].store(total_mem / 4);
        return true;
    }

    bool ensure_device(size_t need) {
        if (d_cap >= need)
            return true;
        if (d_buf)
            cudaFree(d_buf);
        d_buf = nullptr;
        d_cap = 0;
        size_t alloc = need + (need >> 3) + 4096;
        if (cudaMalloc(&d_buf, alloc) != cudaSuccess) {
            (void)cudaGetLastError();
            evict_to(0, nullptr, 0);
            if (cudaMalloc(&d_buf, alloc) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        d_cap = alloc;
        return true;
    }

    bool ensure_pinned(size_t need) {
        if (h_cap >= need)
            return true;
        if (h_pin)
            cudaFreeHost(h_pin);
        h_pin = nullptr;
        h_cap = 0;
        size_t alloc = need + (need >> 3) + 4096;
        if (cudaMallocHost(&h_pin, alloc) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        h_cap = alloc;
        return true;
    }

    bool ensure_mad_device(size_t need) {
        if (d_mad_cap >= need)
            return true;
        if (d_mad_buf)
            cudaFree(d_mad_buf);
        d_mad_buf = nullptr;
        d_mad_cap = 0;
        size_t alloc = need + (need >> 3) + 4096;
        if (cudaMalloc(&d_mad_buf, alloc) != cudaSuccess) {
            (void)cudaGetLastError();
            evict_to(0, nullptr, 0);
            if (cudaMalloc(&d_mad_buf, alloc) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        d_mad_cap = alloc;
        return true;
    }

    bool ensure_mad_pinned(size_t need) {
        if (h_mad_cap >= need)
            return true;
        if (h_mad_pin)
            cudaFreeHost(h_mad_pin);
        h_mad_pin = nullptr;
        h_mad_cap = 0;
        size_t alloc = need + (need >> 3) + 4096;
        if (cudaMallocHost(&h_mad_pin, alloc) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        h_mad_cap = alloc;
        return true;
    }

    CachedTpl *find_tpl(uint64_t id) {
        for (auto &e : tpl_cache)
            if (e.id == id) {
                e.stamp = ++tpl_clock;
                e.used = seconds_now();
                return &e;
            }
        return nullptr;
    }

    bool kept(uint64_t id, const uint64_t *keep_ids, int64_t keep_count) const {
        for (int64_t k = 0; k < keep_count; k++)
            if (keep_ids[k] == id)
                return true;
        for (int64_t k = 0; k < pinned_count; k++)
            if (pinned_ids[k] == id)
                return true;
        return false;
    }

    void drop(int i) {
        cudaFree(tpl_cache[i].re);
        tpl_bytes -= tpl_cache[i].bytes;
        g_tpl_bytes[dev] -= tpl_cache[i].bytes;
        tpl_cache.erase(tpl_cache.begin() + i);
    }

    int oldest(const uint64_t *keep_ids, int64_t keep_count) const {
        int victim = -1;
        for (int i = 0; i < (int)tpl_cache.size(); i++)
            if (!kept(tpl_cache[i].id, keep_ids, keep_count) &&
                (victim < 0 || tpl_cache[i].stamp < tpl_cache[victim].stamp))
                victim = i;
        return victim;
    }

    void evict_to(size_t target, const uint64_t *keep_ids, int64_t keep_count) {
        while (tpl_bytes > target) {
            int victim = oldest(keep_ids, keep_count);
            if (victim < 0)
                break;
            drop(victim);
        }
    }

    /* A finished case's templates are never asked for again: free those left idle. */
    void drop_idle(const uint64_t *keep_ids, int64_t keep_count) {
        double now = seconds_now();
        for (int i = (int)tpl_cache.size() - 1; i >= 0; i--)
            if (now - tpl_cache[i].used > TPL_IDLE_SECONDS &&
                !kept(tpl_cache[i].id, keep_ids, keep_count))
                drop(i);
    }

    void drop_ids(const uint64_t *ids, int64_t count) {
        for (int64_t k = 0; k < count; k++)
            for (int i = 0; i < (int)tpl_cache.size(); i++)
                if (tpl_cache[i].id == ids[k]) {
                    drop(i);
                    break;
                }
    }

    CachedTpl *insert_tpl_slot(
        uint64_t id, size_t one_part_elems, const uint64_t *keep_ids, int64_t keep_count) {
        size_t bytes = 4 * one_part_elems * sizeof(double);
        if (bytes > MAX_SINGLE_TPL_BYTES)
            return nullptr;
        drop_idle(keep_ids, keep_count);
        size_t cap = g_tpl_cap[dev].load();
        while (cap && g_tpl_bytes[dev].load() + bytes > cap) {
            int victim = oldest(keep_ids, keep_count);
            if (victim < 0)
                return nullptr;
            drop(victim);
        }
        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess &&
            free_mem < bytes + ((size_t)2048 << 20)) {
            evict_to(0, keep_ids, keep_count);
            if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess &&
                free_mem < bytes + ((size_t)1024 << 20))
                return nullptr;
        }
        if (tpl_bytes + bytes > MAX_TPL_CACHE_BYTES)
            evict_to(MAX_TPL_CACHE_BYTES > bytes ? MAX_TPL_CACHE_BYTES - bytes : 0, keep_ids,
                keep_count);
        double *mem = nullptr;
        if (cudaMalloc(&mem, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            evict_to(0, keep_ids, keep_count);
            if (cudaMalloc(&mem, bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return nullptr;
            }
        }
        CachedTpl e;
        e.id = id;
        e.stamp = ++tpl_clock;
        e.used = seconds_now();
        e.bytes = bytes;
        e.re = mem;
        e.im = mem + one_part_elems;
        e.sq_re = mem + 2 * one_part_elems;
        e.sq_im = mem + 3 * one_part_elems;
        tpl_bytes += bytes;
        g_tpl_bytes[dev] += bytes;
        tpl_cache.push_back(e);
        return &tpl_cache.back();
    }
};

thread_local WhitenGpuState t_state;

struct PinTemplates {
    WhitenGpuState &state;
    PinTemplates(WhitenGpuState &s, const uint64_t *ids, int64_t count) : state(s) {
        s.pinned_ids = ids;
        s.pinned_count = count;
    }
    ~PinTemplates() {
        state.pinned_ids = nullptr;
        state.pinned_count = 0;
    }
};

size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

struct ArenaCursor {
    char *base;
    size_t offset;
    template <typename T> T *take(size_t count) {
        offset = align256(offset);
        T *p = reinterpret_cast<T *>(base + offset);
        offset += sizeof(T) * (count ? count : 1);
        return p;
    }
};

bool run_gpu_mad_batch(WhitenGpuState &state, int n, int n_waves, int total_u,
    const int32_t *wave_idx, const int64_t *windows, const double *d_waves, double *d_sig2,
    int *d_had_zero, cudaStream_t st) {
    if (total_u <= 0)
        return true;
    if (n < 256 || n > GPU_MAD_MAX_N)
        return false;

    std::vector<int32_t> wave_slot((size_t)n_waves, -1);
    std::vector<int32_t> undec_waves;
    undec_waves.reserve((size_t)n_waves);
    std::vector<DecSortTask> dec_small;
    std::vector<DecSortTask> dec_large[6]; /* p2 = 4096, 8192, 16384, 32768, 65536, 131072 */
    std::vector<InterpTask> interp_tasks;
    std::vector<SlideChunk> chunks_a, chunks_b, chunks_c;

    int32_t total_sort = 0;
    int32_t total_med = 0;
    int max_m_a = 0, max_m_b = 0, max_m_c = 0;

    /* Pass 1: discover undecimated waves so they sit contiguously at sort_off = 0..K*n-1. */
    for (int u = 0; u < total_u; u++) {
        if (windows[u] < 2)
            return false;
        if (windows[u] < MAD_WIN) {
            int w = wave_idx[u];
            if (wave_slot[w] < 0) {
                wave_slot[w] = (int32_t)undec_waves.size();
                undec_waves.push_back(w);
            }
        }
    }
    int K = (int)undec_waves.size();
    total_sort = K * n;

    /* Pass 2: plan decimated sorts + all sliding chunks + interp tasks. */
    for (int u = 0; u < total_u; u++) {
        int64_t win = windows[u];
        int32_t m = n;
        int32_t W = (int32_t)win;
        int32_t sort_off = 0;
        int32_t out_off = u * n;
        int32_t decimated = 0;
        if (win < MAD_WIN) {
            sort_off = wave_slot[wave_idx[u]] * n;
        } else {
            double dx = (double)win / (double)MAD_WIN;
            m = (int32_t)((double)n / dx);
            if (m < 2 || m > n)
                return false;
            W = MAD_WIN;
            decimated = 1;
            int32_t p2 = 2;
            while (p2 < m)
                p2 <<= 1;
            sort_off = total_sort;
            total_sort += m;
            out_off = total_med;
            total_med += m;
            DecSortTask dt{wave_idx[u], m, p2, sort_off};
            if (p2 <= SORT_LOCAL) {
                dec_small.push_back(dt);
            } else {
                int b = 0;
                while ((SORT_LOCAL << (b + 1)) < p2)
                    b++;
                if (b < 0 || b >= 6)
                    return false;
                dec_large[b].push_back(dt);
            }
            interp_tasks.push_back(InterpTask{u, out_off, m});
        }

        int half = W >> 1;
        if (m <= half) {
            if (m > max_m_a)
                max_m_a = m;
            for (int i0 = 0; i0 < m; i0 += CHUNK_A) {
                int i1 = i0 + CHUNK_A < m ? i0 + CHUNK_A : m;
                chunks_a.push_back(SlideChunk{m, W, i0, i1, sort_off, out_off, decimated});
            }
        } else {
            int edge_end = W < m ? W : m;
            if (edge_end > 0) {
                if (m > max_m_c)
                    max_m_c = m;
                for (int i0 = 0; i0 < edge_end; i0 += CHUNK_C) {
                    int i1 = i0 + CHUNK_C < edge_end ? i0 + CHUNK_C : edge_end;
                    chunks_c.push_back(SlideChunk{m, W, i0, i1, sort_off, out_off, decimated});
                }
            }
            if (m > W) {
                if (m > max_m_b)
                    max_m_b = m;
                for (int i0 = W; i0 < m; i0 += CHUNK_B) {
                    int i1 = i0 + CHUNK_B < m ? i0 + CHUNK_B : m;
                    chunks_b.push_back(SlideChunk{m, W, i0, i1, sort_off, out_off, decimated});
                }
            }
        }
    }

    size_t max_tmp_elems = (K > 0 && n > SORT_LOCAL) ? (size_t)K * (size_t)n : 1;
    size_t total_dec_large = 0;
    for (int b = 0; b < 6; b++) {
        size_t cnt = dec_large[b].size();
        total_dec_large += cnt;
        size_t elems = cnt * (size_t)(SORT_LOCAL << (b + 1));
        if (elems > max_tmp_elems)
            max_tmp_elems = elems;
    }

    size_t n_small = dec_small.size();
    size_t n_interp = interp_tasks.size();
    size_t n_a = chunks_a.size(), n_b = chunks_b.size(), n_c = chunks_c.size();

    size_t d_need = align256(sizeof(double) * (size_t)(total_sort > 0 ? total_sort : 1)) +
        align256(sizeof(int32_t) * (size_t)(total_sort > 0 ? total_sort : 1)) +
        align256(sizeof(double) * (size_t)(total_med > 0 ? total_med : 1)) +
        align256(sizeof(double) * max_tmp_elems) + align256(sizeof(int32_t) * max_tmp_elems) +
        align256(sizeof(int32_t) * (size_t)(K > 0 ? K : 1)) +
        align256(sizeof(DecSortTask) * (n_small > 0 ? n_small : 1)) +
        align256(sizeof(DecSortTask) * (total_dec_large > 0 ? total_dec_large : 1)) +
        align256(sizeof(InterpTask) * (n_interp > 0 ? n_interp : 1)) +
        align256(sizeof(SlideChunk) * (n_a > 0 ? n_a : 1)) +
        align256(sizeof(SlideChunk) * (n_b > 0 ? n_b : 1)) +
        align256(sizeof(SlideChunk) * (n_c > 0 ? n_c : 1)) + 8192;

    size_t h_need = align256(sizeof(int32_t) * (size_t)(K > 0 ? K : 1)) +
        align256(sizeof(DecSortTask) * (n_small > 0 ? n_small : 1)) +
        align256(sizeof(DecSortTask) * (total_dec_large > 0 ? total_dec_large : 1)) +
        align256(sizeof(InterpTask) * (n_interp > 0 ? n_interp : 1)) +
        align256(sizeof(SlideChunk) * (n_a > 0 ? n_a : 1)) +
        align256(sizeof(SlideChunk) * (n_b > 0 ? n_b : 1)) +
        align256(sizeof(SlideChunk) * (n_c > 0 ? n_c : 1)) + 4096;

    if (!state.ensure_mad_device(d_need) || !state.ensure_mad_pinned(h_need))
        return false;

    ArenaCursor dc{state.d_mad_buf, 0};
    double *d_sorted = dc.take<double>((size_t)(total_sort > 0 ? total_sort : 1));
    int32_t *d_rank = dc.take<int32_t>((size_t)(total_sort > 0 ? total_sort : 1));
    double *d_med = dc.take<double>((size_t)(total_med > 0 ? total_med : 1));
    double *d_tmp_val = dc.take<double>(max_tmp_elems);
    int32_t *d_tmp_idx = dc.take<int32_t>(max_tmp_elems);
    int32_t *d_undec_w = dc.take<int32_t>((size_t)(K > 0 ? K : 1));
    DecSortTask *d_dec_small = dc.take<DecSortTask>(n_small > 0 ? n_small : 1);
    DecSortTask *d_dec_large = dc.take<DecSortTask>(total_dec_large > 0 ? total_dec_large : 1);
    InterpTask *d_interp = dc.take<InterpTask>(n_interp > 0 ? n_interp : 1);
    SlideChunk *d_ca = dc.take<SlideChunk>(n_a > 0 ? n_a : 1);
    SlideChunk *d_cb = dc.take<SlideChunk>(n_b > 0 ? n_b : 1);
    SlideChunk *d_cc = dc.take<SlideChunk>(n_c > 0 ? n_c : 1);

    ArenaCursor hc{state.h_mad_pin, 0};
    int32_t *h_undec_w = hc.take<int32_t>((size_t)(K > 0 ? K : 1));
    DecSortTask *h_dec_small = hc.take<DecSortTask>(n_small > 0 ? n_small : 1);
    DecSortTask *h_dec_large = hc.take<DecSortTask>(total_dec_large > 0 ? total_dec_large : 1);
    InterpTask *h_interp = hc.take<InterpTask>(n_interp > 0 ? n_interp : 1);
    SlideChunk *h_ca = hc.take<SlideChunk>(n_a > 0 ? n_a : 1);
    SlideChunk *h_cb = hc.take<SlideChunk>(n_b > 0 ? n_b : 1);
    SlideChunk *h_cc = hc.take<SlideChunk>(n_c > 0 ? n_c : 1);

    if (K > 0) {
        memcpy(h_undec_w, undec_waves.data(), sizeof(int32_t) * (size_t)K);
        cudaMemcpyAsync(
            d_undec_w, h_undec_w, sizeof(int32_t) * (size_t)K, cudaMemcpyHostToDevice, st);
        if (n <= SORT_LOCAL) {
            bitonic_small_undec_kernel<<<(unsigned)K, SORT_THREADS, 0, st>>>(
                n, d_waves, d_undec_w, d_sorted, d_rank, d_had_zero);
        } else {
            dim3 grid((unsigned)(n / SORT_LOCAL), (unsigned)K);
            bitonic_large_undec_init_kernel<<<grid, SORT_THREADS, 0, st>>>(
                n, d_waves, d_undec_w, d_sorted, d_tmp_idx, d_had_zero);
            unsigned wide_blocks =
                (unsigned)(((size_t)K * (size_t)(n >> 1) + FFT_THREADS - 1) / FFT_THREADS);
            for (int k = SORT_LOCAL << 1; k <= n; k <<= 1) {
                for (int j = k >> 1; j >= SORT_LOCAL; j >>= 1)
                    bitonic_wide_step_kernel<<<wide_blocks, FFT_THREADS, 0, st>>>(
                        K, n, k, j, d_sorted, d_tmp_idx);
                bitonic_local_merge_kernel<<<grid, SORT_THREADS, 0, st>>>(
                    n, k, d_sorted, d_tmp_idx);
            }
            unsigned inv_blocks =
                (unsigned)(((size_t)K * (size_t)n + FFT_THREADS - 1) / FFT_THREADS);
            invert_rank_uniform_kernel<<<inv_blocks, FFT_THREADS, 0, st>>>(K, n, d_tmp_idx, d_rank);
        }
    }

    if (n_small > 0) {
        memcpy(h_dec_small, dec_small.data(), sizeof(DecSortTask) * n_small);
        cudaMemcpyAsync(
            d_dec_small, h_dec_small, sizeof(DecSortTask) * n_small, cudaMemcpyHostToDevice, st);
        bitonic_small_dec_kernel<<<(unsigned)n_small, SORT_THREADS, 0, st>>>(
            n, d_waves, d_dec_small, d_sorted, d_rank, d_had_zero);
    }

    if (total_dec_large > 0) {
        size_t off = 0;
        for (int b = 0; b < 6; b++) {
            size_t cnt = dec_large[b].size();
            if (cnt == 0)
                continue;
            memcpy(h_dec_large + off, dec_large[b].data(), sizeof(DecSortTask) * cnt);
            off += cnt;
        }
        cudaMemcpyAsync(d_dec_large, h_dec_large, sizeof(DecSortTask) * total_dec_large,
            cudaMemcpyHostToDevice, st);
        off = 0;
        for (int b = 0; b < 6; b++) {
            int cnt = (int)dec_large[b].size();
            if (cnt == 0)
                continue;
            int p2 = SORT_LOCAL << (b + 1);
            const DecSortTask *d_bt = d_dec_large + off;
            dim3 grid((unsigned)(p2 / SORT_LOCAL), (unsigned)cnt);
            bitonic_large_dec_init_kernel<<<grid, SORT_THREADS, 0, st>>>(
                n, p2, d_waves, d_bt, d_tmp_val, d_tmp_idx, d_had_zero);
            unsigned wide_blocks =
                (unsigned)(((size_t)cnt * (size_t)(p2 >> 1) + FFT_THREADS - 1) / FFT_THREADS);
            for (int k = SORT_LOCAL << 1; k <= p2; k <<= 1) {
                for (int j = k >> 1; j >= SORT_LOCAL; j >>= 1)
                    bitonic_wide_step_kernel<<<wide_blocks, FFT_THREADS, 0, st>>>(
                        cnt, p2, k, j, d_tmp_val, d_tmp_idx);
                bitonic_local_merge_kernel<<<grid, SORT_THREADS, 0, st>>>(
                    p2, k, d_tmp_val, d_tmp_idx);
            }
            unsigned inv_blocks =
                (unsigned)(((size_t)cnt * (size_t)p2 + FFT_THREADS - 1) / FFT_THREADS);
            invert_rank_dec_kernel<<<inv_blocks, FFT_THREADS, 0, st>>>(
                cnt, p2, d_bt, d_tmp_val, d_tmp_idx, d_sorted, d_rank);
            off += (size_t)cnt;
        }
    }

    if (n_a > 0) {
        memcpy(h_ca, chunks_a.data(), sizeof(SlideChunk) * n_a);
        cudaMemcpyAsync(d_ca, h_ca, sizeof(SlideChunk) * n_a, cudaMemcpyHostToDevice, st);
        size_t words = (size_t)((max_m_a + 31) >> 5);
        size_t swords = (words + 31) >> 5;
        size_t smem = sizeof(uint32_t) * ((size_t)max_m_a + words + 2 * swords);
        slide_kernel_A<<<(unsigned)n_a, SLIDE_THREADS, smem, st>>>(
            d_ca, d_sorted, d_rank, d_sig2, d_med, d_had_zero);
    }
    if (n_b > 0) {
        memcpy(h_cb, chunks_b.data(), sizeof(SlideChunk) * n_b);
        cudaMemcpyAsync(d_cb, h_cb, sizeof(SlideChunk) * n_b, cudaMemcpyHostToDevice, st);
        size_t words = (size_t)((max_m_b + 31) >> 5);
        size_t swords = (words + 31) >> 5;
        size_t smem = sizeof(uint32_t) * (words + 2 * swords);
        slide_kernel_B<<<(unsigned)n_b, SLIDE_THREADS, smem, st>>>(
            d_cb, d_sorted, d_rank, d_sig2, d_med, d_had_zero);
    }
    if (n_c > 0) {
        memcpy(h_cc, chunks_c.data(), sizeof(SlideChunk) * n_c);
        cudaMemcpyAsync(d_cc, h_cc, sizeof(SlideChunk) * n_c, cudaMemcpyHostToDevice, st);
        size_t words = (size_t)((max_m_c + 31) >> 5);
        size_t swords = (words + 31) >> 5;
        size_t smem = sizeof(uint32_t) * (2 * words + 2 * swords);
        slide_kernel_C<<<(unsigned)n_c, SLIDE_THREADS, smem, st>>>(
            d_cc, d_sorted, d_rank, d_sig2, d_med, d_had_zero);
    }

    if (n_interp > 0) {
        memcpy(h_interp, interp_tasks.data(), sizeof(InterpTask) * n_interp);
        cudaMemcpyAsync(
            d_interp, h_interp, sizeof(InterpTask) * n_interp, cudaMemcpyHostToDevice, st);
        dim3 grid((unsigned)((n + FFT_THREADS - 1) / FFT_THREADS), (unsigned)n_interp);
        interp_inv_sq_kernel<<<grid, FFT_THREADS, 0, st>>>(n, d_interp, d_med, d_sig2, d_had_zero);
    }
    return true;
}

} // namespace

extern "C" bool gpu_template_spectra(const GpuFftTables *tables, uint64_t tpl_id, int64_t levels,
    int64_t n, const double *transform, double *re, double *im, double *sq_re, double *sq_im) {
    if (!gpu_available() || n < 256 || levels <= 0)
        return false;
    int dev = gpu_select_device();
    if (!t_state.init(dev))
        return false;
    PinTemplates pin(t_state, &tpl_id, tpl_id ? 1 : 0);
    const DeviceFftPlan *plan = get_device_plan(dev, tables);
    if (!plan)
        return false;

    int batches = (int)(2 * levels);
    size_t bins = (size_t)(n + 1);
    size_t part = (size_t)levels * bins;
    size_t d_need = align256(sizeof(double) * (size_t)(levels * n)) +
        2 * align256(sizeof(double) * (size_t)batches * (size_t)n) +
        2 * align256(sizeof(double) * (size_t)batches * bins) + 4096;
    size_t h_need = align256(sizeof(double) * (size_t)(levels * n)) +
        4 * align256(sizeof(double) * part) + 4096;
    if (!t_state.ensure_device(d_need) || !t_state.ensure_pinned(h_need))
        return false;

    ArenaCursor dc{t_state.d_buf, 0};
    double *d_tr = dc.take<double>((size_t)(levels * n));
    double *d_zr = dc.take<double>((size_t)batches * (size_t)n);
    double *d_zi = dc.take<double>((size_t)batches * (size_t)n);
    double *d_re = dc.take<double>((size_t)batches * bins);
    double *d_im = dc.take<double>((size_t)batches * bins);

    ArenaCursor hc{t_state.h_pin, 0};
    double *h_tr = hc.take<double>((size_t)(levels * n));
    double *h_re = hc.take<double>(part);
    double *h_im = hc.take<double>(part);
    double *h_sq_re = hc.take<double>(part);
    double *h_sq_im = hc.take<double>(part);
    memcpy(h_tr, transform, sizeof(double) * (size_t)(levels * n));

    cudaStream_t st = t_state.stream;
    cudaMemcpyAsync(d_tr, h_tr, sizeof(double) * (size_t)(levels * n), cudaMemcpyHostToDevice, st);
    launch_rfft_batch<LOAD_TPL_REV_PAIR>(
        plan, batches, (int)levels, d_tr, nullptr, nullptr, nullptr, d_zr, d_zi, d_re, d_im, st);

    CachedTpl *slot = tpl_id ? t_state.find_tpl(tpl_id) : nullptr;
    bool fresh = tpl_id && !slot;
    if (fresh)
        slot = t_state.insert_tpl_slot(tpl_id, part, &tpl_id, 1);
    if (slot) {
        cudaMemcpyAsync(slot->re, d_re, sizeof(double) * part, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(slot->im, d_im, sizeof(double) * part, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(
            slot->sq_re, d_re + part, sizeof(double) * part, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(
            slot->sq_im, d_im + part, sizeof(double) * part, cudaMemcpyDeviceToDevice, st);
    }

    cudaMemcpyAsync(h_re, d_re, sizeof(double) * part, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_im, d_im, sizeof(double) * part, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_sq_re, d_re + part, sizeof(double) * part, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_sq_im, d_im + part, sizeof(double) * part, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        if (fresh && slot)
            t_state.drop_ids(&tpl_id, 1);
        return false;
    }
    memcpy(re, h_re, sizeof(double) * part);
    memcpy(im, h_im, sizeof(double) * part);
    memcpy(sq_re, h_sq_re, sizeof(double) * part);
    memcpy(sq_im, h_sq_im, sizeof(double) * part);
    return true;
}

namespace {

bool whiten_segment(const GpuWhitenJob *job, double *num_out, double *den_out, bool allow_cache,
    std::vector<uint64_t> &inserted, bool &cache_full) {
    int dev = gpu_select_device();
    if (!t_state.init(dev))
        return false;
    PinTemplates pin(t_state, job->tpl_ids, job->active);
    const DeviceFftPlan *plan = get_device_plan(dev, job->tables);
    if (!plan)
        return false;

    int64_t n = job->n, bins = n + 1, levels = job->levels, active = job->active;
    int64_t count = job->count, total_u = job->total_unique;
    size_t part = (size_t)levels * (size_t)bins;
    bool cache_tpls = allow_cache && (4 * part * sizeof(double)) <= MAX_SINGLE_TPL_BYTES &&
        (size_t)active * 4 * part * sizeof(double) <= MAX_TPL_CACHE_BYTES;

    /* Partition levels into multi-level chunks whose RFFT batch fits in MAX_BATCH_SPEC_ELEMS. */
    struct Chunk {
        int l_begin, l_end;
        int u_begin, u_count;
    };
    Chunk chunks[32];
    int n_chunks = 0;
    int64_t max_chunk_u = 0;
    if (cache_tpls) {
        int64_t u_budget = MAX_BATCH_SPEC_ELEMS / (2 * bins);
        if (u_budget < 1)
            u_budget = 1;
        int l = 0;
        while (l < (int)levels) {
            int lb = l;
            int ub = (int)job->level_u_offset[l];
            int uc = (int)(job->level_u_offset[l + 1] - ub);
            l++;
            while (l < (int)levels &&
                uc + (int)(job->level_u_offset[l + 1] - job->level_u_offset[l]) <= u_budget) {
                uc += (int)(job->level_u_offset[l + 1] - job->level_u_offset[l]);
                l++;
            }
            chunks[n_chunks++] = Chunk{lb, l, ub, uc};
            if (uc > max_chunk_u)
                max_chunk_u = uc;
        }
    } else {
        for (int l = 0; l < (int)levels; l++) {
            int ub = (int)job->level_u_offset[l];
            int uc = (int)(job->level_u_offset[l + 1] - ub);
            chunks[n_chunks++] = Chunk{l, l + 1, ub, uc};
            if (uc > max_chunk_u)
                max_chunk_u = uc;
        }
    }

    int64_t max_batches = 2 * (max_chunk_u > active ? max_chunk_u : active);

    size_t d_need = align256(sizeof(double) * (size_t)(levels * n)) +
        align256(sizeof(double) * (size_t)(total_u * n)) +
        align256(sizeof(int32_t) * (size_t)count) +
        align256(sizeof(int32_t) * (size_t)(levels + 1)) +
        align256(sizeof(int32_t) * (size_t)(levels * active)) +
        align256(sizeof(int32_t) * (size_t)total_u) + align256(sizeof(int)) +
        4 * align256(sizeof(const double *) * (size_t)active) +
        2 * align256(sizeof(double) * (size_t)(2 * active * bins)) +
        2 * align256(sizeof(double) * (size_t)(max_batches * n)) +
        2 * align256(sizeof(double) * (size_t)(2 * max_chunk_u * bins)) +
        align256(sizeof(double) * (size_t)(2 * active * count)) + 8192;
    if (!cache_tpls)
        d_need += 4 * align256(sizeof(double) * (size_t)(active * bins));

    size_t h_need = align256(sizeof(double) * (size_t)(levels * n)) +
        align256(sizeof(int32_t) * (size_t)count) +
        align256(sizeof(int32_t) * (size_t)(levels + 1)) +
        align256(sizeof(int32_t) * (size_t)(levels * active)) +
        align256(sizeof(int32_t) * (size_t)total_u) +
        4 * align256(sizeof(const double *) * (size_t)active) +
        align256(sizeof(double) * (size_t)(2 * active * count)) + align256(sizeof(int)) + 8192;
    if (!cache_tpls)
        h_need += 4 * align256(sizeof(double) * (size_t)(active * bins));

    if (!t_state.ensure_device(d_need) || !t_state.ensure_pinned(h_need))
        return false;

    cudaStream_t st = t_state.stream;
    ArenaCursor dc{t_state.d_buf, 0};
    double *d_tr = dc.take<double>((size_t)(levels * n));
    double *d_sig2 = dc.take<double>((size_t)(total_u * n));
    int32_t *d_need_idx = dc.take<int32_t>((size_t)count);
    int32_t *d_lvl_off = dc.take<int32_t>((size_t)(levels + 1));
    int32_t *d_u_of = dc.take<int32_t>((size_t)(levels * active));
    int32_t *d_u_lvl = dc.take<int32_t>((size_t)total_u);
    int *d_had_zero = dc.take<int>(1);
    const double **d_kr = dc.take<const double *>((size_t)active);
    const double **d_ki = dc.take<const double *>((size_t)active);
    const double **d_sqr = dc.take<const double *>((size_t)active);
    const double **d_sqi = dc.take<const double *>((size_t)active);
    double *d_acc_re = dc.take<double>((size_t)(2 * active * bins));
    double *d_acc_im = dc.take<double>((size_t)(2 * active * bins));
    double *d_zr = dc.take<double>((size_t)(max_batches * n));
    double *d_zi = dc.take<double>((size_t)(max_batches * n));
    double *d_spec_re = dc.take<double>((size_t)(2 * max_chunk_u * bins));
    double *d_spec_im = dc.take<double>((size_t)(2 * max_chunk_u * bins));
    double *d_out = dc.take<double>((size_t)(2 * active * count));
    double *d_lvl_kr = nullptr, *d_lvl_ki = nullptr, *d_lvl_sqr = nullptr, *d_lvl_sqi = nullptr;
    if (!cache_tpls) {
        d_lvl_kr = dc.take<double>((size_t)(active * bins));
        d_lvl_ki = dc.take<double>((size_t)(active * bins));
        d_lvl_sqr = dc.take<double>((size_t)(active * bins));
        d_lvl_sqi = dc.take<double>((size_t)(active * bins));
    }

    ArenaCursor hc{t_state.h_pin, 0};
    double *h_tr = hc.take<double>((size_t)(levels * n));
    int32_t *h_need_idx = hc.take<int32_t>((size_t)count);
    int32_t *h_lvl_off = hc.take<int32_t>((size_t)(levels + 1));
    int32_t *h_u_of = hc.take<int32_t>((size_t)(levels * active));
    int32_t *h_u_lvl = hc.take<int32_t>((size_t)total_u);
    const double **h_kr = hc.take<const double *>((size_t)active);
    const double **h_ki = hc.take<const double *>((size_t)active);
    const double **h_sqr = hc.take<const double *>((size_t)active);
    const double **h_sqi = hc.take<const double *>((size_t)active);
    double *h_out = hc.take<double>((size_t)(2 * active * count));
    int *h_had_zero = hc.take<int>(1);
    double *h_lvl_kr = nullptr, *h_lvl_ki = nullptr, *h_lvl_sqr = nullptr, *h_lvl_sqi = nullptr;
    if (!cache_tpls) {
        h_lvl_kr = hc.take<double>((size_t)(active * bins));
        h_lvl_ki = hc.take<double>((size_t)(active * bins));
        h_lvl_sqr = hc.take<double>((size_t)(active * bins));
        h_lvl_sqi = hc.take<double>((size_t)(active * bins));
    }

    memcpy(h_tr, job->transform, sizeof(double) * (size_t)(levels * n));
    for (int64_t j = 0; j < count; j++)
        h_need_idx[j] = (int32_t)job->need[j];
    for (int64_t l = 0; l <= levels; l++)
        h_lvl_off[l] = (int32_t)job->level_u_offset[l];
    for (int64_t i = 0; i < levels * active; i++)
        h_u_of[i] = (int32_t)job->u_of[i];
    for (int64_t u = 0; u < total_u; u++)
        h_u_lvl[u] = (int32_t)job->u_level[u];

    if (cache_tpls) {
        for (int64_t k = 0; k < active; k++) {
            CachedTpl *slot = t_state.find_tpl(job->tpl_ids[k]);
            if (!slot) {
                slot = t_state.insert_tpl_slot(job->tpl_ids[k], part, job->tpl_ids, active);
                if (!slot) {
                    cache_full = true;
                    return false;
                }
                inserted.push_back(job->tpl_ids[k]);
                cudaMemcpyAsync(
                    slot->re, job->tpl_re[k], sizeof(double) * part, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(
                    slot->im, job->tpl_im[k], sizeof(double) * part, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(slot->sq_re, job->tpl_sq_re[k], sizeof(double) * part,
                    cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(slot->sq_im, job->tpl_sq_im[k], sizeof(double) * part,
                    cudaMemcpyHostToDevice, st);
            }
            h_kr[k] = slot->re;
            h_ki[k] = slot->im;
            h_sqr[k] = slot->sq_re;
            h_sqi[k] = slot->sq_im;
        }
    } else {
        for (int64_t k = 0; k < active; k++) {
            h_kr[k] = d_lvl_kr + k * bins;
            h_ki[k] = d_lvl_ki + k * bins;
            h_sqr[k] = d_lvl_sqr + k * bins;
            h_sqi[k] = d_lvl_sqi + k * bins;
        }
    }

    cudaMemcpyAsync(d_tr, h_tr, sizeof(double) * (size_t)(levels * n), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_need_idx, h_need_idx, sizeof(int32_t) * (size_t)count, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_lvl_off, h_lvl_off, sizeof(int32_t) * (size_t)(levels + 1), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_u_of, h_u_of, sizeof(int32_t) * (size_t)(levels * active), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_u_lvl, h_u_lvl, sizeof(int32_t) * (size_t)total_u, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_kr, h_kr, sizeof(const double *) * (size_t)active, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_ki, h_ki, sizeof(const double *) * (size_t)active, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_sqr, h_sqr, sizeof(const double *) * (size_t)active, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(
        d_sqi, h_sqi, sizeof(const double *) * (size_t)active, cudaMemcpyHostToDevice, st);
    cudaMemsetAsync(d_had_zero, 0, sizeof(int), st);

    /* Compute all MAD weights (both undecimated and decimated) directly on GPU! */
    if (!run_gpu_mad_batch(t_state, (int)n, (int)levels, (int)total_u, h_u_lvl, job->u_window, d_tr,
            d_sig2, d_had_zero, st))
        return false;

    unsigned accum_blocks =
        (unsigned)(((size_t)active * (size_t)bins + FFT_THREADS - 1) / FFT_THREADS);
    for (int c = 0; c < n_chunks; c++) {
        const Chunk &ch = chunks[c];
        launch_rfft_batch<LOAD_SIG2_AND_PROD_MULTI>(plan, 2 * ch.u_count, ch.u_count,
            d_sig2 + (size_t)ch.u_begin * n, d_tr, nullptr, d_u_lvl + ch.u_begin, d_zr, d_zi,
            d_spec_re, d_spec_im, st);
        if (!cache_tpls) {
            int l = ch.l_begin;
            if (c > 0 && cudaStreamSynchronize(st) != cudaSuccess)
                return false;
            for (int64_t k = 0; k < active; k++) {
                memcpy(
                    h_lvl_kr + k * bins, job->tpl_re[k] + l * bins, sizeof(double) * (size_t)bins);
                memcpy(
                    h_lvl_ki + k * bins, job->tpl_im[k] + l * bins, sizeof(double) * (size_t)bins);
                memcpy(h_lvl_sqr + k * bins, job->tpl_sq_re[k] + l * bins,
                    sizeof(double) * (size_t)bins);
                memcpy(h_lvl_sqi + k * bins, job->tpl_sq_im[k] + l * bins,
                    sizeof(double) * (size_t)bins);
            }
            cudaMemcpyAsync(d_lvl_kr, h_lvl_kr, sizeof(double) * (size_t)(active * bins),
                cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_lvl_ki, h_lvl_ki, sizeof(double) * (size_t)(active * bins),
                cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_lvl_sqr, h_lvl_sqr, sizeof(double) * (size_t)(active * bins),
                cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_lvl_sqi, h_lvl_sqi, sizeof(double) * (size_t)(active * bins),
                cudaMemcpyHostToDevice, st);
        }
        accum_chunk_kernel<<<accum_blocks, FFT_THREADS, 0, st>>>((int)active, (int)bins,
            (int)levels, ch.l_begin, ch.l_end, ch.u_count, ch.u_begin, d_lvl_off, d_u_of, d_spec_re,
            d_spec_im, d_spec_re + (size_t)ch.u_count * bins, d_spec_im + (size_t)ch.u_count * bins,
            d_kr, d_ki, d_sqr, d_sqi, !cache_tpls, d_acc_re, d_acc_im);
    }

    /* Single batched 2*active IRFFT + gather for both num and den! */
    launch_irfft_batch(plan, (int)(2 * active), d_acc_re, d_acc_im, d_zr, d_zi, st);
    unsigned gather_blocks =
        (unsigned)(((size_t)(2 * active) * (size_t)count + FFT_THREADS - 1) / FFT_THREADS);
    irfft_gather_kernel<<<gather_blocks, FFT_THREADS, 0, st>>>(
        (int)(2 * active), (int)n, (int)n, (int)count, d_need_idx, d_zr, d_zi, d_out);

    cudaMemcpyAsync(
        h_out, d_out, sizeof(double) * (size_t)(2 * active * count), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_had_zero, d_had_zero, sizeof(int), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
        return false;
    if (*h_had_zero) {
        gpu_tally(GPU_ZERO_MAD, true);
        return false;
    }
    memcpy(num_out, h_out, sizeof(double) * (size_t)(active * count));
    memcpy(den_out, h_out + active * count, sizeof(double) * (size_t)(active * count));
    return true;
}

} // namespace

/* A failed attempt drops the templates it added (their upload may be partial); a full cache
   runs the segment again on the GPU without it. */
extern "C" bool gpu_whiten_segment(const GpuWhitenJob *job, double *num_out, double *den_out) {
    if (!gpu_available() || job->n < 256 || job->active <= 0 || job->levels <= 0)
        return false;
    std::vector<uint64_t> inserted;
    bool cache_full = false;
    bool ok = whiten_segment(job, num_out, den_out, true, inserted, cache_full);
    if (!ok && !inserted.empty()) {
        cudaStreamSynchronize(t_state.stream);
        t_state.drop_ids(inserted.data(), (int64_t)inserted.size());
    }
    if (!ok && cache_full) {
        inserted.clear();
        ok = whiten_segment(job, num_out, den_out, false, inserted, cache_full);
    }
    return ok;
}

extern "C" bool gpu_chi2_channels(const GpuChi2Job *job, double *num_out, double *den_out) {
    if (!gpu_available() || job->n < 256 || job->levels <= 0)
        return false;
    int dev = gpu_select_device();
    if (!t_state.init(dev))
        return false;
    const DeviceFftPlan *plan = get_device_plan(dev, job->tables);
    if (!plan)
        return false;

    int64_t n = job->n, bins = n + 1, levels = job->levels, count = job->count;
    int64_t chunk_lvl = n >= 65536 ? 4 : levels;
    if (chunk_lvl > levels)
        chunk_lvl = levels;

    size_t d_need = 4 * align256(sizeof(double) * (size_t)(chunk_lvl * n)) +
        align256(sizeof(int32_t) * (size_t)count) + align256(sizeof(int)) +
        2 * align256(sizeof(double) * (size_t)(4 * chunk_lvl * n)) +
        2 * align256(sizeof(double) * (size_t)(4 * chunk_lvl * bins)) +
        2 * align256(sizeof(double) * (size_t)(2 * chunk_lvl * bins)) +
        2 * align256(sizeof(double) * (size_t)(levels * count)) + 8192;
    size_t h_need = 3 * align256(sizeof(double) * (size_t)(chunk_lvl * n)) +
        align256(sizeof(int32_t) * (size_t)count) + align256(sizeof(int)) +
        2 * align256(sizeof(double) * (size_t)(levels * count)) + 8192;
    if (!t_state.ensure_device(d_need) || !t_state.ensure_pinned(h_need))
        return false;

    cudaStream_t st = t_state.stream;
    ArenaCursor dc{t_state.d_buf, 0};
    double *d_flux = dc.take<double>((size_t)(chunk_lvl * n));
    double *d_quiet = dc.take<double>((size_t)(chunk_lvl * n));
    double *d_sig2 = dc.take<double>((size_t)(chunk_lvl * n));
    double *d_tpl = dc.take<double>((size_t)(chunk_lvl * n));
    int32_t *d_need_idx = dc.take<int32_t>((size_t)count);
    int *d_had_zero = dc.take<int>(1);
    double *d_zr = dc.take<double>((size_t)(4 * chunk_lvl * n));
    double *d_zi = dc.take<double>((size_t)(4 * chunk_lvl * n));
    double *d_spec_re = dc.take<double>((size_t)(4 * chunk_lvl * bins));
    double *d_spec_im = dc.take<double>((size_t)(4 * chunk_lvl * bins));
    double *d_mul_re = dc.take<double>((size_t)(2 * chunk_lvl * bins));
    double *d_mul_im = dc.take<double>((size_t)(2 * chunk_lvl * bins));
    double *d_num_out = dc.take<double>((size_t)(levels * count));
    double *d_den_out = dc.take<double>((size_t)(levels * count));

    ArenaCursor hc{t_state.h_pin, 0};
    double *h_flux = hc.take<double>((size_t)(chunk_lvl * n));
    double *h_quiet = hc.take<double>((size_t)(chunk_lvl * n));
    double *h_tpl = hc.take<double>((size_t)(chunk_lvl * n));
    int32_t *h_need_idx = hc.take<int32_t>((size_t)count);
    int *h_had_zero = hc.take<int>(1);
    double *h_num_out = hc.take<double>((size_t)(levels * count));
    double *h_den_out = hc.take<double>((size_t)(levels * count));

    for (int64_t j = 0; j < count; j++)
        h_need_idx[j] = (int32_t)job->need[j];
    cudaMemcpyAsync(
        d_need_idx, h_need_idx, sizeof(int32_t) * (size_t)count, cudaMemcpyHostToDevice, st);
    cudaMemsetAsync(d_had_zero, 0, sizeof(int), st);

    int32_t local_waves[32];
    for (int i = 0; i < 32; i++)
        local_waves[i] = i;

    for (int64_t base = 0; base < levels; base += chunk_lvl) {
        int b_lvl = (int)(base + chunk_lvl <= levels ? chunk_lvl : levels - base);
        if (base > 0 && cudaStreamSynchronize(st) != cudaSuccess)
            return false;
        size_t chunk_elems = (size_t)b_lvl * (size_t)n;
        memcpy(h_flux, job->flux_wave + base * n, sizeof(double) * chunk_elems);
        memcpy(h_quiet, job->quiet_wave + base * n, sizeof(double) * chunk_elems);
        memcpy(h_tpl, job->tpl_wave + base * n, sizeof(double) * chunk_elems);
        cudaMemcpyAsync(d_flux, h_flux, sizeof(double) * chunk_elems, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_quiet, h_quiet, sizeof(double) * chunk_elems, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_tpl, h_tpl, sizeof(double) * chunk_elems, cudaMemcpyHostToDevice, st);

        if (!run_gpu_mad_batch(t_state, (int)n, b_lvl, b_lvl, local_waves, job->level_window + base,
                d_quiet, d_sig2, d_had_zero, st))
            return false;

        launch_rfft_batch<LOAD_CHI2_QUAD>(plan, 4 * b_lvl, b_lvl, d_flux, d_sig2, d_tpl, nullptr,
            d_zr, d_zi, d_spec_re, d_spec_im, st);

        unsigned mul_blocks =
            (unsigned)(((size_t)(2 * b_lvl) * (size_t)bins + FFT_THREADS - 1) / FFT_THREADS);
        chi2_cmul_kernel<<<mul_blocks, FFT_THREADS, 0, st>>>(
            b_lvl, (int)bins, d_spec_re, d_spec_im, d_mul_re, d_mul_im);

        launch_irfft_batch(plan, 2 * b_lvl, d_mul_re, d_mul_im, d_zr, d_zi, st);

        unsigned gather_blocks =
            (unsigned)(((size_t)(2 * b_lvl) * (size_t)count + FFT_THREADS - 1) / FFT_THREADS);
        irfft_gather_chi2_kernel<<<gather_blocks, FFT_THREADS, 0, st>>>(b_lvl, (int)base,
            (int)levels, (int)n, (int)n, (int)count, d_need_idx, d_zr, d_zi, d_num_out, d_den_out);
    }

    cudaMemcpyAsync(h_num_out, d_num_out, sizeof(double) * (size_t)(levels * count),
        cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_den_out, d_den_out, sizeof(double) * (size_t)(levels * count),
        cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_had_zero, d_had_zero, sizeof(int), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
        return false;
    if (*h_had_zero) {
        gpu_tally(GPU_ZERO_MAD, true);
        return false;
    }
    memcpy(num_out, h_num_out, sizeof(double) * (size_t)(levels * count));
    memcpy(den_out, h_den_out, sizeof(double) * (size_t)(levels * count));
    return true;
}
