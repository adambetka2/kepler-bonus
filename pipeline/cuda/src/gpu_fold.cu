#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
#include "gpu.h"
}

namespace {

constexpr float EDGE_DAYS = 2e-10f;
constexpr int COUNT_LIMIT = 4096;
constexpr int MAX_TILE_LANES_DEV = 16;

/* Compact 32-byte shape kept in shared memory for the fast float path. */
struct FastShape {
    float ph, pl, wh, wl;
    float inverse_period, inverse_width, margin;
    int nb;
};

/* FP64 shape kept in global memory and read only on the rare exact_bin path. */
struct ExactShape {
    double period;
    double scale;
    double inverse;
    int nb;
};

struct Inputs {
    int n;
    const FastShape *fast_shapes;
    const ExactShape *exact_shapes;
    float inverse_grid;
    const double *t;
    const float2 *times;
    const int2 *pairs;
    const float *factors;
    const int *table;
    int table_size;
    double grid;
    const double *period;
    const int *nbins;
    float n_trans;
};

struct Top {
    float best, low, second;
    int arg;
};

__device__ Top empty_top() { return Top{-1.0f, 0.0f, -1.0f, -1}; }

__device__ Top merge(Top a, Top b) {
    Top r;
    if (b.best > a.best) {
        r.best = b.best;
        r.arg = b.arg;
        r.second = fmaxf(a.best, b.second);
    } else {
        r.best = a.best;
        r.arg = a.arg;
        r.second = fmaxf(b.best, a.second);
    }
    r.low = fmaxf(a.low, b.low);
    return r;
}

__device__ Top bin_bounds(int count, int sn, int sd, float factor, float n_trans, int b) {
    Top here = empty_top();
    here.arg = b;
    if (count >= COUNT_LIMIT) {
        here.best = INFINITY;
        return here;
    }
    here.best = 0.0f;
    if ((float)count < n_trans)
        return here;
    float c = (float)count, fn = (float)sn, fd = (float)sd;
    float en = 0.5001f * c + fabsf(fn) * 1.2e-7f + 1.0f;
    float ed = 0.5001f * c + fd * 1.2e-7f + 1.0f;
    float hi = fn + en, lo = fn - en;
    if (hi > 0.0f)
        here.best = hi * rsqrtf(fmaxf(fd - ed, 1e-37f)) * factor * 1.00001f;
    if (lo > 0.0f)
        here.low = lo * rsqrtf(fd + ed) * factor * 0.99999f;
    return here;
}

__device__ float fold_margin(float ph, float wh) {
    return (0x1p-20f * (ph + wh) + 4.0f * EDGE_DAYS) * (1.0f + 0x1p-20f);
}

__device__ __forceinline__ int interior_bin(float2 t, const FastShape &s) {
    float k = floorf(t.x * s.inverse_period);
    float rh = fmaf(-k, s.ph, t.x);
    float rl = fmaf(-k, s.pl, t.y);
    float b = floorf((rh + rl) * s.inverse_width);
    float d = fmaf(-b, s.wh, rh) + fmaf(-b, s.wl, rl);
    bool inside = b >= 0.0f && b < (float)s.nb && d > s.margin && d < s.wh - s.margin;
    return inside ? (int)b : -1;
}

__device__ __noinline__ int exact_bin(double t, const ExactShape &s) {
    double k = floor(t * s.inverse);
    double r = fma(-k, s.period, t);
    while (r >= s.period) {
        k += 1.0;
        r = fma(-k, s.period, t);
    }
    while (r < 0.0) {
        k -= 1.0;
        r = fma(-k, s.period, t);
    }
    int ix = __double2int_rz(r * s.scale);
    return ix - (ix == s.nb);
}

struct FullScratch {
    int queued;
    int queue[SCREEN_QUEUE];
};

struct TiledScratch {
    int offsets[SCREEN_THREADS];
    int starts[SCREEN_THREADS];
    int warp_sums[SCREEN_THREADS / 32];
    int queued;
    int queue[SCREEN_QUEUE];
};

template <int M>
__device__ __forceinline__ void load_pairs(
    const Inputs &in, const ScreenTile &tile, int i, int *vx, int *vy) {
#pragma unroll
    for (int j = 0; j < M; j++) {
        int2 v = in.pairs[(size_t)(tile.d0 + j) * in.n + i];
        vx[j] = v.x;
        vy[j] = v.y;
    }
}

template <int M>
__device__ __forceinline__ void add_lane_32(
    int *hist, int stride_bins, int q, int r, const int *vx, const int *vy) {
    int *cell = hist + (q * stride_bins + r) * (1 + 2 * M);
    atomicAdd(cell, 1);
#pragma unroll
    for (int j = 0; j < M; j++) {
        atomicAdd(cell + 1 + 2 * j, vx[j]);
        atomicAdd(cell + 2 + 2 * j, vy[j]);
    }
}

template <int M>
__device__ void add_cadence_full(const Inputs &in, const ScreenTile &tile, const FastShape *shape,
    int *hist, FullScratch *scratch, int i) {
    int vx[M], vy[M];
    load_pairs<M>(in, tile, i, vx, vy);
    const float2 t = in.times[i];
    for (int q = 0; q < tile.lanes; q++) {
        int b = interior_bin(t, shape[q]);
        if (b >= 0) {
            add_lane_32<M>(hist, tile.bins, q, b, vx, vy);
            continue;
        }
        int slot = atomicAdd(&scratch->queued, 1);
        if (slot < SCREEN_QUEUE)
            scratch->queue[slot] = (i << 5) | q;
        else
            add_lane_32<M>(
                hist, tile.bins, q, exact_bin(in.t[i], in.exact_shapes[tile.period + q]), vx, vy);
    }
}

template <int M>
__device__ void add_cadence_tiled(const Inputs &in, const ScreenTile &tile, const FastShape *shape,
    int *hist, TiledScratch *scratch, int i) {
    const float2 t = in.times[i];
    int vx[M], vy[M];
    bool loaded = false;
    for (int q = 0; q < tile.lanes; q++) {
        int b = interior_bin(t, shape[q]);
        if (b >= 0) {
            int r = b - tile.b0;
            if (r < 0 || r >= tile.bins)
                continue;
            if (!loaded) {
                load_pairs<M>(in, tile, i, vx, vy);
                loaded = true;
            }
            add_lane_32<M>(hist, tile.bins, q, r, vx, vy);
            continue;
        }
        int slot = atomicAdd(&scratch->queued, 1);
        if (slot < SCREEN_QUEUE) {
            scratch->queue[slot] = (i << 5) | q;
        } else {
            int eb = exact_bin(in.t[i], in.exact_shapes[tile.period + q]);
            int r = eb - tile.b0;
            if (r >= 0 && r < tile.bins) {
                if (!loaded) {
                    load_pairs<M>(in, tile, i, vx, vy);
                    loaded = true;
                }
                add_lane_32<M>(hist, tile.bins, q, r, vx, vy);
            }
        }
    }
}

template <int M>
__device__ void drain_queue(
    const Inputs &in, const ScreenTile &tile, int *hist, const int *queued, const int *queue) {
    __syncthreads();
    int count = *queued < SCREEN_QUEUE ? *queued : SCREEN_QUEUE;
    for (int x = (int)threadIdx.x; x < count; x += SCREEN_THREADS) {
        int entry = queue[x], i = entry >> 5, q = entry & 31;
        int b = exact_bin(in.t[i], in.exact_shapes[tile.period + q]);
        int r = b - tile.b0;
        if (r < 0 || r >= tile.bins)
            continue;
        int vx[M], vy[M];
        load_pairs<M>(in, tile, i, vx, vy);
        add_lane_32<M>(hist, tile.bins, q, r, vx, vy);
    }
}

__global__ void prep_kernel(Inputs in, int periods, int n, FastShape *fast_shapes,
    ExactShape *exact_shapes, float2 *times) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < periods) {
        double per = in.period[idx];
        int nb = in.nbins[idx];
        double width = per / (double)nb;
        FastShape fs;
        fs.ph = (float)per;
        fs.pl = (float)(per - (double)fs.ph);
        fs.wh = (float)width;
        fs.wl = (float)(width - (double)fs.wh);
        fs.inverse_period = 1.0f / fs.ph;
        fs.inverse_width = (float)nb / fs.ph;
        fs.margin = fold_margin(fs.ph, fs.wh);
        fs.nb = nb;
        fast_shapes[idx] = fs;
        exact_shapes[idx] = ExactShape{per, (double)nb / per, 1.0 / per, nb};
    }
    if (idx < n) {
        double ti = in.t[idx];
        float hi = (float)ti;
        times[idx] = make_float2(hi, (float)(ti - (double)hi));
    }
}

__device__ int table_at(const Inputs &in, float x) {
    float clamped = fminf(fmaxf(x, 0.0f), (float)(in.table_size - 1));
    return in.table[(int)clamped];
}

struct Window {
    float pmin, pmax, wmin, wmax;
    int epochs;
};

__device__ Window tile_window(const Inputs &in, const ScreenTile &tile, const FastShape *shape) {
    Window w{INFINITY, 0.0f, INFINITY, 0.0f, 0};
    for (int q = 0; q < tile.lanes; q++) {
        w.pmin = fminf(w.pmin, shape[q].ph);
        w.pmax = fmaxf(w.pmax, shape[q].ph);
        w.wmin = fminf(w.wmin, shape[q].wh);
        w.wmax = fmaxf(w.wmax, shape[q].wh);
    }
    w.epochs = (int)floorf(in.times[in.n - 1].x / w.pmin) + 2;
    return w;
}

__device__ int range_end(const Inputs &in, const ScreenTile &tile, const Window &w, int k) {
    float high = (float)k * w.pmax + (float)(tile.b0 + tile.bins) * w.wmax;
    return table_at(in, floorf(high * in.inverse_grid) + 2.0f);
}

__device__ int epoch_range(
    const Inputs &in, const ScreenTile &tile, const Window &w, int k, int *first) {
    float low = (float)k * w.pmin + (float)tile.b0 * w.wmin;
    int begin = table_at(in, floorf(low * in.inverse_grid) - 1.0f);
    int previous = k > 0 ? range_end(in, tile, w, k - 1) : 0;
    int end = range_end(in, tile, w, k);
    *first = begin > previous ? begin : previous;
    return end > *first ? end - *first : 0;
}

__device__ int owner_of(const int *offsets, int p, int lo) {
    int hi = SCREEN_THREADS - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (offsets[mid] <= p)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

__device__ int block_scan(int value, int *offsets, int *warp_sums) {
    int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    int x = value;
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d)
            x += y;
    }
    if (lane == 31)
        warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int s = lane < SCREEN_THREADS / 32 ? warp_sums[lane] : 0;
        for (int d = 1; d < SCREEN_THREADS / 32; d *= 2) {
            int y = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d)
                s += y;
        }
        if (lane < SCREEN_THREADS / 32)
            warp_sums[lane] = s;
    }
    __syncthreads();
    offsets[threadIdx.x] = (warp > 0 ? warp_sums[warp - 1] : 0) + x - value;
    int total = warp_sums[SCREEN_THREADS / 32 - 1];
    __syncthreads();
    return total;
}

template <int M>
__device__ void scan_epochs(const Inputs &in, const ScreenTile &tile, const FastShape *shape,
    int *hist, TiledScratch *scratch, Window *window) {
    if (threadIdx.x == 0)
        *window = tile_window(in, tile, shape);
    __syncthreads();
    const Window w = *window;
    for (int k0 = 0; k0 <= w.epochs; k0 += SCREEN_THREADS) {
        int k = k0 + (int)threadIdx.x, first = 0, count = 0;
        if (k <= w.epochs)
            count = epoch_range(in, tile, w, k, &first);
        scratch->starts[threadIdx.x] = first;
        int total = block_scan(count, scratch->offsets, scratch->warp_sums);
        int e = 0;
        for (int p = (int)threadIdx.x; p < total; p += SCREEN_THREADS) {
            e = owner_of(scratch->offsets, p, e);
            add_cadence_tiled<M>(
                in, tile, shape, hist, scratch, scratch->starts[e] + (p - scratch->offsets[e]));
        }
        __syncthreads();
    }
}

__device__ Top warp_merge(Top t, int lane) {
    for (int offset = 16; offset >= 1; offset /= 2) {
        Top o;
        o.best = __shfl_down_sync(0xffffffffu, t.best, offset);
        o.low = __shfl_down_sync(0xffffffffu, t.low, offset);
        o.second = __shfl_down_sync(0xffffffffu, t.second, offset);
        o.arg = __shfl_down_sync(0xffffffffu, t.arg, offset);
        if (lane + offset < 32)
            t = merge(t, o);
    }
    return t;
}

template <int M>
__device__ Top reduce_cell(const Inputs &in, const ScreenTile &tile, const FastShape &s,
    const int *hist, int q, int j, int lane) {
    int valid = s.nb - tile.b0 < tile.bins ? s.nb - tile.b0 : tile.bins;
    float factor = in.factors[tile.d0 + j];
    Top acc = empty_top();
    for (int r = lane; r < valid; r += 32) {
        const int *cell = hist + (q * tile.bins + r) * (1 + 2 * M);
        acc = merge(acc,
            bin_bounds(cell[0], cell[1 + 2 * j], cell[2 + 2 * j], factor, in.n_trans, tile.b0 + r));
    }
    return warp_merge(acc, lane);
}

template <int M>
__global__ void __launch_bounds__(SCREEN_THREADS, 2)
    screen_kernel_full(Inputs in, const ScreenTile *tiles, Top *partials) {
    extern __shared__ int hist[];
    __shared__ FastShape shape[SCREEN_MAX_LANES];
    __shared__ FullScratch scratch;
    const ScreenTile tile = tiles[blockIdx.x];
    int total_ints = tile.lanes * tile.bins * (1 + 2 * M);
    for (int x = (int)threadIdx.x; x < total_ints; x += SCREEN_THREADS)
        hist[x] = 0;
    if ((int)threadIdx.x < tile.lanes)
        shape[threadIdx.x] = in.fast_shapes[tile.period + (int)threadIdx.x];
    if (threadIdx.x == 0)
        scratch.queued = 0;
    __syncthreads();
    for (int i = (int)threadIdx.x; i < in.n; i += SCREEN_THREADS)
        add_cadence_full<M>(in, tile, shape, hist, &scratch, i);
    drain_queue<M>(in, tile, hist, &scratch.queued, scratch.queue);
    __syncthreads();
    int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    for (int cell = warp; cell < tile.lanes * M; cell += SCREEN_THREADS / 32) {
        int q = cell / M, j = cell - q * M;
        Top t = reduce_cell<M>(in, tile, shape[q], hist, q, j, lane);
        if (lane == 0)
            partials[tile.partial + q * M + j] = t;
    }
}

template <int M>
__global__ void __launch_bounds__(SCREEN_THREADS, 2)
    screen_kernel_tiled(Inputs in, const ScreenTile *tiles, Top *partials) {
    extern __shared__ int hist[];
    __shared__ FastShape shape[MAX_TILE_LANES_DEV];
    __shared__ TiledScratch scratch;
    __shared__ Window window;
    const ScreenTile tile = tiles[blockIdx.x];
    int total_ints = tile.lanes * tile.bins * (1 + 2 * M);
    for (int x = (int)threadIdx.x; x < total_ints; x += SCREEN_THREADS)
        hist[x] = 0;
    if ((int)threadIdx.x < tile.lanes)
        shape[threadIdx.x] = in.fast_shapes[tile.period + (int)threadIdx.x];
    if (threadIdx.x == 0)
        scratch.queued = 0;
    __syncthreads();
    scan_epochs<M>(in, tile, shape, hist, &scratch, &window);
    drain_queue<M>(in, tile, hist, &scratch.queued, scratch.queue);
    __syncthreads();
    int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    for (int cell = warp; cell < tile.lanes * M; cell += SCREEN_THREADS / 32) {
        int q = cell / M, j = cell - q * M;
        Top t = reduce_cell<M>(in, tile, shape[q], hist, q, j, lane);
        if (lane == 0)
            partials[tile.partial + q * M + j] = t;
    }
}

__global__ void merge_kernel(const ScreenGroup *groups, const Top *partials, const int *cell_start,
    const int *lo, Top *cells) {
    const ScreenGroup g = groups[blockIdx.x];
    int stride = g.lanes * g.m;
    for (int x = (int)threadIdx.x; x < stride; x += (int)blockDim.x) {
        int q = x / g.m, j = x - q * g.m;
        Top top = empty_top();
        for (int s = 0; s < g.spans; s++)
            top = merge(top, partials[g.base + s * stride + x]);
        cells[cell_start[g.first + q] + (g.d0 - lo[g.first + q]) + j] = top;
    }
}

using Launcher = void (*)(const Inputs &, const ScreenTile *, int, size_t, Top *, cudaStream_t);

template <int M, bool FULL>
void launch(const Inputs &in, const ScreenTile *tiles, int count, size_t shmem, Top *partials,
    cudaStream_t stream) {
    if constexpr (FULL)
        screen_kernel_full<M><<<count, SCREEN_THREADS, shmem, stream>>>(in, tiles, partials);
    else
        screen_kernel_tiled<M><<<count, SCREEN_THREADS, shmem, stream>>>(in, tiles, partials);
}

constexpr int KINDS = 2 * SCREEN_CHUNK + 2;

const Launcher LAUNCHERS[KINDS] = {nullptr, nullptr, launch<1, false>, launch<1, true>,
    launch<2, false>, launch<2, true>, launch<3, false>, launch<3, true>, launch<4, false>,
    launch<4, true>, launch<5, false>, launch<5, true>, launch<6, false>, launch<6, true>,
    launch<7, false>, launch<7, true>, launch<8, false>, launch<8, true>};

template <int M> void configure_shmem(int optin) {
    int max_dyn = (SCREEN_HIST_INTS + 4) * 4;
    int limit_full = optin > 4096 ? optin - 4096 : 40960;
    int limit_tiled = optin > 8192 ? optin - 8192 : 40960;
    if (limit_full > max_dyn)
        limit_full = max_dyn;
    if (limit_tiled > max_dyn)
        limit_tiled = max_dyn;
    cudaFuncSetAttribute(
        screen_kernel_full<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit_full);
    cudaFuncSetAttribute(
        screen_kernel_tiled<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit_tiled);
}

int device_count = 0;
int hist_ints_cap = SCREEN_HIST_INTS;
char device_name[320] = "none";
std::atomic<int> next_device{0};
thread_local int my_device = -1;

size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

struct FoldGpuState {
    int dev = -1;
    cudaStream_t stream = nullptr;
    char *d_buf = nullptr;
    size_t d_cap = 0;
    char *h_pin = nullptr;
    size_t h_cap = 0;

    ~FoldGpuState() {
        if (dev >= 0) {
            cudaSetDevice(dev);
            if (d_buf)
                cudaFree(d_buf);
            if (h_pin)
                cudaFreeHost(h_pin);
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
            return false;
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
};

thread_local FoldGpuState fold_state;

struct Cursor {
    char *base;
    size_t offset;
    template <typename T> T *take(size_t count) {
        offset = align256(offset);
        T *p = reinterpret_cast<T *>(base + offset);
        offset += sizeof(T) * (count ? count : 1);
        return p;
    }
};

int kind_of(const ScreenTile &tile) { return 2 * tile.m + (tile.full ? 1 : 0); }

void sort_by_kind(
    const ScreenJob *job, ScreenTile *sorted, int first[KINDS + 1], int max_hist[KINDS]) {
    int counts[KINDS] = {0};
    for (int k = 0; k < KINDS; k++)
        max_hist[k] = 0;
    for (int64_t i = 0; i < job->tile_count; i++) {
        const ScreenTile &t = job->tiles[i];
        int kind = kind_of(t);
        counts[kind]++;
        int slots = t.lanes * t.bins;
        int need = slots * (1 + 2 * t.m);
        if (need > max_hist[kind])
            max_hist[kind] = need;
    }
    int sum = 0;
    int pos[KINDS];
    for (int k = 0; k < KINDS; k++) {
        first[k] = sum;
        pos[k] = sum;
        sum += counts[k];
    }
    first[KINDS] = sum;
    for (int64_t i = 0; i < job->tile_count; i++) {
        const ScreenTile &t = job->tiles[i];
        sorted[pos[kind_of(t)]++] = t;
    }
}

} // namespace

extern "C" bool gpu_install(void) {
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        device_count = 0;
        return false;
    }
    for (int device = 0; device < device_count; device++) {
        cudaSetDevice(device);
        cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        cudaMemPool_t pool;
        cudaDeviceGetDefaultMemPool(&pool, device);
        uint64_t keep = UINT64_MAX;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
        cudaFree(nullptr);
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        configure_shmem<1>(optin);
        configure_shmem<2>(optin);
        configure_shmem<3>(optin);
        configure_shmem<4>(optin);
        configure_shmem<5>(optin);
        configure_shmem<6>(optin);
        configure_shmem<7>(optin);
        configure_shmem<8>(optin);
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    hist_ints_cap = SCREEN_HIST_INTS;
    const char *env_hist = getenv("KBONUS_HIST_INTS");
    if (env_hist) {
        int v = atoi(env_hist);
        if (v >= 2048 && v <= SCREEN_HIST_INTS)
            hist_ints_cap = v;
    }
    snprintf(device_name, sizeof(device_name), "%d x %s", device_count, prop.name);
    return true;
}

extern "C" bool gpu_available(void) { return device_count > 0; }

extern "C" int gpu_hist_ints(void) { return hist_ints_cap; }

extern "C" int gpu_select_device(void) {
    if (device_count <= 0)
        return -1;
    if (my_device < 0)
        my_device = next_device.fetch_add(1) % device_count;
    cudaSetDevice(my_device);
    return my_device;
}

extern "C" const char *gpu_name(void) { return device_name; }

extern "C" bool gpu_screen(const ScreenJob *job, ScreenTop *cells) {
    if (device_count == 0)
        return false;
    int dev = gpu_select_device();
    if (!fold_state.init(dev))
        return false;

    size_t n = (size_t)job->n, periods = (size_t)job->periods;
    size_t dur = (size_t)job->durations, tsz = (size_t)job->table_size;
    size_t tc = (size_t)job->tile_count, pc = (size_t)job->partial_count;
    size_t gc = (size_t)job->group_count, cc = (size_t)job->cell_count;

    size_t h_need = align256(sizeof(double) * n) + align256(sizeof(int2) * dur * n) +
        align256(sizeof(float) * dur) + align256(sizeof(int) * tsz) +
        align256(sizeof(double) * periods) + align256(sizeof(int) * periods) +
        align256(sizeof(ScreenTile) * tc) + align256(sizeof(ScreenGroup) * gc) +
        align256(sizeof(int) * periods) + align256(sizeof(int) * periods) +
        align256(sizeof(Top) * cc) + 4096;
    size_t d_need = h_need + align256(sizeof(float2) * n) + align256(sizeof(FastShape) * periods) +
        align256(sizeof(ExactShape) * periods) + align256(sizeof(Top) * pc) + 4096;
    if (!fold_state.ensure_device(d_need) || !fold_state.ensure_pinned(h_need))
        return false;

    Cursor hc{fold_state.h_pin, 0};
    double *h_t = hc.take<double>(n);
    int2 *h_pairs = hc.take<int2>(dur * n);
    float *h_factors = hc.take<float>(dur);
    int *h_table = hc.take<int>(tsz);
    double *h_period = hc.take<double>(periods);
    int *h_nbins = hc.take<int>(periods);
    ScreenTile *h_tiles = hc.take<ScreenTile>(tc);
    ScreenGroup *h_groups = hc.take<ScreenGroup>(gc);
    int *h_cell_start = hc.take<int>(periods);
    int *h_lo = hc.take<int>(periods);
    size_t h_upload_bytes = align256(hc.offset);
    Top *h_cells = hc.take<Top>(cc);

    memcpy(h_t, job->t, sizeof(double) * n);
    memcpy(h_pairs, job->pairs, sizeof(int2) * dur * n);
    memcpy(h_factors, job->factors, sizeof(float) * dur);
    memcpy(h_table, job->table, sizeof(int) * tsz);
    memcpy(h_period, job->period, sizeof(double) * periods);
    memcpy(h_nbins, job->nbins, sizeof(int) * periods);
    int first[KINDS + 1];
    int max_hist[KINDS];
    sort_by_kind(job, h_tiles, first, max_hist);
    memcpy(h_groups, job->groups, sizeof(ScreenGroup) * gc);
    memcpy(h_cell_start, job->cell_start, sizeof(int) * periods);
    memcpy(h_lo, job->lo, sizeof(int) * periods);

    Cursor dc{fold_state.d_buf, 0};
    double *d_t = dc.take<double>(n);
    int2 *d_pairs = dc.take<int2>(dur * n);
    float *d_factors = dc.take<float>(dur);
    int *d_table = dc.take<int>(tsz);
    double *d_period = dc.take<double>(periods);
    int *d_nbins = dc.take<int>(periods);
    ScreenTile *d_tiles = dc.take<ScreenTile>(tc);
    ScreenGroup *d_groups = dc.take<ScreenGroup>(gc);
    int *d_cell_start = dc.take<int>(periods);
    int *d_lo = dc.take<int>(periods);
    Top *d_cells = dc.take<Top>(cc);
    float2 *d_times = dc.take<float2>(n);
    FastShape *d_fast = dc.take<FastShape>(periods);
    ExactShape *d_exact = dc.take<ExactShape>(periods);
    Top *d_partials = dc.take<Top>(pc);

    cudaStream_t stream = fold_state.stream;
    cudaMemcpyAsync(
        fold_state.d_buf, fold_state.h_pin, h_upload_bytes, cudaMemcpyHostToDevice, stream);

    Inputs in;
    in.n = (int)job->n;
    in.t = d_t;
    in.times = d_times;
    in.pairs = d_pairs;
    in.factors = d_factors;
    in.table = d_table;
    in.table_size = (int)job->table_size;
    in.grid = job->grid;
    in.inverse_grid = (float)(1.0 / job->grid);
    in.period = d_period;
    in.nbins = d_nbins;
    in.n_trans = job->n_trans;
    in.fast_shapes = d_fast;
    in.exact_shapes = d_exact;

    int prep_n = (int)(periods > n ? periods : n);
    prep_kernel<<<(prep_n + 255) / 256, 256, 0, stream>>>(
        in, (int)periods, (int)n, d_fast, d_exact, d_times);

    for (int kind = 2; kind < KINDS; kind++) {
        int count = first[kind + 1] - first[kind];
        if (count > 0) {
            size_t shmem = sizeof(int) * (size_t)(max_hist[kind] > 0 ? max_hist[kind] : 1);
            LAUNCHERS[kind](in, d_tiles + first[kind], count, shmem, d_partials, stream);
        }
    }
    if (job->group_count > 0)
        merge_kernel<<<(unsigned)job->group_count, 128, 0, stream>>>(
            d_groups, d_partials, d_cell_start, d_lo, d_cells);

    bool ok = cudaMemcpyAsync(h_cells, d_cells, sizeof(Top) * cc, cudaMemcpyDeviceToHost, stream) ==
        cudaSuccess;
    ok = ok && cudaStreamSynchronize(stream) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    if (ok)
        memcpy(cells, h_cells, sizeof(Top) * cc);
    return ok;
}
