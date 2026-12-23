#include "gpu.h"

#include <stdatomic.h>

static atomic_llong calls[GPU_KINDS];
static atomic_llong fallbacks[GPU_KINDS];
static const char *const NAMES[GPU_KINDS] = {"screen", "templates", "whiten", "chi2", "zero_mad"};

void gpu_tally(GpuKind kind, bool ok) {
    if (!gpu_available())
        return;
    atomic_fetch_add(&calls[kind], 1);
    if (!ok)
        atomic_fetch_add(&fallbacks[kind], 1);
}

int64_t gpu_calls(GpuKind kind) { return atomic_load(&calls[kind]); }

int64_t gpu_fallbacks(GpuKind kind) { return atomic_load(&fallbacks[kind]); }

const char *gpu_kind_name(GpuKind kind) { return NAMES[kind]; }
