#ifndef KX_GPU_H
#define KX_GPU_H

#include <stdbool.h>
#include <stdint.h>

enum {
    SCREEN_THREADS = 512,
    SCREEN_HIST_INTS = 10112,
    SCREEN_QUEUE = 512,
    SCREEN_MAX_LANES = 32,
    SCREEN_CHUNK = 8,
    GPU_MAD_MAX_N = 131072
};

typedef struct {
    int32_t period;
    int32_t lanes;
    int32_t bins;
    int32_t b0;
    int32_t d0;
    int32_t m;
    int32_t full;
    int32_t partial;
} ScreenTile;

typedef struct {
    int32_t first;
    int32_t lanes;
    int32_t d0;
    int32_t m;
    int32_t base;
    int32_t spans;
} ScreenGroup;

typedef struct {
    float best;
    float low;
    float second;
    int32_t arg;
} ScreenTop;

typedef struct {
    float hi;
    float lo;
} FloatPair;

typedef struct {
    int64_t n;
    const double *t;
    const FloatPair *times;
    int32_t durations;
    const int32_t *pairs;
    const float *factors;
    const int32_t *table;
    int64_t table_size;
    double grid;
    int64_t periods;
    const double *period;
    const int32_t *nbins;
    float n_trans;
    int64_t tile_count;
    const ScreenTile *tiles;
    int64_t partial_count;
    int64_t group_count;
    const ScreenGroup *groups;
    int64_t cell_count;
    const int32_t *cell_start;
    const int32_t *lo;
} ScreenJob;

typedef struct {
    int64_t size;
    int64_t half;
    const double *cos_table;
    const double *sin_table;
    const int64_t *reverse;
    const double *stage_cos;
    const double *stage_forward;
    const double *stage_inverse;
} GpuFftTables;

typedef struct {
    const GpuFftTables *tables;
    int64_t n;
    int64_t levels;
    int64_t active;
    int64_t count;
    const int64_t *need;
    const double *transform;
    const uint64_t *tpl_ids;
    const double *const *tpl_re;
    const double *const *tpl_im;
    const double *const *tpl_sq_re;
    const double *const *tpl_sq_im;
    int64_t total_unique;
    const int64_t *level_u_offset;
    const int64_t *u_of;
    const int64_t *u_level;
    const int64_t *u_window;
} GpuWhitenJob;

typedef struct {
    const GpuFftTables *tables;
    int64_t n;
    int64_t levels;
    int64_t count;
    const int64_t *need;
    const double *flux_wave;
    const double *quiet_wave;
    const int64_t *level_window;
    const double *tpl_wave;
} GpuChi2Job;

bool gpu_install(void);
bool gpu_available(void);
int gpu_select_device(void);
int gpu_hist_ints(void);
const char *gpu_name(void);
bool gpu_screen(const ScreenJob *job, ScreenTop *cells);
bool gpu_template_spectra(const GpuFftTables *tables, uint64_t tpl_id, int64_t levels, int64_t n,
    const double *transform, double *re, double *im, double *sq_re, double *sq_im);
bool gpu_whiten_segment(const GpuWhitenJob *job, double *num_out, double *den_out);
bool gpu_chi2_channels(const GpuChi2Job *job, double *num_out, double *den_out);

/* Each GPU call and whether it fell back to the CPU, by kind, for the run log. */
typedef enum { GPU_SCREEN, GPU_TEMPLATES, GPU_WHITEN, GPU_CHI2, GPU_ZERO_MAD, GPU_KINDS } GpuKind;

void gpu_tally(GpuKind kind, bool ok);
int64_t gpu_calls(GpuKind kind);
int64_t gpu_fallbacks(GpuKind kind);
const char *gpu_kind_name(GpuKind kind);

#endif
