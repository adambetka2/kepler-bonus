#ifndef KX_WHITEN_H
#define KX_WHITEN_H

#include "kx.h"
#include "wavelet.h"

typedef struct TemplateEntry TemplateEntry;
typedef struct SegmentEntry SegmentEntry;
typedef struct WorkspacePool WorkspacePool;

typedef struct WhitenContext WhitenContext;

typedef struct {
    void *context;
    bool (*get)(void *context, int64_t begin, int64_t end, double tdur, const bool *mask,
        uint64_t hash, int64_t *count, double **num, double **den, bool *usable);
    void (*put)(void *context, int64_t begin, int64_t end, double tdur, const bool *mask,
        uint64_t hash, int64_t count, const double *num, const double *den, bool usable);
} SegmentStore;

struct WhitenContext {
    double exposure;
    double u[4];
    Vec tdurs;
    TemplateEntry *templates;
    SegmentEntry *segments;
    WorkspacePool *pools;
    const WhitenContext *shared;
    const SegmentStore *store;
};

typedef struct {
    int64_t rows;
    int64_t n;
    double *ses;
    double *num;
    double *den;
} Whitened;

typedef struct {
    Vec flux;
    Mask keep;
} Padded;

Padded pad_series(Vec time, Vec flux, double cadence, int64_t minimum);
Vec flattened_template(Vec model, double exposure, double spacing);
bool whiten(
    WhitenContext *context, Vec time, Vec flux, bool *mask, const bool *active, Whitened *out);

#endif
