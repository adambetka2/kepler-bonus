#ifndef KX_PARALLEL_H
#define KX_PARALLEL_H

#include <stdint.h>

typedef void (*ParallelBody)(void *context, int64_t index, int worker);

void parallel_init(int threads);
void parallel_enter(void);
void parallel_leave(void);
void parallel_run(int most, int64_t count, ParallelBody body, void *context);

#endif
