#include "profile.h"

#include <string.h>
#include <time.h>

const char *const PROFILE_NAMES[PROFILE_STAGES] = {"prepare", "whiten", "screen", "resolve", "fold",
    "candidates", "others", "gpu", "vet"};

static _Thread_local double totals[PROFILE_STAGES];

double profile_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void profile_reset(void) { memset(totals, 0, sizeof(totals)); }

void profile_add(ProfileStage stage, double since) { totals[stage] += profile_now() - since; }

void profile_read(double *out) { memcpy(out, totals, sizeof(totals)); }
