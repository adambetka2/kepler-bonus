#ifndef KX_PROFILE_H
#define KX_PROFILE_H

typedef enum {
    PROFILE_PREPARE,
    PROFILE_WHITEN,
    PROFILE_SCREEN,
    PROFILE_RESOLVE,
    PROFILE_FOLD,
    PROFILE_CANDIDATES,
    PROFILE_OTHERS,
    PROFILE_GPU,
    PROFILE_VET,
    PROFILE_STAGES
} ProfileStage;

extern const char *const PROFILE_NAMES[PROFILE_STAGES];

double profile_now(void);
void profile_reset(void);
void profile_add(ProfileStage stage, double since);
void profile_read(double *out);

#endif
