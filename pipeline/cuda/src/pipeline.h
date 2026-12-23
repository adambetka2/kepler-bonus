#ifndef KX_PIPELINE_H
#define KX_PIPELINE_H

#include "detect.h"
#include "json.h"
#include "prepare.h"
#include "vet.h"

typedef struct {
    const char *data_dir;
    PrepareConfig prepare;
    DetectConfig detect;
    const Json *config;
    VetConfig vet;
} Settings;

typedef struct {
    unsigned char *bytes;
    size_t length;
    const char *error;
} Download;

Settings settings_load(const char *data_dir);
char *run_case(const Settings *settings, const Json *row, const Download *download);

#endif
