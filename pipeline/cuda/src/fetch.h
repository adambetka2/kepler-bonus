#ifndef KX_FETCH_H
#define KX_FETCH_H

#include <stddef.h>

typedef struct {
    unsigned char *bytes;
    size_t length;
    char error[256];
} Fetched;

void fetch_global_init(void);
void fetch_thread_cleanup(void);
Fetched fetch_url(const char *url, const char *sha256, int attempts);

#endif
