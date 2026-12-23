#ifndef KX_SHA256_H
#define KX_SHA256_H

#include <stddef.h>

void sha256_hex(const unsigned char *data, size_t length, char hex[65]);

#endif
