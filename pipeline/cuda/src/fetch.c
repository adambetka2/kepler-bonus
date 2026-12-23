#include "fetch.h"

#include "sha256.h"

#include <curl/curl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    unsigned char *bytes;
    size_t length;
    size_t capacity;
    int failed;
} Buffer;

static CURLSH *shared_cache;
static pthread_mutex_t share_locks[CURL_LOCK_DATA_LAST];
static _Thread_local CURL *thread_curl;

static void lock_share(CURL *handle, curl_lock_data data, curl_lock_access access, void *user) {
    (void)handle;
    (void)access;
    (void)user;
    if (data < CURL_LOCK_DATA_LAST)
        pthread_mutex_lock(&share_locks[data]);
}

static void unlock_share(CURL *handle, curl_lock_data data, void *user) {
    (void)handle;
    (void)user;
    if (data < CURL_LOCK_DATA_LAST)
        pthread_mutex_unlock(&share_locks[data]);
}

static size_t receive(char *data, size_t size, size_t count, void *user) {
    Buffer *b = user;
    size_t n = size * count;
    if (b->length + n > b->capacity) {
        size_t capacity = b->capacity ? b->capacity : 1 << 20;
        while (capacity < b->length + n)
            capacity *= 2;
        unsigned char *grown = realloc(b->bytes, capacity);
        if (!grown) {
            b->failed = 1;
            return 0;
        }
        b->bytes = grown;
        b->capacity = capacity;
    }
    memcpy(b->bytes + b->length, data, n);
    b->length += n;
    return n;
}

void fetch_global_init(void) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
    for (int i = 0; i < CURL_LOCK_DATA_LAST; i++)
        pthread_mutex_init(&share_locks[i], NULL);
    shared_cache = curl_share_init();
    if (!shared_cache)
        return;
    curl_share_setopt(shared_cache, CURLSHOPT_LOCKFUNC, lock_share);
    curl_share_setopt(shared_cache, CURLSHOPT_UNLOCKFUNC, unlock_share);
    curl_share_setopt(shared_cache, CURLSHOPT_SHARE, CURL_LOCK_DATA_DNS);
    curl_share_setopt(shared_cache, CURLSHOPT_SHARE, CURL_LOCK_DATA_SSL_SESSION);
}

void fetch_thread_cleanup(void) {
    if (!thread_curl)
        return;
    curl_easy_cleanup(thread_curl);
    thread_curl = NULL;
}

static CURL *handle(void) {
    if (thread_curl)
        return thread_curl;
    CURL *curl = curl_easy_init();
    if (!curl)
        return NULL;
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "kepler-bonus/1");
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(curl, CURLOPT_HTTP_VERSION, (long)CURL_HTTP_VERSION_2TLS);
    if (shared_cache)
        curl_easy_setopt(curl, CURLOPT_SHARE, shared_cache);
    thread_curl = curl;
    return curl;
}

static int attempt(const char *url, Buffer *b, char *error, size_t size) {
    CURL *curl = handle();
    if (!curl) {
        snprintf(error, size, "curl init failed");
        return 0;
    }
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, b);
    CURLcode code = curl_easy_perform(curl);
    if (code == CURLE_OK && !b->failed)
        return 1;
    snprintf(error, size, "fetch %s: %s", url, curl_easy_strerror(code));
    fetch_thread_cleanup();
    return 0;
}

static int verified(const Buffer *b, const char *sha256, char *error, size_t size) {
    if (!sha256 || !*sha256)
        return 1;
    char hex[65];
    sha256_hex(b->bytes, b->length, hex);
    if (strcmp(hex, sha256) == 0)
        return 1;
    snprintf(error, size, "sha256 mismatch: expected %s, got %s", sha256, hex);
    return 0;
}

Fetched fetch_url(const char *url, const char *sha256, int attempts) {
    Fetched out;
    memset(&out, 0, sizeof(out));
    for (int k = 0; k < attempts; k++) {
        Buffer b = {NULL, 0, 0, 0};
        if (attempt(url, &b, out.error, sizeof(out.error)) &&
            verified(&b, sha256, out.error, sizeof(out.error))) {
            out.bytes = b.bytes;
            out.length = b.length;
            out.error[0] = 0;
            return out;
        }
        free(b.bytes);
        sleep((unsigned)(1u << k));
    }
    return out;
}
