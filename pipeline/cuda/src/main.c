#include "fetch.h"
#include "gpu.h"
#include "json.h"
#include "npz.h"
#include "pipeline.h"
#include "parallel.h"
#include "profile.h"
#include "screen.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef enum { WAITING, FETCHING, READY } FetchState;

typedef struct {
    const char *url;
    const char *sha256;
    Download download;
    FetchState state;
    int64_t refs;
} FetchSlot;

typedef struct {
    const Settings *settings;
    int64_t count;
    Json **rows;
    FetchSlot *slots;
    int64_t slot_count;
    int64_t *row_slot;
    int64_t *slot_start;
    int64_t *slot_rows;
    int64_t *ready;
    int64_t ready_count;
    int64_t claimed;
    char **results;
    int64_t *done_queue;
    int64_t done_head;
    int64_t done_tail;
    double *seconds;
    double *stages;
    int64_t next_fetch;
    int64_t inflight_fetches;
    int64_t window;
    int64_t completed;
    int64_t resumed;
    int64_t errors;
    pthread_mutex_t lock;
    pthread_cond_t fetch_room;
    pthread_cond_t case_ready;
    pthread_cond_t result_ready;
} Run;

typedef struct {
    const char *manifest;
    const char *output;
    const char *log;
    const char *data_dir;
    int workers;
    int fetchers;
    int threads;
    bool resume;
} Options;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool gpu_wanted(void) {
    const char *value = getenv("KBONUS_GPU");
    return !value || strcmp(value, "0") != 0;
}

/* Group ready cases by download slot so shared FITS buffers free immediately,
   regardless of how lanes are ordered in the manifest. */
static bool ready_before(const Run *run, int64_t a, int64_t b) {
    int64_t sa = run->row_slot[a], sb = run->row_slot[b];
    return sa != sb ? sa < sb : a < b;
}

static void push_ready(Run *run, int64_t row) {
    int64_t *heap = run->ready;
    int64_t at = run->ready_count++;
    while (at > 0 && ready_before(run, row, heap[(at - 1) / 2])) {
        heap[at] = heap[(at - 1) / 2];
        at = (at - 1) / 2;
    }
    heap[at] = row;
}

static int64_t pop_ready(Run *run) {
    int64_t *heap = run->ready;
    int64_t top = heap[0], last = heap[--run->ready_count], at = 0;
    for (;;) {
        int64_t child = 2 * at + 1;
        if (child >= run->ready_count)
            break;
        if (child + 1 < run->ready_count && ready_before(run, heap[child + 1], heap[child]))
            child++;
        if (!ready_before(run, heap[child], last))
            break;
        heap[at] = heap[child];
        at = child;
    }
    heap[at] = last;
    return top;
}

static void fetch_one(Run *run, int64_t slot_index) {
    FetchSlot *slot = &run->slots[slot_index];
    Fetched f = fetch_url(slot->url, slot->sha256, 4);
    pthread_mutex_lock(&run->lock);
    slot->download.bytes = f.bytes;
    slot->download.length = f.length;
    slot->download.error = f.bytes ? NULL : strdup(f.error);
    slot->state = READY;
    for (int64_t k = run->slot_start[slot_index]; k < run->slot_start[slot_index + 1]; k++)
        push_ready(run, run->slot_rows[k]);
    pthread_cond_broadcast(&run->case_ready);
    pthread_mutex_unlock(&run->lock);
}

static void *fetcher(void *argument) {
    Run *run = argument;
    pthread_mutex_lock(&run->lock);
    for (;;) {
        if (run->next_fetch >= run->slot_count)
            break;
        if (run->inflight_fetches >= run->window) {
            pthread_cond_wait(&run->fetch_room, &run->lock);
            continue;
        }
        int64_t slot = run->next_fetch++;
        run->slots[slot].state = FETCHING;
        run->inflight_fetches++;
        pthread_mutex_unlock(&run->lock);
        fetch_one(run, slot);
        pthread_mutex_lock(&run->lock);
    }
    pthread_cond_broadcast(&run->fetch_room);
    pthread_mutex_unlock(&run->lock);
    fetch_thread_cleanup();
    return NULL;
}

static void finish_case(Run *run, int64_t i, char *line, double seconds) {
    pthread_mutex_lock(&run->lock);
    run->results[i] = line;
    run->done_queue[run->done_tail++] = i;
    run->seconds[i] = seconds;
    run->completed++;
    run->errors += strstr(line, "\"state\":\"ERROR\"") != NULL;
    int64_t s = run->row_slot[i];
    if (s >= 0 && --run->slots[s].refs == 0) {
        free(run->slots[s].download.bytes);
        run->slots[s].download.bytes = NULL;
        free((void *)run->slots[s].download.error);
        run->slots[s].download.error = NULL;
        run->inflight_fetches--;
        pthread_cond_signal(&run->fetch_room);
    }
    pthread_cond_signal(&run->result_ready);
    pthread_mutex_unlock(&run->lock);
}

/* The lowest ready case (no head-of-line stall on a slow download). */
static int64_t claim_case(Run *run, Download *download) {
    pthread_mutex_lock(&run->lock);
    while (run->claimed < run->count && run->ready_count == 0)
        pthread_cond_wait(&run->case_ready, &run->lock);
    if (run->claimed >= run->count) {
        pthread_mutex_unlock(&run->lock);
        return -1;
    }
    int64_t i = pop_ready(run);
    if (++run->claimed == run->count)
        pthread_cond_broadcast(&run->case_ready);
    int64_t s = run->row_slot[i];
    *download = s >= 0 ? run->slots[s].download : (Download){NULL, 0, NULL};
    pthread_mutex_unlock(&run->lock);
    return i;
}

static void *worker(void *argument) {
    Run *run = argument;
    for (;;) {
        Download download = {NULL, 0, NULL};
        int64_t i = claim_case(run, &download);
        if (i < 0)
            return NULL;
        double start = now_seconds();
        profile_reset();
        parallel_enter();
        char *line = run_case(run->settings, run->rows[i], &download);
        parallel_leave();
        profile_read(run->stages + i * PROFILE_STAGES);
        finish_case(run, i, line, now_seconds() - start);
    }
}

static void write_in_order(Run *run, FILE *out) {
    int64_t written = 0;
    pthread_mutex_lock(&run->lock);
    while (written < run->count) {
        while (written < run->count && run->results[written]) {
            char *line = run->results[written];
            run->results[written] = NULL;
            pthread_mutex_unlock(&run->lock);
            fprintf(out, "%s\n", line);
            fflush(out);
            free(line);
            written++;
            pthread_mutex_lock(&run->lock);
        }
        if (written < run->count)
            pthread_cond_wait(&run->result_ready, &run->lock);
    }
    pthread_mutex_unlock(&run->lock);
}

/* Under --resume, flush every finished case immediately so completed work survives VM restarts
   and un-interleaved manifests never buffer results in RAM. */
static void write_streaming(Run *run, FILE *out) {
    int64_t written = 0;
    pthread_mutex_lock(&run->lock);
    while (written < run->count) {
        while (run->done_head < run->done_tail) {
            int64_t idx = run->done_queue[run->done_head++];
            char *line = run->results[idx];
            run->results[idx] = NULL;
            pthread_mutex_unlock(&run->lock);
            fprintf(out, "%s\n", line);
            fflush(out);
            free(line);
            written++;
            pthread_mutex_lock(&run->lock);
        }
        if (written < run->count)
            pthread_cond_wait(&run->result_ready, &run->lock);
    }
    pthread_mutex_unlock(&run->lock);
}

static Json **read_manifest(const char *path, int64_t *count) {
    size_t length = 0;
    char *text = (char *)read_file(path, &length);
    int64_t capacity = 1024, n = 0;
    Json **rows = malloc(sizeof(Json *) * (size_t)capacity);
    for (char *line = strtok(text, "\n"); line; line = strtok(NULL, "\n")) {
        if (strspn(line, " \t\r") == strlen(line))
            continue;
        if (n == capacity) {
            capacity *= 2;
            Json **grown = realloc(rows, sizeof(Json *) * (size_t)capacity);
            kx_require(grown != NULL, "out of memory reading the manifest");
            rows = grown;
        }
        rows[n] = json_parse(line, strlen(line));
        kx_require(json_get(rows[n], "case_id") != NULL, "manifest row without case_id");
        n++;
    }
    *count = n;
    return rows;
}

static void write_stages(JsonOut *out, const Run *run) {
    jo_key(out, "stage_seconds");
    jo_begin_object(out);
    double *column = calloc((size_t)run->count + 1, sizeof(double));
    kx_require(column != NULL, "out of memory writing the log");
    for (int s = 0; s < PROFILE_STAGES; s++) {
        for (int64_t i = 0; i < run->count; i++)
            column[i] = run->stages[i * PROFILE_STAGES + s];
        jo_key(out, PROFILE_NAMES[s]);
        jo_doubles(out, column, run->count);
    }
    free(column);
    jo_end_object(out);
}

/* GPU calls and CPU fallbacks by kind; a zero MAD falls back by design (the CPU's rule). */
static void write_gpu_tallies(JsonOut *out) {
    const char *keys[2] = {"gpu_calls", "gpu_fallbacks"};
    for (int which = 0; which < 2; which++) {
        jo_key(out, keys[which]);
        jo_begin_object(out);
        for (int k = 0; k < GPU_KINDS; k++)
            jo_field_int(out, gpu_kind_name((GpuKind)k),
                which ? gpu_fallbacks((GpuKind)k) : gpu_calls((GpuKind)k));
        jo_end_object(out);
    }
    int64_t fell = 0;
    for (int k = 0; k < GPU_KINDS; k++)
        fell += k == GPU_ZERO_MAD ? 0 : gpu_fallbacks((GpuKind)k);
    if (fell)
        fprintf(stderr,
            "survey: %lld GPU calls fell back to the CPU (%lld whitening calls on a zero MAD); "
            "see gpu_fallbacks in the log\n",
            (long long)fell, (long long)gpu_calls(GPU_ZERO_MAD));
}

static void write_log(const Run *run, const Options *o, double wall) {
    JsonOut out;
    jo_init(&out);
    jo_begin_object(&out);
    jo_field_string(&out, "manifest", o->manifest);
    jo_field_string(&out, "output", o->output);
    jo_field_int(&out, "scheduled_cases", run->count);
    jo_field_int(&out, "completed_cases", run->completed);
    if (run->resumed > 0)
        jo_field_int(&out, "resumed_cases", run->resumed);
    jo_field_int(&out, "error_cases", run->errors);
    jo_field_int(&out, "workers", o->workers);
    jo_field_int(&out, "fetchers", o->fetchers);
    jo_field_string(&out, "gpu", gpu_name());
    write_gpu_tallies(&out);
    jo_field_double(&out, "wall_seconds", wall);
    jo_key(&out, "case_seconds");
    jo_doubles(&out, run->seconds, run->count);
    write_stages(&out, run);
    jo_end_object(&out);
    FILE *file = fopen(o->log, "w");
    kx_require(file != NULL, "cannot write %s", o->log);
    fprintf(file, "%s\n", out.data);
    fclose(file);
    jo_free(&out);
}

_Noreturn static void usage(void) {
    fprintf(stderr,
        "usage: survey [--resume] [--data DIR] [--workers N] [--fetchers N] [--threads N] "
        "MANIFEST OUT.jsonl LOG.json\n");
    exit(2);
}

static int count_option(const char *text) {
    char *end = NULL;
    long value = strtol(text, &end, 10);
    if (end == text || *end != 0 || value < 1 || value > 4096)
        usage();
    return (int)value;
}

static void positional(Options *o, int *seen, char *value) {
    const char **slots[] = {&o->manifest, &o->output, &o->log};
    if (*seen >= 3)
        usage();
    *slots[*seen] = value;
    *seen += 1;
}

static int cpu_budget(void) {
    int online = (int)sysconf(_SC_NPROCESSORS_ONLN);
    FILE *file = fopen("/sys/fs/cgroup/cpu.max", "r");
    char line[64] = {0};
    bool read = file && fgets(line, sizeof(line), file);
    if (file)
        fclose(file);
    char *end = line;
    long long quota = read ? strtoll(line, &end, 10) : 0;
    long long period = end != line ? strtoll(end, NULL, 10) : 0;
    if (quota <= 0 || period <= 0)
        return online;
    int budget = (int)(quota / period);
    return budget >= 1 && budget < online ? budget : online;
}

static Options parse_options(int argc, char **argv) {
    int cpus = cpu_budget();
    Options o = {NULL, NULL, NULL, "data", cpus, 16, cpus, false};
    int seen = 0;
    for (int i = 1; i < argc; i++) {
        bool has_value = i + 1 < argc;
        if (strcmp(argv[i], "--resume") == 0)
            o.resume = true;
        else if (strcmp(argv[i], "--data") == 0 && has_value)
            o.data_dir = argv[++i];
        else if (strcmp(argv[i], "--workers") == 0 && has_value)
            o.workers = count_option(argv[++i]);
        else if (strcmp(argv[i], "--fetchers") == 0 && has_value)
            o.fetchers = count_option(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && has_value)
            o.threads = count_option(argv[++i]);
        else
            positional(&o, &seen, argv[i]);
    }
    if (seen != 3)
        usage();
    return o;
}

static uint64_t hash_str(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        h = (h ^ *p) * 1099511628211ULL;
    return h;
}

typedef struct {
    char **keys;
    uint64_t cap;
    int64_t count;
} StrSet;

static void strset_init(StrSet *s, int64_t hint) {
    uint64_t cap = 16;
    while (cap < (uint64_t)hint * 2 + 16)
        cap *= 2;
    s->keys = calloc(cap, sizeof(char *));
    kx_require(s->keys != NULL, "out of memory resuming output");
    s->cap = cap;
    s->count = 0;
}

static void strset_free(StrSet *s) {
    for (uint64_t i = 0; i < s->cap; i++)
        free(s->keys[i]);
    free(s->keys);
    s->keys = NULL;
    s->cap = 0;
    s->count = 0;
}

static bool strset_has(const StrSet *s, const char *key) {
    uint64_t mask = s->cap - 1, pos = hash_str(key) & mask;
    while (s->keys[pos]) {
        if (strcmp(s->keys[pos], key) == 0)
            return true;
        pos = (pos + 1) & mask;
    }
    return false;
}

static void strset_grow(StrSet *s) {
    uint64_t new_cap = s->cap * 2, mask = new_cap - 1;
    char **keys = calloc(new_cap, sizeof(char *));
    kx_require(keys != NULL, "out of memory resuming output");
    for (uint64_t i = 0; i < s->cap; i++) {
        if (!s->keys[i])
            continue;
        uint64_t pos = hash_str(s->keys[i]) & mask;
        while (keys[pos])
            pos = (pos + 1) & mask;
        keys[pos] = s->keys[i];
    }
    free(s->keys);
    s->keys = keys;
    s->cap = new_cap;
}

static bool strset_add(StrSet *s, const char *key) {
    if ((uint64_t)(s->count + 1) * 2 >= s->cap)
        strset_grow(s);
    uint64_t mask = s->cap - 1, pos = hash_str(key) & mask;
    while (s->keys[pos]) {
        if (strcmp(s->keys[pos], key) == 0)
            return false;
        pos = (pos + 1) & mask;
    }
    s->keys[pos] = strdup(key);
    kx_require(s->keys[pos] != NULL, "out of memory resuming output");
    s->count++;
    return true;
}

/* Match a complete output line: starts with {"case_id":"... and ends with
   ,"state":"COMPLETE"}\n. Drops truncated lines and ERROR rows so they retry on resume. */
static bool complete_case_id(const char *line, size_t len, char *id, size_t id_size) {
    static const char PREFIX[] = "{\"case_id\":\"";
    static const char SUFFIX[] = ",\"state\":\"COMPLETE\"}";
    size_t plen = sizeof(PREFIX) - 1, slen = sizeof(SUFFIX) - 1;
    if (len == 0 || line[len - 1] != '\n')
        return false;
    len--;
    if (len > 0 && line[len - 1] == '\r')
        len--;
    if (len < plen + slen + 1 || memcmp(line, PREFIX, plen) != 0 ||
        memcmp(line + len - slen, SUFFIX, slen) != 0)
        return false;
    size_t n = 0;
    for (size_t p = plen; p < len - slen; p++) {
        if (line[p] == '"') {
            id[n] = 0;
            return n > 0;
        }
        if (line[p] == '\\') {
            p++;
            if (p >= len - slen)
                return false;
        }
        if (n + 1 >= id_size)
            return false;
        id[n++] = line[p];
    }
    return false;
}

static int64_t resume_output(const char *path, Json **rows, int64_t *count) {
    FILE *in = fopen(path, "rb");
    if (!in)
        return 0;
    size_t path_len = strlen(path);
    char *tmp_path = malloc(path_len + 16);
    kx_require(tmp_path != NULL, "out of memory resuming output");
    snprintf(tmp_path, path_len + 16, "%s.resume.tmp", path);
    FILE *tmp = fopen(tmp_path, "wb");
    kx_require(tmp != NULL, "cannot write %s", tmp_path);
    StrSet done;
    strset_init(&done, *count);
    char *buf = NULL;
    size_t cap = 0;
    ssize_t got = 0;
    char id[512];
    while ((got = getline(&buf, &cap, in)) > 0) {
        if (complete_case_id(buf, (size_t)got, id, sizeof(id)) && strset_add(&done, id))
            kx_require(
                fwrite(buf, 1, (size_t)got, tmp) == (size_t)got, "cannot write %s", tmp_path);
    }
    free(buf);
    fclose(in);
    kx_require(fflush(tmp) == 0 && fsync(fileno(tmp)) == 0 && fclose(tmp) == 0, "cannot flush %s",
        tmp_path);
    kx_require(rename(tmp_path, path) == 0, "cannot replace %s", path);
    free(tmp_path);
    int64_t kept = 0;
    for (int64_t i = 0; i < *count; i++)
        if (!strset_has(&done, json_string(rows[i], "case_id")))
            rows[kept++] = rows[i];
    int64_t resumed = *count - kept;
    *count = kept;
    strset_free(&done);
    if (resumed > 0)
        fprintf(stderr, "survey: resumed %lld completed cases from %s (%lld remaining)\n",
            (long long)resumed, path, (long long)kept);
    return resumed;
}

static bool same_slot(const FetchSlot *slot, const char *url, const char *sha256) {
    if (strcmp(slot->url, url) != 0)
        return false;
    return (!slot->sha256 && !sha256) ||
        (slot->sha256 && sha256 && strcmp(slot->sha256, sha256) == 0);
}

static int64_t find_or_add_slot(
    Run *run, int64_t *buckets, uint64_t mask, const char *url, const char *sha256) {
    uint64_t pos = hash_str(url) & mask;
    for (;;) {
        int64_t s = buckets[pos];
        if (s < 0) {
            s = run->slot_count++;
            run->slots[s] = (FetchSlot){url, sha256, {NULL, 0, NULL}, WAITING, 1};
            buckets[pos] = s;
            return s;
        }
        if (same_slot(&run->slots[s], url, sha256)) {
            run->slots[s].refs++;
            return s;
        }
        pos = (pos + 1) & mask;
    }
}

static void build_fetch_slots(Run *run) {
    run->slots = calloc((size_t)run->count + 1, sizeof(FetchSlot));
    run->row_slot = calloc((size_t)run->count + 1, sizeof(int64_t));
    uint64_t size = 16;
    while (size < (uint64_t)run->count * 2 + 16)
        size *= 2;
    int64_t *buckets = malloc(sizeof(int64_t) * size);
    kx_require(run->slots && run->row_slot && buckets, "out of memory preparing downloads");
    for (uint64_t i = 0; i < size; i++)
        buckets[i] = -1;
    for (int64_t i = 0; i < run->count; i++) {
        const Json *url = json_get(run->rows[i], "url");
        if (!url || url->kind != JSON_STRING) {
            run->row_slot[i] = -1;
            continue;
        }
        const Json *sha = json_get(run->rows[i], "sha256");
        run->row_slot[i] =
            find_or_add_slot(run, buckets, size - 1, url->text, sha ? sha->text : NULL);
    }
    free(buckets);
    run->slot_start = calloc((size_t)run->slot_count + 1, sizeof(int64_t));
    run->slot_rows = calloc((size_t)run->count + 1, sizeof(int64_t));
    run->ready = calloc((size_t)run->count + 1, sizeof(int64_t));
    kx_require(
        run->slot_start && run->slot_rows && run->ready, "out of memory preparing downloads");
    for (int64_t i = 0; i < run->count; i++)
        if (run->row_slot[i] >= 0)
            run->slot_start[run->row_slot[i] + 1]++;
    for (int64_t s = 0; s < run->slot_count; s++)
        run->slot_start[s + 1] += run->slot_start[s];
    int64_t *fill = calloc((size_t)run->slot_count + 1, sizeof(int64_t));
    kx_require(fill != NULL, "out of memory preparing downloads");
    for (int64_t i = 0; i < run->count; i++) {
        int64_t s = run->row_slot[i];
        if (s < 0)
            run->ready[run->ready_count++] = i;
        else
            run->slot_rows[run->slot_start[s] + fill[s]++] = i;
    }
    free(fill);
}

static Run make_run(
    const Settings *settings, Json **rows, int64_t count, int64_t resumed, const Options *o) {
    Run run;
    memset(&run, 0, sizeof(run));
    run.settings = settings;
    run.count = count;
    run.resumed = resumed;
    run.rows = rows;
    build_fetch_slots(&run);
    run.results = calloc((size_t)count + 1, sizeof(char *));
    run.done_queue = calloc((size_t)count + 1, sizeof(int64_t));
    run.seconds = calloc((size_t)count + 1, sizeof(double));
    run.stages = calloc(((size_t)count + 1) * PROFILE_STAGES, sizeof(double));
    kx_require(
        run.results && run.done_queue && run.seconds && run.stages, "out of memory starting run");
    run.window = 2 * (int64_t)o->workers + (int64_t)o->fetchers;
    if (run.window < 24)
        run.window = 24;
    pthread_mutex_init(&run.lock, NULL);
    pthread_cond_init(&run.fetch_room, NULL);
    pthread_cond_init(&run.case_ready, NULL);
    pthread_cond_init(&run.result_ready, NULL);
    return run;
}

int main(int argc, char **argv) {
    Options o = parse_options(argc, argv);
    fetch_global_init();
    parallel_init(o.threads);
    if (gpu_wanted() && gpu_install())
        fold_set_backend(screen_search);
    Settings settings = settings_load(o.data_dir);
    int64_t count = 0;
    Json **rows = read_manifest(o.manifest, &count);
    int64_t resumed = o.resume ? resume_output(o.output, rows, &count) : 0;
    Run run = make_run(&settings, rows, count, resumed, &o);
    FILE *out = fopen(o.output, o.resume ? "a" : "w");
    kx_require(out != NULL, "cannot write %s", o.output);
    double start = now_seconds();
    if (count > 0) {
        pthread_t *threads = calloc((size_t)o.workers + (size_t)o.fetchers, sizeof(pthread_t));
        kx_require(threads != NULL, "out of memory starting threads");
        for (int i = 0; i < o.fetchers; i++)
            pthread_create(&threads[i], NULL, fetcher, &run);
        for (int i = 0; i < o.workers; i++)
            pthread_create(&threads[o.fetchers + i], NULL, worker, &run);
        if (o.resume)
            write_streaming(&run, out);
        else
            write_in_order(&run, out);
        for (int i = 0; i < o.workers + o.fetchers; i++)
            pthread_join(threads[i], NULL);
        free(threads);
    }
    fclose(out);
    write_log(&run, &o, now_seconds() - start);
    return run.errors ? 1 : 0;
}
