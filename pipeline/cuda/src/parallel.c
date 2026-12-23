#include "parallel.h"

#include "kx.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>

typedef struct {
    ParallelBody body;
    void *context;
    int64_t count;
    atomic_llong next;
    atomic_bool failed;
    int64_t failed_index;
    pthread_mutex_t lock;
    char message[512];
} Job;

typedef struct Crew Crew;

typedef struct Helper {
    Crew *crew;
    int worker;
    int64_t current;
    struct Helper *next;
} Helper;

struct Crew {
    Job job;
    int most;
    int started;
    int finished;
    int64_t current;
    pthread_cond_t done;
    Helper *roles;
};

static atomic_int available;
static _Thread_local bool is_pool_helper;
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_wake = PTHREAD_COND_INITIALIZER;
static Helper *queue_head;
static Helper *queue_tail;

void parallel_enter(void) {
    if (!is_pool_helper)
        atomic_fetch_sub(&available, 1);
}

void parallel_leave(void) {
    if (!is_pool_helper)
        atomic_fetch_add(&available, 1);
}

static int parallel_reserve(int wanted) {
    int have = atomic_load(&available);
    while (have > 0 && wanted > 0) {
        int take = have < wanted ? have : wanted;
        if (atomic_compare_exchange_weak(&available, &have, have - take))
            return take;
    }
    return 0;
}

static void drain(Job *job, int worker, int64_t *current) {
    while (!atomic_load(&job->failed)) {
        int64_t index = atomic_fetch_add(&job->next, 1);
        if (index >= job->count)
            return;
        *current = index;
        job->body(job->context, index, worker);
    }
}

/* Every index below a failed one was claimed and runs to its end, so the lowest failure is the
   one a sequential loop would meet first. */
static void fail_job(Job *job, const char *message, int64_t index) {
    pthread_mutex_lock(&job->lock);
    if (!atomic_load(&job->failed) || index < job->failed_index) {
        snprintf(job->message, sizeof(job->message), "%s", message);
        job->failed_index = index;
        atomic_store(&job->failed, true);
    }
    pthread_mutex_unlock(&job->lock);
}

static Helper *next_helper(void) {
    pthread_mutex_lock(&pool_lock);
    while (!queue_head)
        pthread_cond_wait(&pool_wake, &pool_lock);
    Helper *helper = queue_head;
    queue_head = helper->next;
    if (!queue_head)
        queue_tail = NULL;
    pthread_mutex_unlock(&pool_lock);
    return helper;
}

static void finish_helper(Crew *crew) {
    pthread_mutex_lock(&pool_lock);
    crew->finished++;
    pthread_cond_signal(&crew->done);
    pthread_mutex_unlock(&pool_lock);
}

static void serve(Helper *helper) {
    jmp_buf fail;
    Scope scope;
    kx_scope_begin(&scope, &fail);
    if (setjmp(fail) == 0)
        drain(&helper->crew->job, helper->worker, &helper->current);
    else
        fail_job(&helper->crew->job, scope.message, helper->current);
    kx_scope_end(&scope);
    finish_helper(helper->crew);
}

static void *pool_main(void *unused) {
    (void)unused;
    is_pool_helper = true;
    for (;;)
        serve(next_helper());
    return NULL;
}

void parallel_init(int threads) {
    atomic_store(&available, threads);
    for (int k = 0; k < threads; k++) {
        pthread_t thread;
        kx_require(pthread_create(&thread, NULL, pool_main, NULL) == 0, "cannot start threads");
        pthread_detach(thread);
    }
}

static void enqueue(Helper *helper) {
    pthread_mutex_lock(&pool_lock);
    helper->next = NULL;
    if (queue_tail)
        queue_tail->next = helper;
    else
        queue_head = helper;
    queue_tail = helper;
    pthread_cond_signal(&pool_wake);
    pthread_mutex_unlock(&pool_lock);
}

static void hire(Crew *crew) {
    int64_t unclaimed = crew->job.count - atomic_load(&crew->job.next);
    int64_t room = crew->most - crew->started;
    int take = parallel_reserve((int)(unclaimed < room ? unclaimed : room));
    for (int k = 0; k < take; k++) {
        Helper *role = &crew->roles[crew->started];
        *role = (Helper){crew, crew->started + 1, -1, NULL};
        crew->started++;
        enqueue(role);
    }
}

static void lead(Crew *crew) {
    Job *job = &crew->job;
    while (!atomic_load(&job->failed)) {
        int64_t index = atomic_fetch_add(&job->next, 1);
        if (index >= job->count)
            return;
        hire(crew);
        crew->current = index;
        job->body(job->context, index, 0);
    }
}

static void lead_here(Crew *crew) {
    Scope *scope = kx_scope();
    if (!scope) {
        lead(crew);
        return;
    }
    jmp_buf here;
    jmp_buf *saved = scope->fail;
    scope->fail = &here;
    if (setjmp(here) == 0)
        lead(crew);
    else
        fail_job(&crew->job, scope->message, crew->current);
    scope->fail = saved;
}

static void wait_helpers(Crew *crew) {
    pthread_mutex_lock(&pool_lock);
    while (crew->finished < crew->started)
        pthread_cond_wait(&crew->done, &pool_lock);
    pthread_mutex_unlock(&pool_lock);
}

void parallel_run(int most, int64_t count, ParallelBody body, void *context) {
    Crew crew = {
        .job = {.body = body, .context = context, .count = count}, .most = most > 0 ? most : 0};
    atomic_init(&crew.job.next, 0);
    atomic_init(&crew.job.failed, false);
    pthread_mutex_init(&crew.job.lock, NULL);
    pthread_cond_init(&crew.done, NULL);
    crew.roles = kx_alloc(sizeof(Helper) * (size_t)(crew.most + 1));
    lead_here(&crew);
    wait_helpers(&crew);
    atomic_fetch_add(&available, crew.started);
    pthread_cond_destroy(&crew.done);
    pthread_mutex_destroy(&crew.job.lock);
    if (atomic_load(&crew.job.failed))
        kx_fail("%s", crew.job.message);
}
