/* A T2 test module for fem-host's tests: `scale` (y = 2x + 1, like the
 * Rust test module), `tamper` (writes into its input),
 * `wait` (runs until it is cancelled), `meet` (waits for another thread
 * in the same operation), `late` (writes into what `scale` returned),
 * `stray` (its own thread asks the kernel) and `kernel.eval`
 * (a mass-matrix kernel; build with -DSCALE=1.01 for a wrong one). */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fem_module.h"

#ifndef SCALE
#define SCALE 1.0
#endif

/* A module of another ABI: its version, and bytes missing in its table. */
#ifndef ABI
#define ABI FEM_ABI_VERSION
#endif
#ifndef SHORT
#define SHORT 0
#endif

static long num_after(const char *s, const char *key) {
    const char *p = strstr(s, key);
    return p ? strtol(p + strlen(key), NULL, 10) : -1;
}

static const fem_buffer *buf_named(const fem_buffer *b, size_t n, const char *name, size_t len) {
    for (size_t i = 0; i < n; i++)
        if (strlen(b[i].name) == len && strncmp(b[i].name, name, len) == 0) return &b[i];
    return NULL;
}

/* The values array of input `port`: segment buffer and offset. */
static double *input(const char *params, const char *port, const fem_buffer *bufs, size_t nbufs, long *count) {
    char key[64];
    snprintf(key, sizeof key, "\"%s\":", port);
    const char *p = strstr(params, key);
    if (!p) return NULL;
    long nbytes = num_after(p, "\"nbytes\":");
    const char *r = strstr(p, "\"ref\":\"shm://");
    if (!r || nbytes < 0) return NULL;
    r += strlen("\"ref\":\"shm://");
    const char *slash = strchr(r, '/');
    const fem_buffer *b = buf_named(bufs, nbufs, r, (size_t)(slash - r));
    if (!b) return NULL;
    long off = strtol(slash + 1, NULL, 10);
    *count = nbytes / 8;
    return (double *)(b->ptr + off);
}

static char *dup(const char *s) {
    char *d = malloc(strlen(s) + 1);
    strcpy(d, s);
    return d;
}

/* What `scale` returned last. */
static double *last;

static void *stray(void *arg) {
    const fem_host_api *host = arg;
    fem_result r;
    fem_buffer b;
    memset(&r, 0, sizeof r);
    host->log(host->cx, 2, "from another thread");
    int rc = host->service(host->cx, "core.memory.alloc", "{\"bytes\":8}", &r);
    int named = r.json != NULL && strstr(r.json, "host.wrong_thread") != NULL;
    host->free_result(host->cx, &r);
    int refused = host->alloc(host->cx, 8, &b);
    host->is_cancelled(host->cx);
    return rc != 0 && named && refused ? arg : NULL;
}

static int call(void *state, const fem_host_api *host, const char *method, const char *params,
                const fem_buffer *bufs, size_t nbufs, fem_result *out) {
    (void)state;
    memset(out, 0, sizeof *out);
    if (strcmp(method, "kernel.eval") == 0) {
        long nc = num_after(params, "\"n_cells\":"), nq = num_after(params, "\"n_qp\":");
        long nd = num_after(params, "\"ndofs\":");
        const fem_buffer *w = buf_named(bufs, nbufs, "qweights", 8);
        const fem_buffer *phi = buf_named(bufs, nbufs, "basis0.values", 13);
        const fem_buffer *dj = buf_named(bufs, nbufs, "geom.detj", 9);
        const fem_buffer *o = buf_named(bufs, nbufs, "out", 3);
        if (!w || !phi || !dj || !o) { out->json = dup("{\"code\":\"host.module_error\",\"category\":\"internal\",\"message\":\"missing buffer\"}"); return 1; }
        const double *W = (const double *)w->ptr, *P = (const double *)phi->ptr, *D = (const double *)dj->ptr;
        double *M = (double *)o->ptr;
        for (long c = 0; c < nc; c++)
            for (long a = 0; a < nd; a++)
                for (long b = 0; b < nd; b++) {
                    double s = 0;
                    for (long q = 0; q < nq; q++) s += W[q] * D[c * nq + q] * P[q * nd + a] * P[q * nd + b];
                    M[(c * nd + a) * nd + b] = s * SCALE;
                }
        out->json = dup("{}");
        return 0;
    }
    if (strcmp(method, "run") != 0) { out->json = dup("{}"); return 0; }
    long n = 0;
    double *x = input(params, "x", bufs, nbufs, &n);
    if (strstr(params, "\"operation\":\"tamper\"")) {
        if (x) x[0] += 1.0;
        out->json = dup("{}");
        return 0;
    }
    if (strstr(params, "\"operation\":\"late\"")) {
        if (last) last[0] += 1.0;
        out->json = dup("{}");
        return 0;
    }
    if (strstr(params, "\"operation\":\"stray\"")) {
        pthread_t t;
        void *ok = NULL;
        pthread_create(&t, NULL, stray, (void *)host);
        pthread_join(t, &ok);
        out->json = dup(ok ? "{}" : "{\"code\":\"host.module_error\",\"category\":\"internal\",\"message\":\"answered\"}");
        return ok ? 0 : 1;
    }
    if (strstr(params, "\"operation\":\"wait\"")) { /* until it is told to stop */
        while (!host->is_cancelled(host->cx)) {}
        out->json = dup("{\"code\":\"runtime.cancelled\",\"category\":\"timeout_cancelled\",\"message\":\"stopped\"}");
        return 1;
    }
    if (strstr(params, "\"operation\":\"meet\"")) {
        static int here;
        int met = __atomic_add_fetch(&here, 1, __ATOMIC_SEQ_CST) >= 2;
        while (!met && !host->is_cancelled(host->cx)) met = __atomic_load_n(&here, __ATOMIC_SEQ_CST) >= 2;
        out->json = dup(met ? "{\"met\":true}" : "{\"met\":false}");
        return 0;
    }
    if (!x) { out->json = dup("{\"code\":\"host.module_error\",\"category\":\"invalid_input\",\"message\":\"no input x\"}"); return 1; }
    fem_buffer y;
    if (host->alloc(host->cx, (size_t)n * 8, &y) != 0) return 1;
    double *Y = (double *)y.ptr;
    for (long i = 0; i < n; i++) Y[i] = 2.0 * x[i] + 1.0;
    last = Y;
    host->log(host->cx, 2, "scaled in T2");
    char *j = malloc(1024);
    snprintf(j, 1024,
             "{\"outputs\":{\"y\":{\"type\":\"Vector\",\"schema\":\"1.0\",\"header\":{\"pxf_version\":\"1.0\","
             "\"type\":\"Vector\",\"schema\":\"Vector/1.0\",\"meta\":{},\"arrays\":{\"values\":{\"dtype\":\"f64\","
             "\"shape\":[%ld],\"unit\":\"1\",\"ref\":\"shm://%s/0\",\"nbytes\":%ld}}}}}}",
             n, y.name, n * 8);
    out->json = j;
    return 0;
}

static void free_result(void *state, fem_result *r) {
    (void)state;
    free((void *)r->json);
    r->json = NULL;
}

static void close_module(void *state) { (void)state; }

int fem_module_open_v1(fem_module_v1 *out) {
    out->abi_version = ABI;
    out->struct_size = sizeof *out - SHORT;
    out->state = NULL;
    out->call = call;
    out->free_result = free_result;
    out->close = close_module;
    return 0;
}
