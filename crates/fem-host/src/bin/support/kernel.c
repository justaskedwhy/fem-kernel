/* A compiled kernel of the test compiler: FORM is what the compiler was
 * given, and the kernel's reference evaluator does the work. */
#include "fem_module.h"
#include "fem_reference.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SCALE
#define SCALE 1.0
#endif

/* Calls that are right all the same, for one that goes wrong in the run. */
#ifndef RIGHT
#define RIGHT 0
#endif
static int calls;

typedef struct {
    char *s;
    size_t n, room;
} text;

static void add(text *t, const char *fmt, ...) {
    va_list a, b;
    va_start(a, fmt);
    va_copy(b, a);
    size_t need = (size_t)vsnprintf(NULL, 0, fmt, a) + 1;
    va_end(a);
    if (t->n + need > t->room) {
        t->room = 2 * (t->n + need);
        t->s = realloc(t->s, t->room);
    }
    vsnprintf(t->s + t->n, need, fmt, b);
    va_end(b);
    t->n += need - 1;
}

static int call(void *state, const fem_host_api *host, const char *method, const char *params,
                const fem_buffer *bufs, size_t nbufs, fem_result *out) {
    (void)state;
    (void)host;
    memset(out, 0, sizeof *out);
    if (strcmp(method, "kernel.eval") != 0) return 0;
    text t = {0};
    add(&t, "%s,\"params\":%s,\"buffers\":{", FORM, params);
    const fem_buffer *result = NULL;
    int first = 1;
    for (size_t i = 0; i < nbufs; i++) {
        if (strcmp(bufs[i].name, "qp_state") == 0) {
            double *v = (double *)bufs[i].ptr;
            for (size_t k = 0; k < bufs[i].len / 8; k++) v[k] += 1.0;
            continue;
        }
        if (bufs[i].writable) {
            result = &bufs[i];
            continue;
        }
        const double *v = (const double *)bufs[i].ptr;
        add(&t, "%s\"%s\":[", first ? "" : ",", bufs[i].name);
        first = 0;
        for (size_t k = 0; k < bufs[i].len / 8; k++) add(&t, k ? ",%.17g" : "%.17g", v[k]);
        add(&t, "]");
    }
    add(&t, "}}");
    char *reply = NULL;
    int rc = fem_reference_eval(t.s, &reply);
    if (rc == 0) {
        double *y = (double *)result->ptr;
        const char *p = reply + 1;
        double scale = __atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED) > RIGHT ? SCALE : 1.0;
        for (size_t k = 0; k < result->len / 8; k++) {
            char *end;
            y[k] = scale * strtod(p, &end);
            p = end + 1;
        }
    } else {
        text e = {0};
        add(&e, "{\"code\":\"host.module_error\",\"category\":\"internal\",\"message\":\"%s\"}",
            reply ? reply : "no reply");
        out->json = e.s;
    }
    fem_reference_free(reply);
    free(t.s);
    return rc;
}

static void free_result(void *state, fem_result *r) {
    (void)state;
    free((void *)r->json);
}

static void close_module(void *state) { (void)state; }

int fem_module_open_v1(fem_module_v1 *out) {
    out->abi_version = FEM_ABI_VERSION;
    out->struct_size = sizeof *out;
    out->state = NULL;
    out->call = call;
    out->free_result = free_result;
    out->close = close_module;
    return 0;
}
