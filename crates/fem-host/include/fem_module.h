/* fem_module.h: the T2 C ABI, kernel_api 1.x (D-088, LLD 11).
 *
 * A T2 module is a shared library loaded into the kernel process. It
 * exports one function, named by `symbol` in its manifest (default
 * fem_module_open_v1), which fills a fem_module_v1 table. Every request
 * carries the same method and JSON params as a T1 frame; objects use the
 * same header JSON, with `shm://<segment>/<offset>` references whose
 * segment names match the `name` of a fem_buffer.
 *
 * Return codes: 0 = ok; anything else = error, with `out->json` holding
 * an ErrorObject (or NULL).
 *
 * Memory: a fem_result filled by the module belongs to the module until the
 * kernel hands it back with free_result. A fem_result filled by the kernel
 * (service, batch) is valid until the module calls host->free_result or
 * the module call ends.
 *
 * Threads: only the thread that runs `call` may use the functions of
 * fem_host_api, except is_cancelled. The kernel refuses any other thread
 * (service, batch and alloc return an error) and the call then fails with
 * host.wrong_thread. What a module returned belongs to the kernel: it must
 * not write to it after `call` has returned.
 *
 * Versions: both tables begin with abi_version and struct_size, at the same
 * place in every version, so each side can tell a table of another version
 * before it reads the rest. Any change of a struct or a function here is a
 * new FEM_ABI_VERSION. Before the kernel calls fem_module_open_v1 it writes
 * its own version and size into the module's table; a module of another
 * version writes only its abi_version there and returns 0, and the kernel
 * says what does not fit.
 */
#ifndef FEM_MODULE_H
#define FEM_MODULE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FEM_ABI_VERSION 2u

typedef struct fem_buffer {
    const char *name;   /* segment name, as in shm:// references */
    uint8_t    *ptr;
    size_t      len;
    int32_t     writable; /* 0: an input; never write through it */
} fem_buffer;

typedef struct fem_result {
    const char       *json;
    /* From the kernel: the segments the JSON refers to. The kernel does not
     * read those of a module: what a module returns is in buffers of
     * host->alloc, or in its inputs, and the JSON names them. Leave it NULL. */
    const fem_buffer *bufs;
    size_t            nbufs;
    void             *owner;  /* for whoever filled it */
} fem_result;

typedef struct fem_host_api {
    uint32_t abi_version;     /* = FEM_ABI_VERSION */
    uint32_t struct_size;     /* = sizeof(fem_host_api) */
    void    *cx;              /* pass back unchanged */
    int  (*service)(void *cx, const char *name, const char *args_json, fem_result *out);
    int  (*batch)(void *cx, const char *batch_json, fem_result *out);
    int  (*alloc)(void *cx, size_t bytes, fem_buffer *out);
    void (*log)(void *cx, int32_t level, const char *msg); /* 0 error .. 4 trace */
    void (*free_result)(void *cx, fem_result *r);
    /* 1 when this call should stop: its deadline has passed, or the user
     * stopped the run. Nothing can end a T2 module from outside, so a long
     * loop asks this at least every second or so and then returns an error
     * `runtime.cancelled` (D-098). Cheap; any thread may ask while the call
     * runs. */
    int  (*is_cancelled)(void *cx);
} fem_host_api;

typedef struct fem_module_v1 {
    uint32_t abi_version;     /* = FEM_ABI_VERSION */
    uint32_t struct_size;     /* = sizeof(fem_module_v1) */
    void    *state;
    int  (*call)(void *state, const fem_host_api *host, const char *method,
                 const char *params_json, const fem_buffer *bufs, size_t nbufs,
                 fem_result *out);
    void (*free_result)(void *state, fem_result *r);
    void (*close)(void *state);
} fem_module_v1;

/* Exported by the module. Returns 0 on success. */
int fem_module_open_v1(fem_module_v1 *out);

#ifdef __cplusplus
}
#endif
#endif
