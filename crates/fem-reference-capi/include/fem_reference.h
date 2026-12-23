/* fem_reference.h: the kernel's reference evaluator (D-030) for tests of
 * formulation modules. The request and the reply are JSON, described in
 * crates/fem-reference-capi/src/lib.rs.
 */
#ifndef FEM_REFERENCE_H
#define FEM_REFERENCE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 0 and the values, or another number and a message. The reply is
 * freed with fem_reference_free. */
int fem_reference_eval(const char *request, char **reply);
void fem_reference_free(char *reply);

#ifdef __cplusplus
}
#endif
#endif
