# Crate layers

The kernel is split into 20 crates in 7 layers. A crate may only depend on
crates in a lower layer, so the build always goes bottom-up and there are no
cycles. Every crate except `fem-quadrature` also depends
on `fem-ids`.

| Layer | Crates | Depends on (besides fem-ids) |
|---|---|---|
| B Base | fem-ids | nothing |
| L0 Foundations | fem-units, fem-schema, fem-runtime, fem-shm, fem-quadrature | nothing |
| L1 Data model | fem-pxf | units, schema, shm |
| | fem-mesh | units, schema, runtime, shm, pxf |
| L2 Core data and I/O | fem-store | schema, runtime, shm, pxf, mesh |
| | fem-transport | schema, runtime, shm, pxf |
| | fem-space | units, schema, runtime, shm, pxf, mesh |
| | fem-form | units, schema, runtime, shm, pxf |
| | fem-fixtures | units, shm, pxf, mesh |
| L3 Kernel services | fem-host | units, schema, runtime, shm, pxf, mesh, transport, space, form |
| | fem-assembly | units, quadrature, runtime, shm, pxf, mesh, space, form |
| L4 Orchestration | fem-plan | units, schema, pxf, mesh, form, host |
| | fem-exec (above fem-plan) | units, schema, runtime, shm, pxf, mesh, store, space, form, host, assembly, plan (transport: test-module binary only) |
| | fem-tools | schema, runtime, shm, pxf, host |
| | fem-conform (above fem-exec) | units, schema, quadrature, shm, pxf, mesh, space, form, fixtures, host, assembly, plan, exec |
| L5 Entry | fem-cli (the `fem` binary) | schema, host, exec, tools, conform (mesh, pxf, shm, space, transport, units: test-module binary only) |

Some edges exist because a crate implements a trait defined lower down:
fem-store implements the shm `ReleaseHook`, fem-host and fem-exec implement the
shm `LeaseArbiter`, fem-host implements the form `LocalKernel` and `OpEval` and
the space `Element`, and fem-exec implements the host `ServiceProvider`.
fem-host does not depend on fem-store: it hands checked outputs back to
fem-exec, which owns the store (its API is scheduler-thread only, LLD 7).
fem-assembly does not depend on fem-store either: an `AssemblyPlan` states the
scratch bytes one block needs, and fem-exec reserves them.

Layer L4 follows the phases of a run (D-129): fem-plan loads, resolves, checks
and lowers a problem without running a module, fem-exec executes the plan and
reports. fem-tools holds the commands that run no problem, so that a run does
not pull in their dependencies (gix); `fem replay` is one of them: it makes
kept calls again through fem-host, without the plan. fem-conform tests modules (LLD 13b): its
suites call them through fem-host and run small problems through fem-exec.

fem-fixtures is data: the meshes, forms, exact solutions and systems that the
suites, the SDKs and the examples share. No crate on the path of a run depends
on it.

Outside the layers sit the reference modules in `modules/` and the crate they
share, `fem-module-rt` (depends on fem-ids and fem-schema only). They are
loaded through the C ABI like any other module, so no kernel crate depends on
them. A module may use fem-units, fem-mesh, fem-space and
fem-quadrature (`fem.ref.gauss`) as plain libraries.

`fem-units-capi` (depends on fem-units only) is fem-units behind a C interface
for the C++ SDK, and `sdk/python` holds `fem-sdk-python` (fem-units only), the
same units as a Python extension. `fem-reference-capi` (fem-form and fem-units)
is the reference evaluator behind a C interface, with which the C++ SDK checks
formulation modules in tests. No kernel crate depends on any of them.

`unsafe` code is denied workspace-wide and allowed only in fem-shm,
fem-transport, fem-units-capi, fem-reference-capi, fem-host's `abi` module (the T2 loader, D-019, D-088) and
fem-module-rt's `abi` and `testing` modules (the other side of it), each use with a `// SAFETY:` comment. The test modules (`src/bin`) may use it to
stand in for SDK code.
