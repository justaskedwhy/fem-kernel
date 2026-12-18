# Crate layers

The kernel is split into 15 crates in 7 layers. A crate may only depend on
crates in a lower layer, so the build always goes bottom-up and there are no
cycles. Every crate also depends on `fem-ids`.

| Layer | Crates | Depends on (besides fem-ids) |
|---|---|---|
| B Base | fem-ids | nothing |
| L0 Foundations | fem-units, fem-schema, fem-runtime, fem-shm | nothing |
| L1 Data model | fem-pxf | units, schema, shm |
| | fem-mesh | units, schema, runtime, shm, pxf |
| L2 Core data and I/O | fem-store | schema, runtime, shm, pxf, mesh |
| | fem-transport | schema, runtime, shm, pxf |
| | fem-space | units, schema, runtime, shm, pxf, mesh |
| | fem-form | units, schema, runtime, shm, pxf |
| L3 Kernel services | fem-host | units, schema, runtime, shm, pxf, store, transport, form |
| | fem-assembly | runtime, pxf, mesh, store, space, form |
| L4 Orchestration | fem-plan | units, schema, runtime, shm, pxf, mesh, store, space, form, host, assembly |
| L5 Entry | fem-cli (the `fem` binary) | schema, store, host, plan |

Some edges exist because a crate implements a trait defined lower down:
fem-store implements the shm `ReleaseHook`, fem-host and fem-plan implement the
shm `LeaseArbiter`, fem-host implements the form `LocalKernel`, and fem-plan
implements the host `ServiceProvider`.

`unsafe` code is denied workspace-wide and allowed only in fem-shm and
fem-transport (D-019).
