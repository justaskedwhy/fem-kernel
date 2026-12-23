//! Module-backed plugs (LLD 11, "The plugs fem-host implements"): kernel
//! traits whose implementation is a module.
//!
//! - [`ModuleElement`]: fem-space's `Element`, from an element/1 module
//!   (`describe` once, `tabulate` per point set).
//! - [`CompiledKernel`]: fem-form's `LocalKernel`, from a T2 library a
//!   form_compiler built; used only after `crosscheck` against the
//!   reference evaluator passes (D-030).
//! - [`ModuleOperator`]: fem-form's `OpEval`, one batched call of the
//!   operator's `eval_service` per batch (D-032, D-086, D-122).
//!
//! The SpaceBuilder and GeometryMap plugs wait for the `SpaceParts` and
//! `Array` PXF schemas, which the design does not define yet (see the PR
//! notes); fem-space's defaults are used until then.

use std::sync::Arc;

use fem_ids::codes;
use fem_mesh::{RefCell, RefCellRegistry};
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_schema::ErrorObject;
use fem_space::{BasisTable, Element, ElementSpec, LocalFunctionals, MapKind};
use serde_json::{Value, json};

use crate::abi::{RawBuf, RawData};
use crate::handle::NoCallbacks;
use crate::host::{CallSpec, Host, InstanceId};

fn space_err(e: ErrorObject) -> fem_space::SpaceError {
    fem_space::SpaceError::ElementCell {
        element: e.module.clone().unwrap_or_else(|| "module element".into()),
        cell: String::new(),
        msg: format!("{}: {}", e.code.as_str(), e.message),
    }
}

// Module failures inside a kernel batch: fem-assembly reports them as
// assembly.kernel with this text.
fn form_err(e: ErrorObject) -> fem_form::FormError {
    fem_form::FormError::Unsupported(format!("{}: {}", e.code.as_str(), e.message))
}

// ------------------------------------------------------------ Element

/// An element/1 module as an [`Element`].
///
/// Local dofs follow the entity order of pxf-1: vertex dofs, then edge,
/// face and cell dofs, entity by entity in the reference cell's order.
/// Orientation: edge dofs reverse on a flipped edge; faces may carry at
/// most one dof each, since element/1.0 has no way to give face
/// permutations.
pub struct ModuleElement {
    host: Arc<Host>,
    instance: InstanceId,
    spec: ElementSpec,
    refcell: Arc<RefCell>,
    ndofs: usize,
    entity: [Vec<Vec<u16>>; 4],
    flipped: Vec<Vec<u16>>,
}

impl std::fmt::Debug for ModuleElement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleElement")
            .field("instance", &self.instance)
            .field("spec", &self.spec)
            .finish()
    }
}

fn map_kind(s: &str) -> MapKind {
    match s {
        "covariant_piola" => MapKind::CovariantPiola,
        "contravariant_piola" => MapKind::ContravariantPiola,
        "double_piola" => MapKind::DoublePiola,
        _ => MapKind::Identity,
    }
}

impl ModuleElement {
    /// Calls `describe` and lays out the local dofs.
    pub fn new(host: Arc<Host>, instance: InstanceId) -> Result<ModuleElement, ErrorObject> {
        let out = host.call(
            instance,
            CallSpec::run("describe").output("spec", "ElementSpec"),
        )?;
        let obj = out
            .output("spec")
            .cloned()
            .ok_or_else(|| ErrorObject::new(codes::HOST_PORT_TYPE, "describe returned no spec"))?;
        let m = obj.meta();
        let dpe = &m["dofs_per_entity"];
        let per = [
            dpe["vertex"].as_u64().unwrap_or(0) as usize,
            dpe["edge"].as_u64().unwrap_or(0) as usize,
            dpe["face"].as_u64().unwrap_or(0) as usize,
            dpe["cell"].as_u64().unwrap_or(0) as usize,
        ];
        let cell_type = m["cell_type"].as_str().unwrap_or_default().to_string();
        let reg = RefCellRegistry::builtin();
        let (cid, _, _) = reg.resolve(&cell_type).map_err(|e| {
            ErrorObject::new(
                codes::HOST_PORT_TYPE,
                format!("describe: cell type {cell_type}: {e}"),
            )
        })?;
        let refcell = reg.get(cid).clone();
        let dim = refcell.dim as usize;
        if dim >= 3 && per[2] > 1 {
            return Err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                format!("element modules with {} dofs per face need face permutations, which element/1.0 cannot give", per[2]),
            )
            .with_module(host.instance(instance).map(|i| i.record.id.to_string()).unwrap_or_default()));
        }
        let spec = ElementSpec {
            family: m["family"].as_str().unwrap_or_default().to_string(),
            order: m["order"].as_u64().unwrap_or(1) as u8,
            cell_type,
            value_shape: m["value_shape"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default(),
            dofs_per_entity: per,
            continuity: m["continuity"].as_str().unwrap_or("H1").to_string(),
            mapping: map_kind(m["mapping"].as_str().unwrap_or("identity")),
        };
        let mut entity: [Vec<Vec<u16>>; 4] = Default::default();
        let mut next = 0u16;
        for d in 0..=dim {
            let n = if d == dim { 1 } else { refcell.count(d as u8) };
            let k = per[if d == dim { 3 } else { d }];
            for _ in 0..n {
                entity[d].push((next..next + k as u16).collect());
                next += k as u16;
            }
        }
        let flipped = entity[1]
            .iter()
            .map(|v| v.iter().rev().copied().collect())
            .collect();
        Ok(ModuleElement {
            host,
            instance,
            spec,
            refcell,
            ndofs: next as usize,
            entity,
            flipped,
        })
    }
}

impl Element for ModuleElement {
    fn spec(&self) -> &ElementSpec {
        &self.spec
    }

    fn refcell(&self) -> &Arc<RefCell> {
        &self.refcell
    }

    fn ndofs(&self) -> usize {
        self.ndofs
    }

    fn entity_dofs(&self, dim: u8, entity: usize) -> &[u16] {
        let d = if dim == self.refcell.dim {
            3
        } else {
            dim as usize
        };
        let d = if d == 3 { self.refcell.dim as usize } else { d };
        self.entity[d].get(entity).map_or(&[], Vec::as_slice)
    }

    fn entity_perm(&self, dim: u8, entity: usize, code: u8) -> &[u16] {
        if dim == 1 && code & 1 == 1 {
            return self.flipped.get(entity).map_or(&[], Vec::as_slice);
        }
        self.entity_dofs(dim, entity)
    }

    fn tabulate(
        &self,
        pts: &[[f64; 3]],
        nderiv: u8,
        out: &mut BasisTable,
    ) -> fem_space::Result<()> {
        let points: Vec<Value> = pts.iter().map(|p| json!(p)).collect();
        let spec = CallSpec::run("tabulate")
            .param("points", json!(points))
            .param("nderiv", json!(nderiv))
            .output("table", "BasisTable");
        let res = self.host.call(self.instance, spec).map_err(space_err)?;
        let t = res.output("table").ok_or_else(|| {
            space_err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                "tabulate returned no table",
            ))
        })?;
        let dim = self.refcell.dim as usize;
        let values: Vec<f64> = t
            .array("values")
            .and_then(|a| a.to_vec())
            .map_err(|e| space_err(ErrorObject::new(e.code(), e.to_string())))?;
        let derivs: Vec<f64> = match t.get("derivs") {
            Some(a) => a
                .to_vec()
                .map_err(|e| space_err(ErrorObject::new(e.code(), e.to_string())))?,
            None => vec![],
        };
        let ncomp = self.spec.value_shape.iter().product::<usize>().max(1);
        let want = pts.len() * self.ndofs * ncomp;
        if values.len() != want || (nderiv > 0 && derivs.len() != want * dim) {
            return Err(space_err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                format!(
                    "tabulate: {} values / {} derivatives for {} points x {} dofs",
                    values.len(),
                    derivs.len(),
                    pts.len(),
                    self.ndofs
                ),
            )));
        }
        out.npts = pts.len();
        out.ndofs = self.ndofs;
        out.dim = dim;
        out.ncomp = ncomp;
        out.nderiv = nderiv.min(1);
        out.values = values;
        out.derivs = if nderiv > 0 { derivs } else { vec![] };
        out.hess = vec![];
        Ok(())
    }

    fn functionals(&self) -> Option<&LocalFunctionals> {
        None
    }
}

// ------------------------------------------------------------ LocalKernel

/// A T2 kernel library as a [`fem_form::LocalKernel`] (D-030).
///
/// Protocol: method `kernel.eval`, params `{n_cells, n_qp, out, len,
/// basis: [{ndofs, block, dim}], coeffs}`; buffers `qweights`,
/// `basis<i>.values`, `basis<i>.derivs`, `geom.x`, `geom.detj`,
/// `geom.jinv`, `coef<i>.values`, `coef<i>.grads` (read-only) and `out`
/// (written, overwritten).
pub struct CompiledKernel {
    host: Arc<Host>,
    instance: InstanceId,
    needs: fem_form::KernelNeeds,
}

impl std::fmt::Debug for CompiledKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledKernel")
            .field("instance", &self.instance)
            .finish()
    }
}

impl CompiledKernel {
    /// Wraps a T2 instance and checks it against `reference` on `sample`
    /// (relative tolerance `rtol`). A kernel that disagrees is rejected
    /// with `form.kernel_mismatch`, citing the worst entry.
    pub fn new(
        host: Arc<Host>,
        instance: InstanceId,
        reference: &dyn fem_form::LocalKernel,
        sample: &fem_form::CellBatch<'_>,
        rtol: f64,
    ) -> Result<CompiledKernel, ErrorObject> {
        let inst = host
            .instance(instance)
            .ok_or_else(|| ErrorObject::new(codes::HOST_NO_TIER, "no such instance"))?;
        if inst.t2().is_none() {
            return Err(ErrorObject::new(
                codes::HOST_NO_TIER,
                format!(
                    "{}: compiled kernels must be T2 libraries (D-030)",
                    inst.name
                ),
            )
            .with_module(inst.record.id.as_str()));
        }
        let k = CompiledKernel {
            host,
            instance,
            needs: reference.needs().clone(),
        };
        fem_form::crosscheck(reference, &k, sample, rtol).map_err(|e| {
            ErrorObject::new(
                codes::FORM_KERNEL_MISMATCH,
                format!("{} disagrees with the reference evaluator: {e}", inst.name),
            )
            .with_module(inst.record.id.as_str())
            .with_hint("the compiled kernel is not used; the reference evaluator stays in place")
        })?;
        Ok(k)
    }
}

impl fem_form::LocalKernel for CompiledKernel {
    fn needs(&self) -> &fem_form::KernelNeeds {
        &self.needs
    }

    fn eval(
        &self,
        b: &fem_form::CellBatch<'_>,
        out: fem_form::LocalOut<'_>,
    ) -> fem_form::Result<()> {
        let inst = self
            .host
            .instance(self.instance)
            .ok_or_else(|| fem_form::FormError::Unsupported("instance gone".into()))?;
        let t2 = inst.t2().expect("checked in new");
        let (kind, out) = match out {
            fem_form::LocalOut::Matrix(o) => ("matrix", o),
            fem_form::LocalOut::Vector(o) => ("vector", o),
            fem_form::LocalOut::Scalar(o) => ("scalar", o),
        };
        let names: Vec<(String, String)> = (0..b.basis.len())
            .map(|i| (format!("basis{i}.values"), format!("basis{i}.derivs")))
            .collect();
        let cnames: Vec<(String, String)> = (0..b.coeffs.len())
            .map(|i| (format!("coef{i}.values"), format!("coef{i}.grads")))
            .collect();
        let mut bufs: Vec<RawBuf<'_>> = vec![RawBuf {
            name: "qweights",
            data: RawData::Read(b.qweights),
        }];
        for (bv, (v, d)) in b.basis.iter().zip(&names) {
            bufs.push(RawBuf {
                name: v,
                data: RawData::Read(bv.values),
            });
            bufs.push(RawBuf {
                name: d,
                data: RawData::Read(bv.derivs),
            });
        }
        bufs.push(RawBuf {
            name: "geom.x",
            data: RawData::Read(b.geom.x),
        });
        bufs.push(RawBuf {
            name: "geom.detj",
            data: RawData::Read(b.geom.detj),
        });
        bufs.push(RawBuf {
            name: "geom.jinv",
            data: RawData::Read(b.geom.jinv),
        });
        for (cv, (v, g)) in b.coeffs.iter().zip(&cnames) {
            bufs.push(RawBuf {
                name: v,
                data: RawData::Read(cv.values),
            });
            bufs.push(RawBuf {
                name: g,
                data: RawData::Read(cv.grads),
            });
        }
        let len = out.len();
        bufs.push(RawBuf {
            name: "out",
            data: RawData::Write(out),
        });
        let params = json!({
            "n_cells": b.n_cells,
            "n_qp": b.n_qp,
            "gdim": b.geom.gdim,
            "dim": b.geom.dim,
            "out": kind,
            "len": len,
            "time": b.time,
            "basis": b.basis.iter().map(|x| json!({"ndofs": x.ndofs, "block": x.block, "dim": x.dim})).collect::<Vec<_>>(),
            "test": self.needs.test,
            "trial": self.needs.trial,
        });
        t2.call_raw("kernel.eval", &params, &mut bufs, &mut NoCallbacks)
            .map(|_| ())
            .map_err(form_err)
    }
}

// ------------------------------------------------------------ OpEval

/// A module operator for the reference evaluator (D-032): one call of
/// its `eval_service` per batch with params `n`, `sizes` and input
/// `args`, a Vector holding every argument's `n * size` values one
/// argument after the other; the reply's `ref` is a Vector of
/// `n * result size` values.
pub struct ModuleOperator {
    host: Arc<Host>,
    service: String,
}

impl std::fmt::Debug for ModuleOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleOperator")
            .field("service", &self.service)
            .finish()
    }
}

impl ModuleOperator {
    /// The operator `name` as a module of `host` declares it in
    /// `[[provides.operator]]`. `form.unsupported` when it has no
    /// `eval_service`.
    pub fn new(host: Arc<Host>, name: &str) -> Result<ModuleOperator, ErrorObject> {
        for m in host.registry().modules() {
            let Some(p) = m.manifest.provides.as_ref() else {
                continue;
            };
            for op in &p.operator {
                if op.name.as_str() == name {
                    let Some(svc) = op.eval_service.as_ref() else {
                        return Err(ErrorObject::new(
                            codes::FORM_UNSUPPORTED,
                            format!("operator {name} of {} has no eval_service", m.label()),
                        )
                        .with_module(m.id.as_str()));
                    };
                    let service = svc.to_string();
                    return Ok(ModuleOperator {
                        host: host.clone(),
                        service,
                    });
                }
            }
        }
        Err(ErrorObject::new(
            codes::FORM_UNSUPPORTED,
            format!("no installed module provides operator {name}"),
        ))
    }
}

/// A Vector of plain numbers.
pub fn vector(alloc: &fem_shm::Allocator, values: &[f64]) -> Result<PxfObject, ErrorObject> {
    let mut b = PxfBuilder::of::<fem_pxf::types::Vector>(alloc, json!({}));
    let s = b
        .array(
            "values",
            DType::F64,
            &[values.len()],
            Some(fem_units::Unit::ONE),
        )
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
    b.fill_from(s, values)
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
    b.finish()
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
}

impl fem_form::OpEval for ModuleOperator {
    fn eval(&self, n: usize, args: &[&[f64]], out: &mut [f64]) -> fem_form::Result<()> {
        // One Vector with the arguments one after the other: `sizes[k]`
        // values per point for argument k.
        let sizes: Vec<usize> = args
            .iter()
            .map(|a| a.len().checked_div(n).unwrap_or(0))
            .collect();
        let flat: Vec<f64> = args.iter().flat_map(|a| a.iter().copied()).collect();
        let obj = Arc::new(vector(self.host.allocator(), &flat).map_err(form_err)?);
        let (v, outs) = self
            .host
            .call_service_with(
                &self.service,
                json!({"n": n, "sizes": sizes, "args": "obj:1"}),
                vec![obj],
            )
            .map_err(form_err)?;
        let id = v.get("ref").and_then(Value::as_str).unwrap_or_default();
        let obj = outs
            .iter()
            .find(|(k, _)| k == id)
            .map(|(_, o)| o.clone())
            .ok_or_else(|| {
                fem_form::FormError::Unsupported(format!("{} returned no Vector", self.service))
            })?;
        let vals: Vec<f64> = obj
            .array("values")
            .and_then(|a| a.to_vec())
            .map_err(|e| fem_form::FormError::Unsupported(e.to_string()))?;
        if vals.len() != out.len() {
            return Err(fem_form::FormError::Unsupported(format!(
                "{} returned {} values, expected {}",
                self.service,
                vals.len(),
                out.len()
            )));
        }
        out.copy_from_slice(&vals);
        Ok(())
    }
}
