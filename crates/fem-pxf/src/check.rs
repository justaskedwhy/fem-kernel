//! Checks every object against its schema: meta, array set, dtypes, shape
//! symbols, units, index bounds and offsets. No hand-written check per type.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::spec::{ArraySpec, ObjectSpec, ShapeDim, UnitRule, instantiate};
use crate::{DType, PxfArray, PxfError, PxfObject, Result, spec_for};

/// Largest count an i32 index can address (D-076).
pub const I32_LIMIT: u64 = i32::MAX as u64;

/// Where a symbol got its value, for messages.
struct Binding {
    value: usize,
    from: String,
}

/// Runs every check. Returns the first failure.
pub(crate) fn check(obj: &PxfObject) -> Result<()> {
    let h = obj.header();
    let major = h.pxf_version.split('.').next();
    if major != Some("1") {
        return Err(PxfError::Version {
            found: h.pxf_version.clone(),
            supported: "1.x",
        });
    }
    let spec =
        spec_for(&h.schema).ok_or_else(|| PxfError::schema(&h.schema, "unknown object schema"))?;
    if spec.type_name != h.object_type {
        return Err(PxfError::schema(
            &h.schema,
            format!("type `{}` does not match schema", h.object_type),
        ));
    }
    let new_name = |old: &str| spec.renamed.iter().find(|(o, _)| o == old).map(|(_, n)| n);
    for path in obj.arrays().keys() {
        if let Some(new) = new_name(path.as_str()) {
            let m = format!("the array `{path}` is called `{new}` now");
            return Err(PxfError::schema(&h.schema, m));
        }
    }
    if let Err(errs) = spec.check_meta(&h.meta) {
        return Err(PxfError::schema(&h.schema, errs.join("; ")));
    }

    // Which spec each array matches, and which `*` instances exist.
    let mut matched: Vec<(&PxfArray, &str, &ArraySpec, Option<&str>)> = Vec::new();
    let mut instances: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
    for (path, arr) in obj.arrays() {
        let (a, inst) = spec
            .match_path(path.as_str())
            .ok_or_else(|| PxfError::schema(&h.schema, format!("unknown array `{path}`")))?;
        if let Some(i) = inst {
            instances.entry(prefix(&a.path)).or_default().insert(i);
        }
        matched.push((arr, path.as_str(), a, inst));
    }

    // Required arrays.
    for a in &spec.arrays {
        if !a.required {
            continue;
        }
        let insts: Vec<Option<&str>> = if a.path.contains('*') {
            instances
                .get(&prefix(&a.path))
                .map(|s| s.iter().map(|i| Some(*i)).collect())
                .unwrap_or_default()
        } else {
            vec![None]
        };
        for i in insts {
            let p = instantiate(&a.path, i);
            if obj.get(&p).is_none() {
                return Err(PxfError::MissingArray {
                    schema: h.schema.clone(),
                    path: p,
                });
            }
        }
    }

    // Dtypes, units and shape symbols.
    let mut syms: BTreeMap<String, Binding> = meta_symbols(spec, &h.meta)?;
    for (arr, path, a, inst) in &matched {
        if arr.dtype() != a.dtype {
            return Err(PxfError::Dtype {
                path: path.to_string(),
                expected: a.dtype,
                found: arr.dtype(),
            });
        }
        check_unit(path, a.unit, arr)?;
        bind_shape(path, a, *inst, arr.shape(), &mut syms)?;
        if a.dtype == DType::I32 {
            for &d in arr.shape() {
                if d as u64 > I32_LIMIT {
                    return Err(PxfError::IndexOverflow {
                        path: path.to_string(),
                        count: d as u64,
                    });
                }
            }
        }
    }

    // Index bounds and offsets.
    for (arr, path, a, inst) in &matched {
        if let Some(sym) = &a.index_of {
            let bound = syms
                .get(&sym_key(sym, false, *inst))
                .or_else(|| syms.get(&sym_key(sym, true, *inst)))
                .map(|b| b.value)
                .ok_or_else(|| {
                    PxfError::schema(
                        &h.schema,
                        format!("array `{path}` indexes `{sym}`, which no array or meta gives"),
                    )
                })?;
            if a.dtype == DType::I32 && bound as u64 > I32_LIMIT + 1 {
                return Err(PxfError::IndexOverflow {
                    path: path.to_string(),
                    count: bound as u64,
                });
            }
            check_indices(path, arr, bound as i64)?;
        }
        if let Some(target) = &a.offsets_into {
            let tpath = instantiate(target, *inst);
            let tlen = obj.get(&tpath).map(|t| t.len()).unwrap_or(0);
            check_offsets(path, arr, tlen, &tpath)?;
        }
    }
    Ok(())
}

fn prefix(pattern: &str) -> String {
    pattern.split('*').next().unwrap_or(pattern).to_string()
}

fn sym_key(name: &str, per_instance: bool, inst: Option<&str>) -> String {
    match (per_instance, inst) {
        (true, Some(i)) => format!("{name}*{i}"),
        _ => name.to_string(),
    }
}

fn meta_symbols(spec: &ObjectSpec, meta: &Value) -> Result<BTreeMap<String, Binding>> {
    let mut out = BTreeMap::new();
    for (name, ptr) in &spec.meta_symbols {
        if let Some(v) = meta.pointer(ptr) {
            let value = v.as_u64().ok_or_else(|| {
                PxfError::schema(&spec.schema, format!("meta{ptr} must be a count"))
            })? as usize;
            out.insert(
                name.clone(),
                Binding {
                    value,
                    from: format!("meta{ptr}"),
                },
            );
        }
    }
    Ok(out)
}

fn check_unit(path: &str, rule: UnitRule, arr: &PxfArray) -> Result<()> {
    match (rule, arr.unit()) {
        (UnitRule::Required, None) | (UnitRule::Dimensionless, None) => {
            Err(PxfError::UnitMissing {
                path: path.to_string(),
            })
        }
        (UnitRule::Dimensionless, Some(u)) | (UnitRule::Index, Some(u))
            if !u.is_dimensionless() =>
        {
            Err(PxfError::schema(
                "PXF",
                format!(
                    "array `{path}` must be dimensionless (\"1\"), found `{}`",
                    u.canonical()
                ),
            ))
        }
        _ => Ok(()),
    }
}

fn bind_shape(
    path: &str,
    a: &ArraySpec,
    inst: Option<&str>,
    shape: &[usize],
    syms: &mut BTreeMap<String, Binding>,
) -> Result<()> {
    let has_rest = a.shape.last() == Some(&ShapeDim::Rest);
    let fixed_rank = a.shape.len() - usize::from(has_rest);
    let rank_ok = if has_rest {
        shape.len() >= fixed_rank
    } else {
        shape.len() == fixed_rank
    };
    if !rank_ok {
        return Err(PxfError::Shape {
            path: path.to_string(),
            message: format!(
                "has rank {}, expected {}{}",
                shape.len(),
                if has_rest { "at least " } else { "" },
                fixed_rank
            ),
        });
    }
    for (i, d) in a.shape.iter().enumerate().take(fixed_rank) {
        let n = shape[i];
        match d {
            ShapeDim::Fixed(f) if *f != n => {
                return Err(PxfError::Shape {
                    path: path.to_string(),
                    message: format!("axis {i} is {n}, must be {f}"),
                });
            }
            ShapeDim::Sym {
                name,
                per_instance,
                plus,
            } => {
                let Some(value) = n.checked_sub(*plus) else {
                    return Err(PxfError::Shape {
                        path: path.to_string(),
                        message: format!("axis {i} is {n}, must be at least {plus}"),
                    });
                };
                let key = sym_key(name, *per_instance, inst);
                match syms.get(&key) {
                    Some(b) if b.value != value => {
                        return Err(PxfError::Shape {
                            path: path.to_string(),
                            message: format!(
                                "axis {i} gives {name} = {value}, but {} gives {name} = {}",
                                b.from, b.value
                            ),
                        });
                    }
                    Some(_) => {}
                    None => {
                        syms.insert(
                            key,
                            Binding {
                                value,
                                from: format!("`{path}`"),
                            },
                        );
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_indices(path: &str, arr: &PxfArray, bound: i64) -> Result<()> {
    let r = arr.read()?;
    let bad = |position: usize, value: i64| PxfError::IndexRange {
        path: path.to_string(),
        position,
        value,
        bound,
    };
    match arr.dtype() {
        DType::I32 => {
            for (i, &v) in r.as_slice::<i32>()?.iter().enumerate() {
                if v < 0 || i64::from(v) >= bound {
                    return Err(bad(i, v.into()));
                }
            }
        }
        DType::I64 => {
            for (i, &v) in r.as_slice::<i64>()?.iter().enumerate() {
                if v < 0 || v >= bound {
                    return Err(bad(i, v));
                }
            }
        }
        other => {
            return Err(PxfError::Dtype {
                path: path.to_string(),
                expected: DType::I32,
                found: other,
            });
        }
    }
    Ok(())
}

fn check_offsets(path: &str, arr: &PxfArray, target_len: usize, target: &str) -> Result<()> {
    let r = arr.read()?;
    let v: Vec<i64> = match arr.dtype() {
        DType::I64 => r.as_slice::<i64>()?.to_vec(),
        DType::I32 => r.as_slice::<i32>()?.iter().map(|&x| x.into()).collect(),
        other => {
            return Err(PxfError::Dtype {
                path: path.to_string(),
                expected: DType::I64,
                found: other,
            });
        }
    };
    let shape_err = |message: String| PxfError::Shape {
        path: path.to_string(),
        message,
    };
    if v.first() != Some(&0) {
        return Err(shape_err("offsets must start at 0".into()));
    }
    if let Some(i) = v.windows(2).position(|w| w[1] < w[0]) {
        return Err(shape_err(format!("offsets decrease at entry {}", i + 1)));
    }
    let last = *v.last().expect("first exists");
    if last != target_len as i64 {
        return Err(shape_err(format!(
            "offsets end at {last}, but `{target}` has {target_len} entries"
        )));
    }
    Ok(())
}
