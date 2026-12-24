//! The meshes of the pack in plain numbers, with the tables that a batch of
//! their cells needs, for the test kernels of the SDKs. The writer of the
//! pack and a test of fem-fixtures share this file.

use std::error::Error;

use fem_fixtures::MESHES;
use fem_mesh::RefCellRegistry;
use fem_pxf::DType;
use fem_shm::Allocator;
use fem_space::{BasisTable, Element, Lagrange};
use serde_json::{Map, Value, json};

/// The rules integrate polynomials of this degree.
const DEGREE: u8 = 4;

/// The contents of `data/meshes.json`.
pub fn generate(alloc: &Allocator) -> Result<Value, Box<dyn Error>> {
    let mut meshes = Map::new();
    let mut cells = Map::new();
    let registry = RefCellRegistry::builtin();
    for m in &MESHES {
        let o = m.object(alloc)?;
        let mut arrays = Map::new();
        for (path, a) in o.arrays() {
            let values = match a.dtype() {
                DType::F64 => json!(a.to_vec::<f64>()?),
                DType::I64 => json!(a.to_vec::<i64>()?),
                _ => json!(a.to_vec::<i32>()?),
            };
            let mut one = json!({
                "dtype": a.dtype().to_string(),
                "shape": a.shape(),
                "values": values,
            });
            if let Some(u) = a.unit() {
                one["unit"] = json!(u.to_string());
            }
            arrays.insert(path.as_str().into(), one);
        }
        let mesh = json!({"about": m.about, "meta": o.meta(), "arrays": arrays});
        meshes.insert(m.name.into(), mesh);
        for cell in m.cells {
            let Some(rule) = fem_quadrature::rule(cell, DEGREE) else {
                continue; // polygons have no reference cell
            };
            let (id, ..) = registry.resolve(cell)?;
            let mut basis = Map::new();
            for order in [1, 2] {
                let mut t = BasisTable::default();
                Lagrange::new(id, order)?.tabulate(&rule.points, 1, &mut t)?;
                let table = json!({"ndofs": t.ndofs, "values": t.values, "derivs": t.derivs});
                basis.insert(order.to_string(), table);
            }
            let one = json!({"dim": registry.get(id).dim, "weights": rule.weights, "basis": basis});
            cells.insert((*cell).into(), one);
        }
    }
    Ok(json!({"version": fem_fixtures::VERSION, "meshes": meshes, "cells": cells}))
}
