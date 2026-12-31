//! What is known of the mesh, and the checks of the problem against it. A
//! mesher with the operation `check` tells it while planning; the mesh
//! itself does once it is made, and the same checks run again then.

use std::collections::{BTreeMap, BTreeSet};

use fem_form::MeasureKind;
use fem_host::ModuleRecord;
use fem_ids::codes;
use fem_mesh::{CellBlock, Mesh};
use fem_schema::generated::problem::{BcOn, ProblemFile};
use fem_schema::{closest, suggest};
use fem_units::Unit;
use serde_json::{Value as Json, json};

use crate::diag::Diags;
use crate::lower::Forms;
use crate::resolve::{Pipeline, SlotUse};
use crate::units::{Check, UnitCtx};

/// What a tag is on.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum On {
    Cells,
    Facets,
    /// It has a name, but no cell and no facet has it.
    Nothing,
    /// On points, or on curves of a mesh of volumes.
    Smaller(&'static str),
}

#[derive(Clone, Debug, PartialEq)]
struct Tag {
    /// Unknown when only the manifest names the tags.
    id: Option<i32>,
    name: Option<String>,
    on: On,
}

/// What is known of the mesh; `None` and empty lists for what is not.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    /// The mesher, while there is no mesh yet.
    who: Option<String>,
    tags: Option<Vec<Tag>>,
    /// The unit its lengths come in.
    pub length_unit: Option<Unit>,
    /// Real coordinates per point.
    gdim: Option<usize>,
    /// The smallest and the largest coordinates, in `length_unit`.
    bounds: Option<[[f64; 3]; 2]>,
    /// The cell types, by the names of their shapes.
    pub cells: Vec<String>,
    /// No cell has a curved side.
    straight: bool,
    /// The dimension of the cells.
    dim: Option<usize>,
    /// What each tag has, of facets and of cells.
    sizes: [BTreeMap<i32, Size>; 2],
}

/// The facets or cells of a tag.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Size {
    count: usize,
    /// Their length, area or volume in `length_unit`, if it is known.
    size: Option<f64>,
}

impl Facts {
    /// From `x-tags` in the mesher's `[geometry]` schema: `names` is the key
    /// of the table whose keys are the tags; without that table there are
    /// those of `default`, a list, or lists by the value of another key.
    pub fn of_manifest(doc: &ProblemFile, m: &ModuleRecord) -> Facts {
        let tags = || {
            let x = m.manifest.geometry.get("x-tags")?;
            let names = x.get("names").and_then(Json::as_str);
            let given = names.and_then(|n| doc.geometry.get(n)?.as_object());
            let list = |v: &Json| -> Option<Vec<String>> {
                let l = v.as_array()?.iter().filter_map(Json::as_str);
                Some(l.map(str::to_string).collect())
            };
            let default = || -> Option<Vec<String>> {
                let v = x.get("default")?;
                let Some(by) = v.as_object() else {
                    return list(v);
                };
                let (key, lists) = by.iter().next()?;
                list(lists.get(doc.geometry.get(key)?.as_str()?)?)
            };
            let names = match given {
                Some(t) => t.keys().cloned().collect(),
                None => default()?,
            };
            let tag = |name| Tag {
                id: None,
                name: Some(name),
                on: On::Facets,
            };
            Some(names.into_iter().map(tag).collect())
        };
        Facts {
            who: Some(m.label()),
            tags: tags(),
            ..Facts::default()
        }
    }

    /// Takes over what the operation `check` of the mesher says of the mesh.
    pub fn told(&mut self, v: &Json, pipe: &Pipeline) {
        let list = |k: &str, on: On| -> Vec<Tag> {
            let all = v["tags"][k].as_object().into_iter().flatten();
            all.map(|(id, name)| Tag {
                id: id.parse().ok(),
                name: name.as_str().map(str::to_string),
                on,
            })
            .collect()
        };
        if v["tags"].is_object() {
            let mut all = list("cells", On::Cells);
            all.extend(list("facets", On::Facets));
            all.extend(list("unused", On::Nothing));
            let smaller = v["tags"]["smaller"].as_object().into_iter().flatten();
            all.extend(smaller.map(|(name, on)| Tag {
                id: None,
                name: Some(name.clone()),
                on: On::Smaller(if on == "point" { "point" } else { "curve" }),
            }));
            self.tags = Some(all);
        }
        self.length_unit = v["length_unit"].as_str().and_then(|u| u.parse().ok());
        self.gdim = v["gdim"].as_u64().map(|n| n as usize);
        self.bounds = serde_json::from_value(v["bounds"].clone()).ok();
        self.dim = v["dim"].as_u64().map(|n| n as usize);
        self.sizes = ["facets", "cells"].map(|k| {
            let all = v["tag_sizes"][k].as_object().into_iter().flatten();
            let one = |(id, s): (&String, &Json)| {
                let count = s["count"].as_u64()? as usize;
                let size = s["size"].as_f64();
                Some((id.parse().ok()?, Size { count, size }))
            };
            all.filter_map(one).collect()
        });
        let cells = v["cell_types"].as_array().into_iter().flatten();
        let cells = cells.filter_map(Json::as_str);
        let straight = |n: &str| matches!(pipe.cells.resolve(n), Ok((_, 1, _)));
        self.straight = cells.clone().all(straight);
        self.cells = cells
            .map(|n| match pipe.cells.resolve(n) {
                Ok((id, ..)) => pipe.cells.get(id).shape().to_string(),
                Err(_) => n.to_string(),
            })
            .collect();
    }

    /// Forgets what the modules after the mesher may change.
    pub fn transformed(mut self, pipe: &Pipeline) -> Facts {
        let span = pipe.spans.iter().any(|s| s.replaces("mesh_transform"));
        if !span && pipe.transforms.is_empty() {
            return self;
        }
        let keeps = |t: &SlotUse| t.record.capability("keeps_tags") == Some(&json!(true));
        self.tags = self
            .tags
            .filter(|_| !span && pipe.transforms.iter().all(keeps));
        (self.gdim, self.bounds) = (None, None);
        self.sizes = Default::default();
        self.cells.clear();
        self
    }

    /// Of the mesh itself.
    pub fn of_mesh(mesh: &Mesh) -> Facts {
        let [cells, facets] = mesh.used_tags();
        let names = mesh.tag_names(true);
        let tag = |id: &i32, on: On| Tag {
            id: Some(*id),
            name: mesh.tag_names(on == On::Cells).get(id).cloned(),
            on,
        };
        let mut tags: Vec<Tag> = cells.iter().map(|t| tag(t, On::Cells)).collect();
        tags.extend(facets.iter().map(|t| tag(t, On::Facets)));
        let idle = |t: &&i32| !cells.contains(t) && !facets.contains(t);
        tags.extend(names.keys().filter(idle).map(|t| tag(t, On::Nothing)));
        let mut bounds = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
        for p in mesh.points().to_vec::<f64>().unwrap_or_default().chunks(3) {
            for (a, x) in p.iter().enumerate() {
                bounds[0][a] = bounds[0][a].min(*x);
                bounds[1][a] = bounds[1][a].max(*x);
            }
        }
        let sizes = [false, true].map(|cells| {
            let named = mesh.used_tags()[usize::from(!cells)]
                .iter()
                .any(|t| mesh.tag_names(cells).contains_key(t) || *t != 0);
            let all = named.then(|| mesh.tag_sizes(cells).ok()).flatten();
            let one = |(t, (count, size))| {
                (
                    t,
                    Size {
                        count,
                        size: Some(size),
                    },
                )
            };
            all.into_iter().flatten().map(one).collect()
        });
        Facts {
            who: None,
            dim: Some(mesh.dim.into()),
            sizes,
            tags: Some(tags),
            length_unit: Some(mesh.length_unit()),
            gdim: Some(mesh.gdim.into()),
            bounds: (mesh.num_points() > 0).then_some(bounds),
            cells: Vec::new(),
            straight: mesh.blocks().iter().all(|b| match b {
                CellBlock::Fixed { order, .. } => *order == 1,
                CellBlock::Poly { .. } => true,
            }),
        }
    }

    /// Names a tag that `at` asks for, on cells or on facets, that the mesh
    /// does not have there. `what` says who asks: "ds integrates over".
    fn tag(&self, tag: &str, what: &str, cells: bool, at: &str, d: &mut Diags) {
        let Some(known) = &self.tags else { return };
        // A name counts before a number.
        let named: Vec<&Tag> = known
            .iter()
            .filter(|t| t.name.as_deref() == Some(tag))
            .collect();
        let found = match (named.is_empty(), tag.parse::<i32>()) {
            (true, Ok(n)) => {
                let marks = |t: &Tag| matches!(t.on, On::Cells | On::Facets);
                if known.iter().any(|t| t.id.is_none() && marks(t)) {
                    // Only the mesh knows its numbers.
                    return;
                }
                known.iter().filter(|t| t.id == Some(n)).collect()
            }
            _ => named,
        };
        let want = if cells { On::Cells } else { On::Facets };
        if found.iter().any(|t| t.on == want) {
            return;
        }
        let there = |on: On| -> Vec<String> {
            let l = known.iter().filter(|t| t.on == on);
            // Cells without a tag have the number 0.
            let l = l.filter(|t| t.id != Some(0) || t.name.is_some());
            l.map(|t| match (&t.name, t.id) {
                (Some(n), _) => n.clone(),
                (None, id) => id.unwrap_or(0).to_string(),
            })
            .collect()
        };
        let own = there(want);
        let m = match (found.first().map(|t| t.on), &self.who) {
            (Some(On::Nothing), _) => {
                format!(
                    "tag \"{tag}\" has a name in the mesh, but no {} has it",
                    kind(cells)
                )
            }
            (Some(On::Smaller(on)), _) => format!(
                "tag \"{tag}\" is on {on}s of the mesh file, which are not read; {what} {}s",
                kind(cells)
            ),
            (Some(_), _) => format!(
                "tag \"{tag}\" is on {}s, but {what} {}s",
                kind(!cells),
                kind(cells)
            ),
            (None, Some(who)) => format!("tag \"{tag}\" is not one that {who} makes here"),
            (None, None) => format!("tag \"{tag}\" is not in the mesh"),
        };
        let x = d.error(codes::PLAN_UNKNOWN_TAG, at, m);
        x.suggestion = suggest(tag, &own).map(|s| format!("did you mean \"{s}\"?"));
        let other = there(if cells { On::Facets } else { On::Cells });
        let mut help = match (own.is_empty(), other.is_empty()) {
            (true, true) => "it makes no tags".to_string(),
            (true, false) => format!("no {} has a tag", kind(cells)),
            (false, _) => format!("its tags are {}", closest(tag, &own)),
        };
        if !other.is_empty() {
            help += &format!("; {}s have {}", kind(!cells), closest(tag, &other));
        }
        x.help = Some(help);
        // The name in a form, not the whole form.
        let written = [
            format!("\"{tag}\""),
            format!("\\\"{tag}\\\""),
            format!("'{tag}'"),
        ];
        let _ = written.iter().any(|w| d.point_at(w));
    }

    /// Every cell is known to be a simplex with straight sides.
    pub fn simplices(&self) -> bool {
        let simplex = |c: &String| ["line", "tri", "tet"].contains(&c.as_str());
        self.straight && !self.cells.is_empty() && self.cells.iter().all(simplex)
    }

    /// One line about a tag that the problem uses: `right: 4 facets,
    /// length 1 m`.
    fn line(&self, tag: &str, cells: bool, ucx: &UnitCtx) -> Option<String> {
        let want = if cells { On::Cells } else { On::Facets };
        let of = |by: &dyn Fn(&Tag) -> bool| -> Vec<Size> {
            let known = self.tags.iter().flatten();
            let ids = known.filter(|t| t.on == want && by(t)).filter_map(|t| t.id);
            ids.filter_map(|i| self.sizes[usize::from(cells)].get(&i).copied())
                .collect()
        };
        let mut all = of(&|t| t.name.as_deref() == Some(tag));
        if all.is_empty() {
            let id = tag.parse().ok()?;
            all = of(&|t| t.id == Some(id));
        }
        let count: usize = all.iter().map(|s| s.count).sum();
        if count == 0 {
            return None;
        }
        let s = if count == 1 { "" } else { "s" };
        let mut line = format!("{tag}: {count} {}{s}", kind(cells));
        let dim = self.dim? - usize::from(!cells);
        let size: Option<f64> = all.iter().map(|s| s.size).sum();
        let what = [None, Some("length"), Some("area"), Some("volume")][dim.min(3)];
        if let (Some(size), Some(what)) = (size, what) {
            let (mut size, mut unit) = (size, self.length_unit?);
            if let Ok((by, to)) = ucx.factor(unit) {
                (0..dim).for_each(|_| size = by.apply(size));
                unit = to;
            }
            let size: f64 = format!("{size:.5e}").parse().unwrap_or(size);
            let about = if self.straight { "" } else { "about " };
            line += &format!(", {what} {about}{size}");
            if !unit.is_dimensionless() {
                line += &format!(" {}", unit.canonical());
                if dim > 1 {
                    line += &format!("^{dim}");
                }
            }
        }
        Some(line)
    }

    /// The tags of `[[bc]]`, `[[constraint]]` and the integrals: that the
    /// mesh has them, and how much of it they are.
    pub fn regions(
        &self,
        doc: &ProblemFile,
        pipe: &Pipeline,
        (forms, ucx): (&Forms, &UnitCtx),
        d: &mut Diags,
    ) {
        d.tags.clear();
        if pipe.spans.iter().any(|s| s.replaces("bc")) {
            return;
        }
        for (k, bc) in doc.bc.iter().enumerate() {
            for (i, t) in bc.on.tags().iter().enumerate() {
                let at = match &bc.on {
                    BcOn::Array(_) => format!("bc[{k}].on[{i}]"),
                    _ => format!("bc[{k}].on"),
                };
                self.tag(t, "a [[bc]] is on boundary", false, &at, d);
            }
        }
        for (k, c) in doc.constraint.iter().enumerate() {
            for (n, pair) in c.pairs.iter().enumerate() {
                for t in pair.iter() {
                    let at = format!("constraint[{k}].pairs[{n}]");
                    self.tag(
                        &t.to_string(),
                        "a [[constraint]] is on boundary",
                        false,
                        &at,
                        d,
                    );
                }
            }
        }
        let at = match (&doc.eigen, &doc.equations) {
            (Some(_), _) => "eigen",
            _ => "equations.weak_form",
        };
        let mut asked: BTreeMap<(&String, &str), bool> = BTreeMap::new();
        for m in forms.measures() {
            for t in &m.tags {
                asked.insert((t, m.kind.name()), m.kind == MeasureKind::Dx);
            }
        }
        let mut used: BTreeSet<(bool, String)> = BTreeSet::new();
        used.extend(asked.iter().map(|((t, _), cells)| (*cells, t.to_string())));
        used.extend(doc.bc.iter().flat_map(|b| b.on.tags()).map(|t| (false, t)));
        let pairs = doc.constraint.iter().flat_map(|c| &c.pairs);
        used.extend(pairs.flat_map(|p| p.iter()).map(|t| (false, t.to_string())));
        let lines = used
            .iter()
            .filter_map(|(cells, t)| self.line(t, *cells, ucx));
        d.tags = lines.collect();
        for ((t, name), cells) in asked {
            self.tag(t, &format!("{name} integrates over"), cells, at, d);
        }
    }

    /// Why the mesh does not go with the problem's unit of length: what is
    /// wrong and what to do. A mesh in another unit of length is scaled
    /// (D-159).
    pub fn other_unit(&self, ucx: &UnitCtx) -> Option<(String, &'static str)> {
        let (have, want) = (self.length_unit?, ucx.length_unit());
        if have.dim == want.dim || ucx.check == Check::Off {
            return None;
        }
        let of = |u: Unit| match u.is_dimensionless() {
            true => "has lengths without a unit".into(),
            false => format!("is in {}", u.canonical()),
        };
        let m = format!("the mesh {} but the problem {}", of(have), of(want));
        let hint = match ucx.nondimensional {
            true => {
                "give the mesh lengths without a unit (unit = \"1\" for a file), or take system = \"nondimensional\" out of [units]"
            }
            false => "write the lengths in [geometry] with their unit, such as \"0.5 m\"",
        };
        Some((ucx.table.name_in(&m), hint))
    }

    /// Points in the params of a module, which the key `x-points` of its
    /// `[parameters]` names: do they have as many coordinates as the mesh,
    /// and are they near it at all?
    pub fn points(&self, pipe: &Pipeline, ucx: &UnitCtx, d: &mut Diags) {
        for u in pipe.uses() {
            let key = u.record.manifest.parameters.get("x-points");
            let Some(key) = key.and_then(Json::as_str) else {
                continue;
            };
            let list = u.params.get(key).and_then(Json::as_array);
            for (k, p) in list.into_iter().flatten().enumerate() {
                let at = format!("{}.params.{key}[{k}]", u.slot);
                if let Some(p) = p.as_array() {
                    self.point(p, &at, ucx, d);
                }
            }
        }
    }

    fn point(&self, p: &[Json], at: &str, ucx: &UnitCtx, d: &mut Diags) {
        if let Some(n) = self.gdim.filter(|n| *n != p.len()) {
            let m = format!("{} coordinates, but the mesh has {n} per point", p.len());
            d.error(codes::PLAN_BAD_VALUE, at, m);
            return;
        }
        let own = ucx.length_unit();
        let mut x = Vec::new();
        for v in p {
            let Some(s) = v.as_str() else {
                // A number is in the unit of the mesh.
                x.push(v.as_f64().unwrap_or(f64::NAN));
                continue;
            };
            match ucx.quantity_text(s) {
                Ok((v, u)) => {
                    let bare = !s.trim().contains(' ');
                    if !bare && !ucx.same("the coordinate", u, own, at, d) {
                        return;
                    }
                    x.push(v);
                }
                Err(e) => {
                    d.error(codes::PLAN_BAD_VALUE, at, e);
                    return;
                }
            }
        }
        let (Some([lo, hi]), Some(unit)) = (self.bounds, self.length_unit) else {
            return;
        };
        let Ok((by, to)) = ucx.factor(unit) else {
            return;
        };
        if to != own {
            return;
        }
        let (lo, hi) = (lo.map(|x| by.apply(x)), hi.map(|x| by.apply(x)));
        let size = (0..3).map(|a| hi[a] - lo[a]).fold(0.0, f64::max);
        // Curved sides reach a little beyond their nodes.
        let pad = if self.straight { 1e-6 } else { 0.1 } * size;
        let n = x.len();
        if (0..n).any(|a| x[a] < lo[a] - pad || x[a] > hi[a] + pad) {
            // -6e-17 is a corner at 0 that a mesh generator computed.
            let short = |v: f64| match v.abs() < 1e-9 * size {
                true => 0.0,
                false => format!("{v:.5e}").parse().unwrap_or(v),
            };
            let (lo, hi) = (lo.map(short), hi.map(short));
            let m = format!(
                "the point {x:?} lies outside the mesh, which reaches from {:?} to {:?} {}",
                &lo[..n],
                &hi[..n],
                own.canonical()
            );
            d.error(codes::PLAN_BAD_VALUE, at, m);
        }
    }
}

fn kind(cells: bool) -> &'static str {
    if cells { "cell" } else { "facet" }
}
