//! The `.msh` 4.1 and 4.2 file formats, text and binary:
//! <https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format>. In 4.2 every
//! curve, surface and volume also lists the entities embedded in it.

use std::collections::BTreeMap;

/// What a mesh file holds, without interpretation.
#[derive(Debug, Default, PartialEq)]
pub struct Msh {
    /// Names of physical groups by (dimension, number).
    pub names: BTreeMap<(i32, i32), String>,
    /// Physical groups of each entity, by (dimension, entity).
    pub groups: BTreeMap<(i32, i32), Vec<i32>>,
    /// Node numbers and coordinates, in file order.
    pub nodes: Vec<(u64, [f64; 3])>,
    /// The number of nodes.
    pub num_nodes: usize,
    /// Elements, block by block.
    pub blocks: Vec<Elements>,
    /// All entities, by (dimension, number).
    pub entities: Vec<(i32, i32)>,
    /// The highest dimension the model has entities of.
    pub top: i32,
}

/// How much of a file is needed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Need {
    /// How many nodes and elements there are.
    Counts,
    /// The nodes too, and of the elements those of the facets.
    Nodes,
    /// Everything.
    All,
}

/// Elements of one type on one entity.
#[derive(Debug, Default, PartialEq)]
pub struct Elements {
    pub dim: i32,
    pub entity: i32,
    /// Gmsh's element type.
    pub ty: i32,
    /// How many there are.
    pub count: usize,
    /// Nodes of all elements, one after the other.
    pub nodes: Vec<u64>,
}

type Res<T> = Result<T, String>;

/// Why elements of Gmsh's type `ty` are refused, and what to do.
fn not_read(ty: i32) -> String {
    // Without the nodes inside the cell or its faces.
    let known = match ty {
        16 => Some(("quad8", "quad9")),
        17 => Some(("hex20", "hex27")),
        18 => Some(("wedge15", "wedge18")),
        19 => Some(("pyramid13", "pyramid14")),
        _ => None,
    };
    match known {
        Some((name, full)) => format!(
            "serendipity cells such as {name} are not read (element type {ty}); set Mesh.SecondOrderIncomplete = 0 in Gmsh, which gives {full}"
        ),
        None => format!(
            "element type {ty} is not read; mesh with lines, triangles, quads, tetrahedra, hexahedra, wedges or pyramids, complete ones up to order 8"
        ),
    }
}

/// Reading stopped because the kernel asked for it.
const STOPPED: &str = "reading was stopped";

/// Reads numbers in either encoding.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
    binary: bool,
}

impl<'a> Reader<'a> {
    /// The rest of the current line.
    fn line(&mut self) -> Option<&'a str> {
        let rest = self.data.get(self.at..).filter(|r| !r.is_empty())?;
        let n = rest.iter().position(|b| *b == b'\n').unwrap_or(rest.len());
        self.at += n + 1;
        Some(std::str::from_utf8(&rest[..n]).unwrap_or("").trim())
    }

    fn word(&mut self) -> Res<&'a str> {
        let rest = &self.data[self.at.min(self.data.len())..];
        let skip = rest.iter().take_while(|b| b.is_ascii_whitespace()).count();
        let len = rest[skip..]
            .iter()
            .take_while(|b| !b.is_ascii_whitespace())
            .count();
        let w = &rest[skip..skip + len];
        if w.is_empty() {
            return Err("the file ends too early".into());
        }
        self.at += skip + len;
        std::str::from_utf8(w).map_err(|e| e.to_string())
    }

    fn bytes<const N: usize>(&mut self) -> Res<[u8; N]> {
        let b = self.data.get(self.at..self.at + N);
        self.at += N;
        b.and_then(|b| b.try_into().ok())
            .ok_or_else(|| "the file ends too early".into())
    }

    fn parse<T: std::str::FromStr>(&mut self) -> Res<T> {
        let w = self.word()?;
        w.parse().map_err(|_| format!("{w:?} is not a number"))
    }

    fn int(&mut self) -> Res<i32> {
        match self.binary {
            true => self.bytes().map(i32::from_le_bytes),
            false => self.parse(),
        }
    }

    /// A `size_t`.
    fn size(&mut self) -> Res<u64> {
        match self.binary {
            true => self.bytes().map(u64::from_le_bytes),
            false => self.parse(),
        }
    }

    /// Passes over `n` lines, or over `bytes` bytes of a binary file.
    fn pass(&mut self, n: usize, bytes: usize) -> Res<()> {
        if self.binary {
            self.at = self.at.saturating_add(bytes);
            return match self.at <= self.data.len() {
                true => Ok(()),
                false => Err("the file ends too early".into()),
            };
        }
        // The rest of the line before.
        (0..=n).try_for_each(|_| {
            self.line()
                .map(drop)
                .ok_or("the file ends too early".into())
        })
    }

    /// `n` sizes nobody needs.
    fn skip(&mut self, n: usize) -> Res<()> {
        (0..n).try_for_each(|_| self.size().map(drop))
    }

    /// A count of things that take at least `bytes` bytes each, so that a
    /// broken file cannot ask for more memory than its size justifies.
    fn count(&mut self, bytes: usize) -> Res<usize> {
        let n = self.size()? as usize;
        let left = self.data.len().saturating_sub(self.at);
        if n.checked_mul(bytes).is_none_or(|b| b > left + 1) {
            return Err(format!("a count of {n} does not fit in the file"));
        }
        Ok(n)
    }

    fn real(&mut self) -> Res<f64> {
        match self.binary {
            true => self.bytes().map(f64::from_le_bytes),
            false => self.parse(),
        }
    }

    fn ints(&mut self) -> Res<Vec<i32>> {
        let n = self.count(1)?;
        (0..n).map(|_| self.int()).collect()
    }
}

/// Reads as much of a file as `need` says. `nodes_of`
/// gives the nodes per element of a type; `stop` is asked every few
/// thousand nodes or elements whether to give up.
pub fn parse(
    data: &[u8],
    need: Need,
    nodes_of: &dyn Fn(i32) -> Option<usize>,
    stop: &dyn Fn() -> bool,
) -> Res<Msh> {
    let go_on = |i: usize| match i % 4096 == 0 && stop() {
        true => Err(STOPPED.to_string()),
        false => Ok(()),
    };
    let mut r = Reader {
        data,
        at: 0,
        binary: false,
    };
    let mut out = Msh::default();
    let mut version = None;
    let mut binary = false;
    while let Some(line) = r.line() {
        let Some(section) = line.strip_prefix('$') else {
            continue;
        };
        if section != "MeshFormat" && version.is_none() {
            return Err("the file does not start with $MeshFormat".into());
        }
        // Numbers are binary only inside these sections.
        r.binary = binary && ["Entities", "Nodes", "Elements"].contains(&section);
        match section {
            "MeshFormat" => {
                let (v, kind, size): (String, i32, i32) = (r.parse()?, r.parse()?, r.parse()?);
                if !["4.1", "4.2"].contains(&v.as_str()) {
                    return Err(format!(
                        "the format is {v}, only 4.1 and 4.2 are read; save with gmsh -format msh41"
                    ));
                }
                binary = kind == 1;
                if binary {
                    r.line();
                    if size != 8 || i32::from_le_bytes(r.bytes()?) != 1 {
                        return Err(
                            "binary files need 8-byte sizes and little-endian numbers".into()
                        );
                    }
                }
                version = Some(v);
            }
            "PhysicalNames" => {
                let n: usize = r.parse()?;
                r.line();
                for _ in 0..n {
                    let l = r.line().ok_or("$PhysicalNames ends too early")?;
                    let bad = || format!("{l:?} is not a physical name");
                    let mut w = l.splitn(3, ' ');
                    let mut int = || w.next().and_then(|w| w.parse::<i32>().ok());
                    let key = int().zip(int()).ok_or_else(bad)?;
                    let name = w.next().ok_or_else(bad)?.trim().trim_matches('"');
                    out.names.insert(key, name.to_string());
                }
            }
            "Entities" => {
                let mut counts = [0; 4];
                for c in &mut counts {
                    *c = r.count(4)?;
                }
                out.top = (0..4).rev().find(|d| counts[*d] > 0).unwrap_or(0) as i32;
                for (dim, n) in counts.into_iter().enumerate() {
                    for _ in 0..n {
                        let tag = r.int()?;
                        for _ in 0..if dim == 0 { 3 } else { 6 } {
                            r.real()?;
                        }
                        // A curve that is in a group the other way round
                        // has the group's number with a minus sign.
                        let mut groups: Vec<i32> = r.ints()?.iter().map(|g| g.abs()).collect();
                        groups.dedup();
                        out.entities.push((dim as i32, tag));
                        if dim > 0 {
                            r.ints()?;
                        }
                        // Pairs of a dimension and a number.
                        if dim > 0 && version.as_deref() == Some("4.2") {
                            let n = r.count(2)?;
                            (0..2 * n).try_for_each(|_| r.int().map(drop))?;
                        }
                        if !groups.is_empty() {
                            out.groups.insert((dim as i32, tag), groups);
                        }
                    }
                }
            }
            "Nodes" => {
                let blocks = r.count(1)?;
                let total = r.count(4)?;
                r.skip(2)?;
                out.num_nodes = total;
                if need != Need::Counts {
                    out.nodes.reserve(total);
                }
                for _ in 0..blocks {
                    let dim = r.int()?;
                    r.int()?;
                    let extra = if r.int()? != 0 { dim } else { 0 };
                    let n = r.count(4)?;
                    if need == Need::Counts {
                        r.pass(2 * n, 8 * n * (4 + extra as usize))?;
                        continue;
                    }
                    let tags = (0..n).map(|_| r.size()).collect::<Res<Vec<_>>>()?;
                    for (i, tag) in tags.into_iter().enumerate() {
                        go_on(i)?;
                        let x = [r.real()?, r.real()?, r.real()?];
                        for _ in 0..extra {
                            r.real()?;
                        }
                        out.nodes.push((tag, x));
                    }
                }
            }
            "Elements" => {
                let blocks = r.count(1)?;
                r.skip(3)?;
                for _ in 0..blocks {
                    let (dim, entity, ty) = (r.int()?, r.int()?, r.int()?);
                    let k = nodes_of(ty).ok_or_else(|| not_read(ty))?;
                    let n = r.count(2 * (k + 1))?;
                    let read = match need {
                        Need::All => n,
                        Need::Nodes if dim < out.top => n,
                        _ => 0,
                    };
                    if read < n {
                        r.pass(n, 8 * n * (k + 1))?;
                    }
                    let mut nodes = Vec::with_capacity(read * k);
                    for i in 0..read {
                        go_on(i)?;
                        r.size()?;
                        for _ in 0..k {
                            nodes.push(r.size()?);
                        }
                    }
                    out.blocks.push(Elements {
                        dim,
                        entity,
                        ty,
                        count: n,
                        nodes,
                    });
                }
            }
            "PartitionedEntities" => {
                return Err(
                    "partitioned files are not read; save one file without partitions".into(),
                );
            }
            // Skipped up to its end.
            _ => {
                let end = format!("$End{section}");
                loop {
                    match r.line() {
                        Some(l) if l == end => break,
                        Some(_) => {}
                        None => return Err(format!("${section} has no end")),
                    }
                }
                continue;
            }
        }
        r.binary = false;
        let end = r.word().unwrap_or_default();
        if end != format!("$End{section}") {
            return Err(format!("${section} ends with {end:?}"));
        }
        r.line();
    }
    if version.is_none() {
        return Err("this is not a Gmsh file".into());
    }
    Ok(out)
}
