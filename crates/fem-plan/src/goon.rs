//! Going on from a checkpoint (`fem run --resume`): whether the problem is
//! still the one it was made for.

use std::collections::BTreeMap;
use std::path::Path;

use toml::{Table, Value};

/// Keys that may change between a run and the one that goes on from it:
/// how long it runs, what is written, when, and on what machine.
const FREE: [&str; 5] = ["time.end", "output", "checkpoint", "expect", "runtime"];

fn free(key: &str) -> bool {
    let rest = |f: &&str| key.strip_prefix(*f);
    let mut rests = FREE.iter().filter_map(rest);
    rests.any(|r| r.is_empty() || r.starts_with(['.', '[']))
}

fn flat(at: &str, v: &Value, out: &mut BTreeMap<String, Value>) {
    match v {
        Value::Table(t) => {
            for (k, v) in t {
                let at = match at {
                    "" => k.clone(),
                    _ => format!("{at}.{k}"),
                };
                flat(&at, v, out);
            }
        }
        // [[bc]] and the like.
        Value::Array(l) if l.iter().any(Value::is_table) => {
            for (n, v) in l.iter().enumerate() {
                flat(&format!("{at}[{n}]"), v, out);
            }
        }
        _ => {
            out.insert(at.into(), v.clone());
        }
    }
}

fn same(a: &Value, b: &Value) -> bool {
    let number = |v: &Value| v.as_float().or(v.as_integer().map(|n| n as f64));
    match (a, b) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        _ => a == b || number(a).is_some_and(|x| number(b) == Some(x)),
    }
}

/// The keys in which two problem files differ, with the old and the new
/// value, but for those that may change.
pub fn changes(old: &str, new: &str) -> Vec<String> {
    let (Ok(a), Ok(b)) = (old.parse::<Table>(), new.parse::<Table>()) else {
        return match old == new {
            true => vec![],
            false => vec!["the text".into()],
        };
    };
    let of = |t: Table| {
        let mut m = BTreeMap::new();
        flat("", &Value::Table(t), &mut m);
        m.retain(|k, _| !free(k));
        m
    };
    let (a, b) = (of(a), of(b));
    let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    let show = |v: Option<&Value>| match v {
        None => "nothing".to_string(),
        Some(v) => {
            let s = v.to_string();
            match s.char_indices().nth(40) {
                Some((n, _)) => format!("{}...", &s[..n]),
                None => s,
            }
        }
    };
    let differ = |k: &&String| match (a.get(*k), b.get(*k)) {
        (Some(x), Some(y)) => !same(x, y),
        _ => true,
    };
    let say = |k: &String| format!("{k} was {}, is {}", show(a.get(k)), show(b.get(k)));
    keys.into_iter().filter(differ).map(say).collect()
}

/// The files a problem reads, as it names them, with their BLAKE3: every
/// value that is the path of a file. Not those of keys that may change.
pub fn input_files(problem: &str, dir: &Path) -> BTreeMap<String, String> {
    fn strings(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) => out.push(s.clone()),
            Value::Array(l) => l.iter().for_each(|v| strings(v, out)),
            _ => {}
        }
    }
    let Ok(t) = problem.parse::<Table>() else {
        return BTreeMap::new();
    };
    let mut all = BTreeMap::new();
    flat("", &Value::Table(t), &mut all);
    all.retain(|k, _| !free(k));
    let mut names = Vec::new();
    all.values().for_each(|v| strings(v, &mut names));
    // A formula is no path, and a folder no input.
    names.retain(|s| s.len() < 1024 && !s.contains('\n') && dir.join(s).is_file());
    let hash = |s: String| {
        let mut h = blake3::Hasher::new();
        h.update_reader(std::fs::File::open(dir.join(&s)).ok()?)
            .ok()?;
        Some((s, h.finalize().to_hex().to_string()))
    };
    names.into_iter().filter_map(hash).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_some_keys_may_change() {
        let old = "# a\n[time]\nend = \"1 s\"\ndt0 = \"0.1 s\"\n[[bc]]\non = \"left\"\nvalue = 1\n[output]\ntimes = { every = 1 }\n";
        // Comments, order, spelling of numbers, and the free keys.
        let same = "[[bc]]\nvalue = 1.0\non = \"left\"\n[time]\ndt0 = \"0.1 s\"\nend = \"2 s\"\n[checkpoint]\nkeep = 3\n[runtime]\nthreads = 1\n[expect]\n\"error.l2\" = 1\n";
        assert!(changes(old, same).is_empty(), "{:?}", changes(old, same));
        let new = old
            .replace("value = 1", "value = 2")
            .replace("0.1 s", "0.2 s");
        assert_eq!(
            changes(old, &format!("{new}[outputs]\na = 1\n")),
            [
                "bc[0].value was 1, is 2",
                "outputs.a was nothing, is 1",
                "time.dt0 was \"0.1 s\", is \"0.2 s\"",
            ]
        );
    }

    #[test]
    fn files_are_found_wherever_they_are_named() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.msh"), "x").unwrap();
        std::fs::write(dir.path().join("b.csv"), "y").unwrap();
        let p = "[geometry]\nfile = \"a.msh\"\n[coefficients]\nk = { file = \"b.csv\" }\nf = \"sin(x)\"\ng = \".\"\n[expect]\nx = \"b.csv\"\n";
        let f = input_files(p, dir.path());
        assert_eq!(f.keys().collect::<Vec<_>>(), ["a.msh", "b.csv"]);
        assert_eq!(f["a.msh"], blake3::hash(b"x").to_hex().to_string());
    }
}
