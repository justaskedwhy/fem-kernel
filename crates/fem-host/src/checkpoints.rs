//! The checkpoints in the folder of a run: which one is the last, and the
//! command that goes on from it.

use std::path::{Path, PathBuf};

use serde_json::Value;

/// loop.json of a checkpoint that is complete.
pub fn read_loop(checkpoint: &Path) -> Option<Value> {
    if !checkpoint.join("manifest.json").exists() {
        return None;
    }
    let text = std::fs::read(checkpoint.join("loop.json")).ok()?;
    serde_json::from_slice(&text).ok()
}

/// The last complete checkpoint of a run: the one after the most steps,
/// whatever its folder is called.
pub fn last_checkpoint(run: &Path) -> Option<(PathBuf, Value)> {
    let dirs = std::fs::read_dir(run.join("checkpoints")).ok()?;
    let all = dirs.flatten().map(|e| e.path());
    let all = all.filter_map(|p| Some((read_loop(&p)?, p)));
    let last = all.max_by_key(|(l, _)| l["step"].as_u64())?;
    Some((last.1, last.0))
}

/// The command that goes on from the last checkpoint of a run, if it has
/// one.
pub fn resume_command(run: &Path) -> Option<String> {
    let (_, l) = last_checkpoint(run)?;
    let mut all = vec!["fem run".to_string()];
    let args = l["command"].as_array().into_iter().flatten();
    all.extend(args.filter_map(Value::as_str).map(quoted));
    if all.len() == 1 {
        all.push("<problem>".into());
    }
    all.push(format!("--resume {}", quoted(&run.display().to_string())));
    Some(all.join(" "))
}

/// A word for the shell.
fn quoted(s: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "_-./=:,+@%".contains(c);
    match !s.is_empty() && s.chars().all(plain) {
        true => s.into(),
        false => format!("'{}'", s.replace('\'', r"'\''")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_checkpoint_has_the_most_steps() {
        let dir = tempfile::tempdir().unwrap();
        let add = |name: &str, step: u64, done: bool| {
            let d = dir.path().join("checkpoints").join(name);
            std::fs::create_dir_all(&d).unwrap();
            let l = format!("{{\"step\": {step}, \"command\": [\"my beam.toml\", \"--dev\"]}}");
            std::fs::write(d.join("loop.json"), l).unwrap();
            if done {
                std::fs::write(d.join("manifest.json"), "{}").unwrap();
            }
        };
        add("step_1000002", 1_000_002, false);
        assert_eq!(last_checkpoint(dir.path()), None);
        assert_eq!(resume_command(dir.path()), None);
        add("step_999999", 999_999, true);
        add("step_1000000", 1_000_000, true);
        let (p, _) = last_checkpoint(dir.path()).unwrap();
        assert!(p.ends_with("step_1000000"), "{}", p.display());
        let c = resume_command(dir.path()).unwrap();
        assert!(
            c.starts_with("fem run 'my beam.toml' --dev --resume "),
            "{c}"
        );
    }
}
