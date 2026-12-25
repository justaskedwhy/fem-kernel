//! Fetches a module's repository for `fem modules add git+...` (D-105).

use std::path::Path;
use std::sync::atomic::AtomicBool;

use fem_ids::codes;
use fem_schema::ErrorObject;

type Res<T> = Result<T, ErrorObject>;

/// A repository checked out in a temporary folder.
pub struct Fetched {
    /// The working tree, removed when dropped.
    pub dir: tempfile::TempDir,
    /// The repository, without the tag.
    pub url: String,
    /// The commit that was checked out, in hex.
    pub commit: String,
}

/// Splits `url[@tag]`; an `@` before the host's end belongs to the address.
fn split(src: &str) -> (&str, Option<&str>) {
    let host = src.find("://").map_or(0, |i| i + 3);
    let path = src[host..].find('/').map_or(src.len(), |i| host + i);
    match src[path..].rfind('@') {
        Some(i) => (&src[..path + i], Some(&src[path + i + 1..])),
        None => (src, None),
    }
}

/// Clones the newest commit of a tag or branch (default: the repository's
/// default branch).
pub fn fetch(src: &str) -> Res<Fetched> {
    let bad = |m: String| ErrorObject::new(codes::PLAN_PROBLEM, format!("git+{src}: {m}"));
    let (url, tag) = split(src);
    if !(url.starts_with("https://") || url.starts_with("file://")) {
        return Err(
            bad("only https:// repositories (and file:// ones) are fetched".into())
                .with_hint("write git+https://host/path/repo@tag"),
        );
    }
    // Checked here so that the message is about the tag, not a remote.
    if tag.is_some_and(|t| t.len() >= 40 && t.bytes().all(|b| b.is_ascii_hexdigit())) {
        return Err(bad("a commit cannot be fetched by its hash".into())
            .with_hint("name a tag or a branch; modules.lock records the commit"));
    }
    let dir = tempfile::tempdir().map_err(|e| bad(e.to_string()))?;
    let stop = AtomicBool::new(false);
    let quiet = || gix::progress::Discard;
    let hint = |e: ErrorObject| {
        e.with_hint("check the address and the tag, and that the repository is public")
    };
    let mut clone = gix::prepare_clone(url, dir.path())
        .map_err(|e| bad(chain(&e)))?
        .with_shallow(gix::remote::fetch::Shallow::DepthAtRemote(
            std::num::NonZeroU32::MIN,
        ))
        .with_ref_name(tag)
        .map_err(|e| bad(chain(&e)))?;
    let (mut checkout, _) = clone
        .fetch_then_checkout(quiet(), &stop)
        .map_err(|e| hint(bad(chain(&e))))?;
    let (repo, _) = checkout
        .main_worktree(quiet(), &stop)
        .map_err(|e| bad(chain(&e)))?;
    let commit = repo.head_id().map_err(|e| bad(chain(&e)))?.to_string();
    no_links(dir.path()).map_err(bad)?;
    if !dir.path().join("fem-module.toml").exists() {
        return Err(
            bad("the repository has no fem-module.toml at its top".into())
                .with_hint("one repository holds one module; clone it and add the folder instead"),
        );
    }
    Ok(Fetched {
        dir,
        url: url.to_string(),
        commit,
    })
}

/// The version a tag names: `v1.2.0` or `1.2.0`.
fn version(tag: &str) -> Option<semver::Version> {
    semver::Version::parse(tag.strip_prefix('v').unwrap_or(tag)).ok()
}

/// The tags of a repository that are versions, the newest first.
pub fn versions(url: &str) -> Res<Vec<(semver::Version, String)>> {
    let bad = |m: String| ErrorObject::new(codes::PLAN_PROBLEM, format!("git+{url}: {m}"));
    let dir = tempfile::tempdir().map_err(|e| bad(e.to_string()))?;
    let repo = gix::init_bare(dir.path()).map_err(|e| bad(chain(&e)))?;
    let hint =
        |e: ErrorObject| e.with_hint("check the network, and that the repository is still there");
    let remote = repo.remote_at(url).map_err(|e| bad(chain(&e)))?;
    let link = remote
        .connect(gix::remote::Direction::Fetch)
        .map_err(|e| hint(bad(chain(&e))))?;
    let all = gix::remote::ref_map::Options {
        prefix_from_spec_as_filter_on_remote: false,
        ..Default::default()
    };
    let (map, _) = link
        .ref_map(gix::progress::Discard, all)
        .map_err(|e| hint(bad(chain(&e))))?;
    let names = map.remote_refs.iter().filter_map(|r| {
        let name = r.unpack().0.to_string();
        let tag = name.strip_prefix("refs/tags/")?.to_string();
        Some((version(&tag)?, tag))
    });
    let mut tags: Vec<_> = names.collect();
    tags.sort();
    tags.reverse();
    Ok(tags)
}

/// An error with its causes on one line.
fn chain(e: &dyn std::error::Error) -> String {
    let mut s = e.to_string();
    let mut next = e.source();
    while let Some(e) = next {
        s.push_str(&format!(": {e}"));
        next = e.source();
    }
    s
}

/// A link in a fetched repository could name any file of this computer, and
/// installing would copy that file.
fn no_links(dir: &Path) -> Result<(), String> {
    for e in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let e = e.map_err(|e| e.to_string())?;
        let ty = e.file_type().map_err(|e| e.to_string())?;
        if ty.is_symlink() {
            let name = e.file_name().to_string_lossy().into_owned();
            return Err(format!(
                "{name} is a symbolic link; modules hold plain files"
            ));
        }
        if ty.is_dir() && e.file_name() != ".git" {
            no_links(&e.path())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tag_is_what_follows_the_path() {
        for (src, want) in [
            (
                "https://h.org/a/b@v1.2",
                ("https://h.org/a/b", Some("v1.2")),
            ),
            ("https://h.org/a/b", ("https://h.org/a/b", None)),
            ("https://me@h.org/a", ("https://me@h.org/a", None)),
            ("file:///x/y@main", ("file:///x/y", Some("main"))),
        ] {
            assert_eq!(split(src), want);
        }
    }

    #[test]
    fn other_addresses_are_refused() {
        for (src, why) in [
            ("ssh://h.org/a", "only https"),
            (
                "https://h.org/a@0123456789012345678901234567890123456789",
                "by its hash",
            ),
        ] {
            let e = fetch(src).err().expect("refused");
            assert!(e.message.contains(why), "{}", e.message);
        }
    }
}
