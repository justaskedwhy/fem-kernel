//! Registry, lock, TOFU index and update policy (D-016, D-087, D-105).

use std::path::Path;

use fem_host::*;

fn module(root: &Path, dir: &str, id: &str, version: &str) {
    let d = root.join(dir);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join(MANIFEST_FILE),
        format!(
            "manifest_version = 1\n[module]\nid = \"{id}\"\nversion = \"{version}\"\ntype = \"linalg\"\nlicense = \"MIT\"\n[interface]\nimplements = [\"linalg/1\"]\n[[entry.driver]]\ntier = \"T1\"\ncommand = [\"run\"]\n"
        ),
    )
    .unwrap();
    std::fs::write(d.join("solver.py"), "print('hi')\n").unwrap();
}

#[test]
fn the_tree_hash_follows_content_not_timestamps() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    let h1 = tree_hash(&t.path().join("a")).unwrap();
    std::fs::write(t.path().join("a/solver.py"), "print('hi')\n").unwrap();
    assert_eq!(h1, tree_hash(&t.path().join("a")).unwrap());
    std::fs::write(t.path().join("a/solver.py"), "print('bye')\n").unwrap();
    assert_ne!(h1, tree_hash(&t.path().join("a")).unwrap());
    // .git is not part of the module.
    let h2 = tree_hash(&t.path().join("a")).unwrap();
    std::fs::create_dir_all(t.path().join("a/.git")).unwrap();
    std::fs::write(t.path().join("a/.git/HEAD"), "ref").unwrap();
    assert_eq!(h2, tree_hash(&t.path().join("a")).unwrap());
}

#[test]
fn duplicate_and_reserved_ids_are_refused() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    module(t.path(), "b", "org.x.solver", "1.1.0");
    let errs = Registry::scan(&SearchPath::only(
        &[t.path().to_path_buf()],
        Origin::Project,
    ))
    .unwrap_err();
    assert_eq!(errs[0].code.as_str(), "registry.id_duplicate");
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "fem.solver", "1.0.0");
    let errs = Registry::scan(&SearchPath::only(
        &[t.path().to_path_buf()],
        Origin::Project,
    ))
    .unwrap_err();
    assert_eq!(errs[0].code.as_str(), "registry.id_reserved");
}

#[test]
fn resolve_needs_a_version_range_and_suggests_close_names() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.2.0");
    let reg = Registry::scan(&SearchPath::only(
        &[t.path().to_path_buf()],
        Origin::Project,
    ))
    .unwrap();
    assert_eq!(
        reg.resolve("org.x.solver@^1.1")
            .unwrap()
            .version
            .to_string(),
        "1.2.0"
    );
    assert_eq!(
        reg.resolve("org.x.solver@2").unwrap_err().code.as_str(),
        "plan.module_missing"
    );
    let e = reg.resolve("org.x.solvr@1").unwrap_err();
    assert!(e.hint.unwrap_or_default().contains("org.x.solver"));
}

#[test]
fn the_lock_pins_versions_and_hashes_under_the_update_policy() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    let scan = || {
        Registry::scan(&SearchPath::only(
            &[t.path().to_path_buf()],
            Origin::Project,
        ))
        .unwrap()
    };
    let reg = scan();
    let rec = reg.resolve("org.x.solver@1").unwrap().clone();
    let mut lock = ModulesLock::empty();
    assert_eq!(
        check_lock(&lock, &rec, UpdatePolicy::Locked).unwrap(),
        LockState::Unpinned
    );
    lock.pin(&rec);
    assert_eq!(
        check_lock(&lock, &rec, UpdatePolicy::Locked).unwrap(),
        LockState::NotConformant
    );
    let result = |suite: &str, hash: String| {
        let c = serde_json::json!({
            "suite": suite, "level": "basic", "passed": true,
            "kernel_api": KERNEL_API, "tree_hash": hash,
        });
        serde_json::from_value(c).unwrap()
    };
    // A pass of other files says nothing about these (D-105).
    lock.set_conformance(&rec.id, result(CONFORMANCE_SUITE, "0".repeat(64)));
    assert_eq!(
        check_lock(&lock, &rec, UpdatePolicy::Locked).unwrap(),
        LockState::NotConformant
    );
    lock.set_conformance(&rec.id, result("0.9.0", rec.hash.to_hex()));
    assert_eq!(lock.outdated_suite(&rec.id), Some("0.9.0"));
    lock.set_conformance(&rec.id, result(CONFORMANCE_SUITE, rec.hash.to_hex()));
    assert_eq!(lock.outdated_suite(&rec.id), None);
    assert_eq!(
        check_lock(&lock, &rec, UpdatePolicy::Locked).unwrap(),
        LockState::Ok
    );
    // Round trip through the file.
    let p = t.path().join(fem_host::registry::LOCK_FILE);
    lock.save(&p).unwrap();
    let back = ModulesLock::load(&p).unwrap();
    assert_eq!(
        check_lock(&back, &rec, UpdatePolicy::Locked).unwrap(),
        LockState::Ok
    );
    // A minor update: blocked when locked, allowed under minor.
    std::fs::remove_dir_all(t.path().join("a")).unwrap();
    module(t.path(), "a", "org.x.solver", "1.1.0");
    let rec2 = scan().resolve("org.x.solver@1").unwrap().clone();
    assert_eq!(
        check_lock(&lock, &rec2, UpdatePolicy::Locked)
            .unwrap_err()
            .code
            .as_str(),
        "registry.update_blocked"
    );
    assert_eq!(
        check_lock(&lock, &rec2, UpdatePolicy::Patch)
            .unwrap_err()
            .code
            .as_str(),
        "registry.update_blocked"
    );
    assert_eq!(
        check_lock(&lock, &rec2, UpdatePolicy::Minor).unwrap(),
        LockState::Unpinned
    );
}

#[test]
fn tofu_refuses_the_same_version_with_other_content() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    let scan = || {
        Registry::scan(&SearchPath::only(
            &[t.path().to_path_buf()],
            Origin::Project,
        ))
        .unwrap()
    };
    let idx = t.path().join("index");
    let mut tofu = TofuIndex::load(&idx).unwrap();
    let rec = scan().resolve("org.x.solver@1").unwrap().clone();
    assert!(tofu.check_and_record(&rec).unwrap());
    tofu.save().unwrap();
    std::fs::write(t.path().join("a/solver.py"), "changed\n").unwrap();
    let rec2 = scan().resolve("org.x.solver@1").unwrap().clone();
    let mut tofu = TofuIndex::load(&idx).unwrap();
    assert!(!tofu.check_and_record(&rec).unwrap());
    assert_eq!(
        tofu.check_and_record(&rec2).unwrap_err().code.as_str(),
        "registry.version_reused"
    );
}

#[test]
fn diff_lists_changed_files() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    module(t.path(), "b", "org.x.solver", "1.0.1");
    std::fs::write(t.path().join("b/new.txt"), "x").unwrap();
    let (lines, _) = diff(&t.path().join("a"), &t.path().join("b")).unwrap();
    assert!(
        lines.contains(&fem_host::registry::DiffLine::Added("new.txt".into())),
        "{lines:?}"
    );
    assert!(
        lines.contains(&fem_host::registry::DiffLine::Changed(MANIFEST_FILE.into())),
        "{lines:?}"
    );
}
