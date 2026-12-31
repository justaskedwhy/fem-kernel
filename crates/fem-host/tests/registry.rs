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
fn the_list_of_this_computer_knows_what_was_tested_and_added() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    let load = || load_module(&t.path().join("a"), Origin::Project).unwrap();
    let file = t.path().join("home/known");
    let mut known = KnownModules::load(&file);
    let rec = load();
    known.check_version(&rec).unwrap();
    known.record_version(&rec).unwrap();
    assert!(!known.trusts(&rec), "added is not tested");
    known.trust(&rec, Trust::Tested).unwrap();
    // Twice is one line.
    KnownModules::load(&file)
        .trust(&rec, Trust::Accepted)
        .unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap().lines().count(), 2);

    std::fs::write(t.path().join("a/solver.py"), "changed\n").unwrap();
    let new = load();
    let known = KnownModules::load(&file);
    assert!(known.trusts(&rec) && !known.trusts(&new));
    known.check_version(&rec).unwrap();
    let e = known.check_version(&new).unwrap_err();
    assert_eq!(e.code.as_str(), "registry.version_reused");
    // The first content stays the one of that version.
    let mut known = known;
    known.record_version(&new).unwrap();
    assert!(KnownModules::load(&file).check_version(&new).is_err());
}

/// `.fem/build.json` is a file of the folder like any other: whatever it
/// lists was left out of the hash.
#[test]
fn only_what_a_build_makes_is_left_out_of_the_hash() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    let dir = t.path().join("a");
    let m = std::fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap();
    let m = m.replace("[\"run\"]", "[\"build/run\"]");
    std::fs::write(dir.join(MANIFEST_FILE), m).unwrap();
    let before = tree_hash(&dir).unwrap();
    let load = || load_module(&dir, Origin::Project).unwrap();
    std::fs::create_dir_all(dir.join("build")).unwrap();
    for f in ["build/run", "build/libpart.so.2"] {
        std::fs::write(dir.join(f), "made here").unwrap();
    }
    let files = ["build/run", "build/libpart.so.2"].map(std::path::PathBuf::from);
    registry::record_built(&dir, &files).unwrap();
    let rec = load();
    assert_eq!(rec.hash, before);
    assert_eq!(rec.built, ["build/libpart.so.2", "build/run"]);
    rec.check_build().unwrap();

    // What was accepted here is the build too.
    let mut known = KnownModules::load(&t.path().join("known"));
    known.trust(&rec, Trust::Accepted).unwrap();
    std::fs::write(dir.join("build/run"), "made elsewhere").unwrap();
    assert_ne!(load().hash, before);
    registry::record_built(&dir, &files).unwrap();
    assert_eq!(load().hash, before);
    assert!(!known.trusts(&load()));

    // Any other file counts, listed or not.
    std::fs::write(dir.join("extra.py"), "print(1)").unwrap();
    let with = tree_hash(&dir).unwrap();
    assert_ne!(with, before);
    let mut more = files.to_vec();
    more.push("extra.py".into());
    registry::record_built(&dir, &more).unwrap();
    assert_eq!(tree_hash(&dir).unwrap(), with);
    std::fs::remove_file(dir.join("extra.py")).unwrap();

    // The build is older than the source.
    registry::record_built(&dir, &files).unwrap();
    std::fs::write(dir.join("solver.py"), "changed").unwrap();
    let e = load().check_build().unwrap_err();
    assert_eq!(e.code.as_str(), "host.build_stale");
    assert!(e.hint.unwrap().contains("fem modules build org.x.solver"));
}

#[test]
fn a_library_outside_of_the_folder_is_refused() {
    let t = tempfile::tempdir().unwrap();
    module(t.path(), "a", "org.x.solver", "1.0.0");
    let file = t.path().join("a").join(MANIFEST_FILE);
    let m = std::fs::read_to_string(&file).unwrap();
    for lib in ["../lib.so", "/usr/lib/lib.so", "build/../../lib.so"] {
        let new = format!("tier = \"T2\"\nlibrary = \"{lib}\"");
        let new = m.replace("tier = \"T1\"\ncommand = [\"run\"]", &new);
        std::fs::write(&file, new).unwrap();
        let e = load_module(&t.path().join("a"), Origin::Project).unwrap_err();
        assert!(
            e.message.contains("outside of the module's folder"),
            "{e:?}"
        );
    }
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
