#![no_main]
//! Reading a module's `fem-module.toml` or a `modules.lock`, and showing what
//! is wrong with it, must never panic.
use fem_schema::{Lock, Manifest};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    if let Err(d) = fem_schema::check_toml::<Manifest>("fem-module.toml", text) {
        let _ = d.render("fem-module.toml", text);
    }
    if let Err(d) = fem_schema::check_toml::<Lock>("modules.lock", text) {
        let _ = d.render("modules.lock", text);
    }
});
