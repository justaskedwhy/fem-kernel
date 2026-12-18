#![no_main]
//! `from_toml` and the diagnostics renderer must never panic.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        if let Err(d) = fem_schema::check_toml::<fem_schema::ProblemFile>("fuzz.toml", text) {
            let _ = d.render("fuzz.toml", text);
        }
        let _ = fem_schema::from_toml::<fem_schema::Manifest>(text);
        let _ = fem_schema::from_toml::<fem_schema::Lock>(text);
    }
});
