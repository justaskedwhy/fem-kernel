#![no_main]
//! Reading a problem file and showing what is wrong with it must never panic.
use fem_schema::ProblemFile;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    match fem_schema::check_toml::<ProblemFile>("fuzz.toml", text) {
        Ok(_) => assert!(fem_schema::from_toml::<ProblemFile>(text).is_ok()),
        Err(d) => drop(d.render("fuzz.toml", text)),
    }
});
