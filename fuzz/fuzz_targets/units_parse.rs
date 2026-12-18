#![no_main]
//! `Unit::parse` must never panic, and whatever parses must round-trip.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        if let Ok(u) = fem_units::Unit::parse(text) {
            assert_eq!(fem_units::Unit::parse(&u.canonical()), Ok(u));
        }
    }
});
