#![no_main]
//! `from_json` must never panic, for messages and error objects.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = fem_schema::from_json::<fem_schema::Message>(text);
        let _ = fem_schema::from_json::<fem_schema::ErrorObject>(text);
    }
});
