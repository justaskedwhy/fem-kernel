#![no_main]
//! Whatever the text of a weak form is, the parser answers or refuses; what it
//! takes has a text and a JSON that give the same form again.
use fem_form::{Symbols, derivative, from_json, parse_form, split_time, to_json};
use fem_units::Unit;
use libfuzzer_sys::fuzz_target;

fn symbols() -> Symbols {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.dimensionless_time();
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .trial("w", 2, Unit::ONE)
        .test("z", "w")
        .coefficient("c", 1, Unit::ONE)
        .coefficient("b", 2, Unit::ONE);
    s.define("F = Identity(2) + grad(w)");
    s.define("phi = gamma(2 - alpha)");
    s
}

fuzz_target!(|src: &str| {
    let s = symbols();
    let form = match parse_form(src, &s) {
        Ok(f) => f,
        Err(e) => {
            // The message points into the text.
            let _ = e.to_string();
            return;
        }
    };
    let text = form.text();
    let again = parse_form(&text, &s).unwrap_or_else(|e| panic!("`{text}`: {e}"));
    assert_eq!(again.text(), text);
    let back = from_json(&to_json(&form), &s).unwrap_or_else(|e| panic!("`{text}`: {e}"));
    assert_eq!(back, form);
    let _ = split_time(&form);
    let _ = derivative(&form, "u");
});
