use super::*;
use proptest::prelude::*;

fn u(s: &str) -> Unit {
    Unit::parse(s).unwrap_or_else(|e| panic!("{s}: {e}"))
}

#[test]
fn a_scale_applies_without_extra_digits() {
    let to_s = |v: f64, unit: &str| u(unit).scale.apply(v);
    assert_eq!(to_s(0.1, "min"), 6.0);
    assert_eq!(to_s(2000.0, "ms"), 2.0);
    assert_eq!(to_s(0.5, "h"), 1800.0);
    assert_eq!(to_s(3.0, "us"), 3e-6);
    let deg = u("deg").scale.apply(180.0);
    assert!((deg - std::f64::consts::PI).abs() < 1e-15);
}

#[test]
fn known_equalities() {
    assert_eq!(u("Pa"), u("N/m^2"));
    assert_eq!(u("J"), u("N*m"));
    assert_eq!(u("J"), u("N m"));
    assert_eq!(u("W"), u("J/s"));
    assert_eq!(u("V"), u("W/A"));
    assert_eq!(u("Hz"), u("1/s"));
    assert_eq!(u("Hz"), u("s^-1"));
    assert_eq!(u("kg*m^-1*s^-2"), u("Pa"));
    assert_eq!(u("kg"), u("1000 g"));
    assert_eq!(u("kPa"), u("10^3 Pa"));
    assert_eq!(u("MPa"), u("N/mm^2"));
    assert_eq!(u("L"), u("dm^3"));
    assert_eq!(u("bar"), u("100 kPa"));
    assert_eq!(u("h"), u("60 min"));
    assert_eq!(u("d"), u("24 h"));
    assert_eq!(u("ft"), u("12 in"));
    assert_eq!(u("W*m^-1*K^-1"), u("W/(m*K)"));
    assert_eq!(u("Ohm"), u("Ω"));
    assert_eq!(u("µm"), u("um"));
    assert_eq!(u("1"), Unit::ONE);
    assert_eq!(u("rad"), Unit::ONE);
    assert_eq!(u("sr"), Unit::ONE);
}

#[test]
fn longest_match_and_prefix_rules() {
    // "min" is the minute, not milli-inch.
    assert_eq!(u("min"), u("60 s"));
    // "cd" is the candela, not centi-day.
    assert_eq!(u("cd").dim, Dim([0, 0, 0, 0, 0, 0, 1]));
    // "da" is deca.
    assert_eq!(u("dam"), u("10 m"));
    // Non-SI units take no prefix.
    assert!(matches!(
        Unit::parse("kmin"),
        Err(UnitsError::UnknownSymbol { .. })
    ));
    assert!(matches!(
        Unit::parse("kin"),
        Err(UnitsError::UnknownSymbol { .. })
    ));
}

#[test]
fn exact_scales() {
    let inch = u("in");
    assert_eq!(
        inch.scale,
        Scale {
            pow10: -4,
            pi_pow: 0,
            num: 254,
            den: 1
        }
    );
    let deg = u("deg");
    assert_eq!(deg.scale.pi_pow, 1);
    assert!((deg.scale.to_f64() - std::f64::consts::PI / 180.0).abs() < 1e-15);
    assert!((u("lbf").scale.to_f64() - 4.4482216152605).abs() < 1e-12);
    assert_eq!(
        u("kPa").scale,
        Scale {
            pow10: 3,
            ..Scale::ONE
        }
    );
    // Canonical scales compare bit for bit.
    assert_eq!(
        Scale::new(0, 0, 2, 5).unwrap(),
        Scale::new(-1, 0, 4, 1).unwrap()
    );
    assert_eq!(
        Scale::new(0, 0, 60, 1).unwrap(),
        Scale {
            pow10: 1,
            pi_pow: 0,
            num: 6,
            den: 1
        }
    );
}

#[test]
fn canonical_forms() {
    assert_eq!(u("Pa").canonical(), "kg*m^-1*s^-2");
    assert_eq!(u("N").canonical(), "kg*m*s^-2");
    assert_eq!(u("kPa").canonical(), "10^3*kg*m^-1*s^-2");
    assert_eq!(u("1").canonical(), "1");
    assert_eq!(u("deg").canonical(), "pi*5*9^-1*10^-2");
    assert_eq!(u("min").canonical(), "6*10*s");
    for s in [
        "Pa", "kPa", "deg", "min", "in", "lbf", "J/(kg*K)", "W/m^2", "mol/L", "1", "cd", "Hz",
    ] {
        assert_eq!(Unit::parse(&u(s).canonical()), Ok(u(s)), "{s}");
    }
}

#[test]
fn errors_have_codes_and_positions() {
    let e = Unit::parse("Pas").unwrap_err();
    assert_eq!(
        e,
        UnitsError::UnknownSymbol {
            symbol: "Pas".into(),
            pos: 0
        }
    );
    assert_eq!(e.code().as_str(), "units.unknown_symbol");
    let e = Unit::parse("s^0.5").unwrap_err();
    assert_eq!(e, UnitsError::NonIntegerExponent { pos: 2 });
    assert_eq!(e.code().as_str(), "units.non_integer_exponent");
    let e = Unit::parse("m*/s").unwrap_err();
    assert!(matches!(e, UnitsError::Syntax { pos: 2, .. }), "{e:?}");
    assert_eq!(e.code().as_str(), "units.syntax");
    assert!(matches!(
        Unit::parse(""),
        Err(UnitsError::Syntax { pos: 0, .. })
    ));
    assert!(matches!(Unit::parse("(m"), Err(UnitsError::Syntax { .. })));
    assert!(matches!(Unit::parse("m)"), Err(UnitsError::Syntax { .. })));
    assert!(matches!(
        Unit::parse("1.5 m"),
        Err(UnitsError::Syntax { .. })
    ));
    assert!(matches!(Unit::parse("0 m"), Err(UnitsError::Syntax { .. })));
    assert!(matches!(Unit::parse("m^"), Err(UnitsError::Syntax { .. })));
    assert!(matches!(Unit::parse("m^200"), Err(UnitsError::Overflow)));
    assert_eq!(
        Unit::parse("m^100").unwrap().powi(2),
        Err(UnitsError::Overflow)
    );
    // The exact scale of lbf^2 does not fit u64 (LLD: num/den are u64).
    assert_eq!(u("lbf").powi(2), Err(UnitsError::Overflow));
    assert_eq!(UnitsError::Overflow.code().as_str(), "units.overflow");
    assert_eq!(
        UnitsError::Overflow.category(),
        fem_ids::Category::InvalidParams
    );
}

#[test]
fn check_reports_match_scale_and_dimension() {
    assert_eq!(check(u("Pa"), u("N/m^2")), UnitCheck::Match);
    let c = check(u("cm"), u("in"));
    assert!(matches!(c, UnitCheck::ScaleMismatch { .. }));
    assert_eq!(
        c.hint().unwrap(),
        "expected cm, found in: values differ by a factor of 2.54"
    );
    assert_eq!(c.code().unwrap().as_str(), "units.mismatch");
    let c = check(u("Pa"), u("m"));
    assert!(matches!(c, UnitCheck::DimMismatch { .. }));
    assert!(check(u("Pa"), u("Pa")).code().is_none());
}

#[test]
fn time_nondimensionalization() {
    // m/s with time_scale 1 min: the value per minute, 60 m.
    let v = nondimensionalize_time(u("m/s"), u("min")).unwrap();
    assert_eq!(v, u("60 m"));
    assert_eq!(nondimensionalize_time(u("s"), u("s")).unwrap(), Unit::ONE);
    assert_eq!(
        nondimensionalize_time(u("Pa"), u("s")).unwrap(),
        u("Pa*s^2")
    );
    assert_eq!(
        nondimensionalize_time(u("Pa"), u("s")).unwrap().dim.0[Dim::T],
        0
    );
    let e = nondimensionalize_time(u("m"), u("m")).unwrap_err();
    assert_eq!(e.code().as_str(), "units.time_scale_not_time");
}

#[test]
fn aliases() {
    let t = UnitTable::builtin()
        .with_aliases(&[
            ("psi".into(), "lbf/in^2".into()),
            ("MPa_eff".into(), "MPa".into()),
            ("ksi".into(), "1000 psi".into()),
        ])
        .unwrap();
    assert_eq!(t.parse("psi").unwrap(), u("lbf/in^2"));
    assert_eq!(t.parse("ksi").unwrap(), t.parse("1000 psi").unwrap());
    assert_eq!(t.parse("MPa_eff/m").unwrap(), u("MPa/m"));
    assert_eq!(t.alias("psi").unwrap().name.as_ref(), "psi");
    assert!((t.parse("psi").unwrap().scale.to_f64() - 6894.757293168361).abs() < 1e-6);
    // Unknown to the built-in table.
    assert!(Unit::parse("psi").is_err());

    let bad = |defs: &[(&str, &str)]| {
        let defs: Vec<_> = defs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        UnitTable::builtin().with_aliases(&defs).unwrap_err()
    };
    assert!(matches!(
        bad(&[("Pa", "N/m^2")]),
        UnitsError::AliasInvalid { .. }
    ));
    assert!(matches!(
        bad(&[("kN", "N")]),
        UnitsError::AliasInvalid { .. }
    ));
    assert!(matches!(
        bad(&[("x", "x*m")]),
        UnitsError::AliasInvalid { .. }
    ));
    assert!(matches!(
        bad(&[("a", "b"), ("b", "m")]),
        UnitsError::AliasInvalid { .. }
    ));
    assert!(matches!(
        bad(&[("a", "m"), ("a", "s")]),
        UnitsError::AliasInvalid { .. }
    ));
    assert!(matches!(
        bad(&[("a1", "m")]),
        UnitsError::AliasInvalid { .. }
    ));
    assert_eq!(bad(&[("x", "x")]).code().as_str(), "units.alias_invalid");
}

#[test]
fn every_builtin_symbol_parses_and_prints_canonically() {
    for (name, _) in table::SYMBOLS.entries() {
        let unit = u(name);
        assert_eq!(Unit::parse(&unit.canonical()), Ok(unit), "{name}");
    }
    for (prefix, _) in table::PREFIXES {
        let unit = u(&format!("{prefix}m"));
        assert_eq!(Unit::parse(&unit.canonical()), Ok(unit), "{prefix}m");
    }
}

#[test]
fn dimensionless() {
    assert!(Unit::ONE.is_dimensionless());
    assert!(u("m/m").is_dimensionless());
    assert!(!u("deg").is_dimensionless()); // dimensionless, but scale π/180
    assert!(!u("m").is_dimensionless());
}

// ---------------------------------------------------------------- properties

fn arb_unit() -> impl Strategy<Value = Unit> {
    let atoms = prop::sample::select(vec![
        "m", "kg", "s", "A", "K", "mol", "cd", "N", "Pa", "J", "W", "min", "in", "deg", "kPa", "L",
        "bar", "mm", "h", "1",
    ]);
    (prop::collection::vec((atoms, -2i8..=2), 1..4)).prop_map(|parts| {
        parts.into_iter().fold(Unit::ONE, |acc, (s, n)| {
            acc.mul(Unit::parse(s).unwrap().powi(n).unwrap()).unwrap()
        })
    })
}

#[test]
fn messages_name_the_aliases() {
    let defs = [("load", "kPa"), ("tick", "ms"), ("one", "1")];
    let defs = defs.map(|(a, b)| (a.to_string(), b.to_string()));
    let t = UnitTable::builtin().with_aliases(&defs).unwrap();
    let load = u("kPa").canonical();
    let m = format!("the value is in {load}, but {} is needed (1)", u("s"));
    assert_eq!(
        t.name_in(&m),
        "the value is in load (kPa), but s is needed (1)"
    );
    assert_eq!(
        UnitTable::builtin().name_in(&m),
        "the value is in kPa, but s is needed (1)"
    );
}

#[test]
fn deep_nesting_is_an_error() {
    let deep = |n: usize| format!("{}m{}", "(".repeat(n), ")".repeat(n));
    assert_eq!(Unit::parse(&deep(100)).unwrap(), Unit::parse("m").unwrap());
    let e = Unit::parse(&deep(200_000)).unwrap_err();
    assert!(e.to_string().contains("at most 100 parentheses"), "{e}");
}

proptest! {
    #[test]
    fn round_trip(a in arb_unit()) {
        prop_assert_eq!(Unit::parse(&a.canonical()), Ok(a));
    }

    #[test]
    fn group_laws(a in arb_unit(), b in arb_unit(), c in arb_unit()) {
        // Exact scales are u64 fractions; skip the rare cases that overflow.
        let all = (|| -> Result<_, UnitsError> {
            Ok((a.mul(b)?, b.mul(a)?, a.mul(b)?.mul(c)?, a.mul(b.mul(c)?)?, a.mul(b)?.div(b)?))
        })();
        prop_assume!(all.is_ok());
        let (ab, ba, ab_c, a_bc, ab_b) = all.unwrap();
        prop_assert_eq!(ab, ba);
        prop_assert_eq!(ab_c, a_bc);
        prop_assert_eq!(ab_b, a);
        prop_assert_eq!(a.mul(Unit::ONE).unwrap(), a);
        prop_assert_eq!(a.div(a).unwrap(), Unit::ONE);
    }

    #[test]
    fn powi_is_repeated_mul(a in arb_unit(), n in 0i8..3) {
        let mut acc = Ok(Unit::ONE);
        for _ in 0..n { acc = acc.and_then(|x: Unit| x.mul(a)); }
        prop_assume!(acc.is_ok());
        let acc = acc.unwrap();
        prop_assert_eq!(a.powi(n).unwrap(), acc);
        prop_assert_eq!(a.powi(-n).unwrap(), Unit::ONE.div(acc).unwrap());
    }

    #[test]
    fn parse_never_panics(s in "\\PC{0,24}") {
        let _ = Unit::parse(&s);
    }

    #[test]
    fn parse_never_panics_on_unit_like_text(s in "[a-zA-Z0-9 ^*/()+.-]{0,24}") {
        let _ = Unit::parse(&s);
    }
}

#[test]
fn people_read_names() {
    for (text, name) in [
        ("kg*m^-1*s^-2", "Pa"),
        ("MPa", "MPa"),
        ("N*m", "J"),
        ("N/m^3", "N/m^3"),
        ("N/mm^3", "N/mm^3"),
        ("W*m^-1*K^-1", "W/(m*K)"),
        ("Pa*s", "Pa*s"),
        ("J/kg/K", "J/(kg*K)"),
        ("mm", "mm"),
        ("mm^-2", "mm^-2"),
        ("3600 s", "h"),
        ("m/s", "m*s^-1"),
        ("s^-1", "s^-1"),
        ("kg*m^-3", "kg*m^-3"),
        ("K", "K"),
        ("1", "1"),
    ] {
        assert_eq!(u(text).readable(), name, "{text}");
        assert_eq!(u(name), u(text), "{text}");
    }
    let t = UnitTable::builtin();
    assert_eq!(t.name_in("5 kg*m^-1*s^-2 or 1 m."), "5 Pa or 1 m.");
}

#[test]
fn a_name_with_a_prefix_has_a_suggestion() {
    let t = UnitTable::builtin();
    for (wrong, meant) in [
        ("Gpascal", "`GPa`"),
        ("megapascal", "`MPa`"),
        ("kilonewtons", "`kN`"),
        ("millimeters", "`mm`"),
        ("kilogram", "`kg`"),
        ("KPa", "`kPa`"),
        ("Nm", "`N*m`"),
    ] {
        assert_eq!(t.meant(wrong).as_deref(), Some(meant), "{wrong}");
    }
}
