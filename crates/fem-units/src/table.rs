//! The built-in unit table: SI base and derived units, SI prefixes, a few
//! accepted non-SI units with exact scales, and the built-in aliases
//! (rad, sr, deg). Built at compile time as a static `phf` map.

use crate::{Dim, Scale, Unit};

/// One built-in symbol.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Entry {
    pub unit: Unit,
    /// Whether SI prefixes may be put in front (`km`, `MPa`, `mL`).
    pub prefixable: bool,
}

// Dimension order: L, M, T, I, Θ, N, J.
const fn d(l: i8, m: i8, t: i8, i: i8, th: i8, n: i8, j: i8) -> Dim {
    Dim([l, m, t, i, th, n, j])
}

const fn sc(pow10: i16, pi_pow: i8, num: u64, den: u64) -> Scale {
    // Not necessarily canonical: `lookup` normalizes every result.
    Scale {
        pow10,
        pi_pow,
        num,
        den,
    }
}

const fn e(dim: Dim, scale: Scale, prefixable: bool) -> Entry {
    Entry {
        unit: Unit { dim, scale },
        prefixable,
    }
}

const ONE: Scale = Scale::ONE;
const NODIM: Dim = Dim([0; 7]);

/// Every built-in symbol. Names are matched whole first, then as
/// prefix + name, so "min" is the minute, not a milli-inch.
pub(crate) static SYMBOLS: phf::Map<&'static str, Entry> = phf::phf_map! {
    // SI base units. The kilogram is the gram with prefix k.
    "m" => e(d(1, 0, 0, 0, 0, 0, 0), ONE, true),
    "g" => e(d(0, 1, 0, 0, 0, 0, 0), sc(-3, 0, 1, 1), true),
    "s" => e(d(0, 0, 1, 0, 0, 0, 0), ONE, true),
    "A" => e(d(0, 0, 0, 1, 0, 0, 0), ONE, true),
    "K" => e(d(0, 0, 0, 0, 1, 0, 0), ONE, true),
    "mol" => e(d(0, 0, 0, 0, 0, 1, 0), ONE, true),
    "cd" => e(d(0, 0, 0, 0, 0, 0, 1), ONE, true),
    // Coherent derived units.
    "Hz" => e(d(0, 0, -1, 0, 0, 0, 0), ONE, true),
    "N" => e(d(1, 1, -2, 0, 0, 0, 0), ONE, true),
    "Pa" => e(d(-1, 1, -2, 0, 0, 0, 0), ONE, true),
    "J" => e(d(2, 1, -2, 0, 0, 0, 0), ONE, true),
    "W" => e(d(2, 1, -3, 0, 0, 0, 0), ONE, true),
    "C" => e(d(0, 0, 1, 1, 0, 0, 0), ONE, true),
    "V" => e(d(2, 1, -3, -1, 0, 0, 0), ONE, true),
    "F" => e(d(-2, -1, 4, 2, 0, 0, 0), ONE, true),
    "Ohm" => e(d(2, 1, -3, -2, 0, 0, 0), ONE, true),
    "Ω" => e(d(2, 1, -3, -2, 0, 0, 0), ONE, true),
    "S" => e(d(-2, -1, 3, 2, 0, 0, 0), ONE, true),
    "Wb" => e(d(2, 1, -2, -1, 0, 0, 0), ONE, true),
    "T" => e(d(0, 1, -2, -1, 0, 0, 0), ONE, true),
    "H" => e(d(2, 1, -2, -2, 0, 0, 0), ONE, true),
    "lm" => e(d(0, 0, 0, 0, 0, 0, 1), ONE, true),
    "lx" => e(d(-2, 0, 0, 0, 0, 0, 1), ONE, true),
    "Bq" => e(d(0, 0, -1, 0, 0, 0, 0), ONE, true),
    "Gy" => e(d(2, 0, -2, 0, 0, 0, 0), ONE, true),
    "Sv" => e(d(2, 0, -2, 0, 0, 0, 0), ONE, true),
    "kat" => e(d(0, 0, -1, 0, 0, 1, 0), ONE, true),
    // Accepted non-SI units with exact scales.
    "min" => e(d(0, 0, 1, 0, 0, 0, 0), sc(1, 0, 6, 1), false),
    "h" => e(d(0, 0, 1, 0, 0, 0, 0), sc(2, 0, 36, 1), false),
    "d" => e(d(0, 0, 1, 0, 0, 0, 0), sc(2, 0, 864, 1), false),
    "L" => e(d(3, 0, 0, 0, 0, 0, 0), sc(-3, 0, 1, 1), true),
    "bar" => e(d(-1, 1, -2, 0, 0, 0, 0), sc(5, 0, 1, 1), true),
    "in" => e(d(1, 0, 0, 0, 0, 0, 0), sc(-4, 0, 254, 1), false),
    "ft" => e(d(1, 0, 0, 0, 0, 0, 0), sc(-4, 0, 3048, 1), false),
    "lbf" => e(d(1, 1, -2, 0, 0, 0, 0), sc(-13, 0, 44482216152605, 1), false),
    // Built-in aliases (D-067): dimensionless, but they keep their name.
    "rad" => e(NODIM, ONE, true),
    "sr" => e(NODIM, ONE, true),
    "deg" => e(NODIM, sc(-1, 1, 1, 18), false),
    // π as a factor, so every canonical form parses back (round trip).
    "pi" => e(NODIM, sc(0, 1, 1, 1), false),
};

/// Names of units, in small letters, and what to write for them.
pub(crate) const OTHER: &[(&str, &str)] = &[
    ("wat", "`W`"),
    ("watt", "`W`"),
    ("watts", "`W`"),
    ("newton", "`N`"),
    ("newtons", "`N`"),
    ("joule", "`J`"),
    ("joules", "`J`"),
    ("pascal", "`Pa`"),
    ("pascals", "`Pa`"),
    ("kelvin", "`K`"),
    ("meter", "`m`"),
    ("meters", "`m`"),
    ("metre", "`m`"),
    ("metres", "`m`"),
    ("second", "`s`"),
    ("seconds", "`s`"),
    ("sec", "`s`"),
    ("hour", "`h`"),
    ("hours", "`h`"),
    ("minute", "`min`"),
    ("minutes", "`min`"),
    ("gram", "`g`"),
    ("grams", "`g`"),
    ("ohm", "`Ohm`"),
    ("hertz", "`Hz`"),
    ("psi", "`lbf/in^2`"),
];

/// The prefixes in words, in small letters.
pub(crate) const PREFIX_NAMES: &[(&str, &str)] = &[
    ("giga", "G"),
    ("mega", "M"),
    ("kilo", "k"),
    ("centi", "c"),
    ("milli", "m"),
    ("micro", "u"),
    ("nano", "n"),
];

/// The unit in units with names, when there is a short way to write it:
/// `Pa`, `kN`, `N/m^3`, `W/(m*K)`, `Pa*s`. Units that other quantities have
/// too, such as 1/s, stay as they are.
pub(crate) fn readable(u: Unit) -> Option<String> {
    const NAMED: [&str; 12] = [
        "Pa", "N", "J", "W", "V", "C", "F", "Ohm", "S", "Wb", "T", "H",
    ];
    const SIZES: [&str; 6] = ["", "k", "M", "G", "m", "u"];
    let is = |text: &str| Unit::parse(text).is_ok_and(|x| x == u);
    // Lengths, times and their quotients say best what they are themselves,
    // but not all are in metres and seconds.
    let [length, mass, time, current, kelvin, ..] = u.dim.0;
    if [mass, current, kelvin] == [0; 3] {
        let (names, n): (&[&str], i8) = match (length, time) {
            (0, 0) => return None,
            (n, 0) => (&["mm", "cm", "km", "um", "in", "ft"], n),
            (0, n) => (&["ms", "us", "min", "h", "d"], n),
            _ => return None,
        };
        let all = names.iter().map(|x| match n {
            1 => x.to_string(),
            n => format!("{x}^{n}"),
        });
        return all.into_iter().find(|t| is(t));
    }
    let mut all = Vec::new();
    for size in SIZES {
        all.extend(NAMED.iter().map(|n| format!("{size}{n}")));
    }
    if let Some(one) = all.iter().find(|t| is(t)) {
        return Some(one.clone());
    }
    for size in SIZES {
        for length in ["m", "mm"] {
            for n in ["", "^2", "^3"] {
                let l = format!("{length}{n}");
                let tried = [
                    format!("{size}N/{l}"),
                    format!("{size}W/{l}"),
                    format!("{size}W/({l}*K)"),
                ];
                if let Some(one) = tried.into_iter().find(|t| is(t)) {
                    return Some(one);
                }
            }
        }
        for per in [
            "Pa*s", "N*s/m", "W/K", "J/K", "J/(kg*K)", "Pa/K", "V/m", "A/m^2",
        ] {
            let t = format!("{size}{per}");
            if is(&t) {
                return Some(t);
            }
        }
    }
    None
}

/// SI prefixes with their power of ten. Longest first so "da" wins over "d".
pub(crate) const PREFIXES: &[(&str, i16)] = &[
    ("da", 1),
    ("Q", 30),
    ("R", 27),
    ("Y", 24),
    ("Z", 21),
    ("E", 18),
    ("P", 15),
    ("T", 12),
    ("G", 9),
    ("M", 6),
    ("k", 3),
    ("h", 2),
    ("d", -1),
    ("c", -2),
    ("m", -3),
    ("u", -6),
    ("µ", -6),
    ("μ", -6),
    ("n", -9),
    ("p", -12),
    ("f", -15),
    ("a", -18),
    ("z", -21),
    ("y", -24),
    ("r", -27),
    ("q", -30),
];

/// Looks a symbol up: whole name first, then prefix + prefixable name.
pub(crate) fn lookup(symbol: &str) -> Option<Unit> {
    if let Some(entry) = SYMBOLS.get(symbol) {
        let scale = entry.unit.scale.mul(Scale::ONE).ok()?; // normalizes
        return Some(Unit {
            dim: entry.unit.dim,
            scale,
        });
    }
    for (prefix, pow) in PREFIXES {
        let Some(rest) = symbol.strip_prefix(prefix) else {
            continue;
        };
        match SYMBOLS.get(rest) {
            Some(entry) if entry.prefixable => {
                let scale = entry
                    .unit
                    .scale
                    .mul(Scale {
                        pow10: *pow,
                        ..Scale::ONE
                    })
                    .ok()?;
                return Some(Unit {
                    dim: entry.unit.dim,
                    scale,
                });
            }
            _ => {}
        }
    }
    None
}
