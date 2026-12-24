//! The colours of errors and warnings on a terminal (D-143).
//!
//! [`paint`] works on the finished text, so that taking the colours out gives
//! back exactly what is shown without them, and no colour says something that
//! the words do not. Whether to paint is for the caller to know.

use std::iter::once;

/// ANSI styles, as the numbers between `ESC [` and `m`.
const RED: &str = "1;31";
const YELLOW: &str = "1;33";
const CYAN: &str = "1;36";
const BOLD: &str = "1";
const BLUE: &str = "34";
const GREEN: &str = "32";
const DIM: &str = "2";

/// `text` in `style`; the empty style changes nothing.
fn styled(style: &str, text: &str) -> String {
    match (style, text) {
        ("", _) | (_, "") => text.to_string(),
        _ => format!("\u{1b}[{style}m{text}\u{1b}[0m"),
    }
}

/// The colour of a severity by its name.
fn severity(name: &str) -> Option<&'static str> {
    match name {
        "error" => Some(RED),
        "warning" => Some(YELLOW),
        "note" => Some(CYAN),
        _ => None,
    }
}

/// The style for numbers of errors and warnings: that of the worst.
fn worst(errors: usize, warnings: usize) -> &'static str {
    match (errors, warnings) {
        (0, 0) => GREEN,
        (0, _) => YELLOW,
        _ => RED,
    }
}

/// `text`, which counts findings, in the colour of the worst of them.
pub fn paint_counts(text: &str, errors: usize, warnings: usize) -> String {
    styled(worst(errors, warnings), text)
}

/// `2 errors, 1 warning.`, the last line of a report.
fn footer(line: &str) -> Option<(usize, usize)> {
    let (e, w) = line.strip_suffix('.')?.split_once(", ")?;
    let number = |part: &str, one: &str| {
        let (n, word) = part.split_once(' ')?;
        let same = word.strip_suffix('s').unwrap_or(word) == one;
        n.parse().ok().filter(|_| same)
    };
    Some((number(e, "error")?, number(w, "warning")?))
}

/// Colours a report made by [`crate::Diagnostics::render`], or errors in the
/// same form.
pub fn paint(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    // The colour of the finding, and the style of the note that goes on.
    let (mut finding, mut goes_on) = ("", "");
    for whole in text.split_inclusive('\n') {
        let line = whole.strip_suffix('\n').unwrap_or(whole);
        let inner = line.trim_start();
        let head = line.split_once('[').and_then(|(name, _)| severity(name));
        let bar = line.split_once('│').filter(|(number, _)| {
            let mut c = number.trim().chars();
            c.all(|c| c.is_ascii_digit())
        });
        let done = if let (Some(color), Some(end)) = (head, line.find("]: ")) {
            (finding, goes_on) = (color, "");
            // `]: ` or `] x3: ` ends the code.
            styled(color, &line[..end + 1]) + &styled(BOLD, &line[end + 1..])
        } else if let (Some(color), Some(end)) = (head, line.find(": ")) {
            (finding, goes_on) = (color, "");
            styled(color, &line[..end]) + &styled(BOLD, &line[end..])
        } else if inner.starts_with("┌─") {
            styled(BLUE, line)
        } else if let Some((number, code)) = bar {
            let marks = if number.trim().is_empty() {
                finding
            } else {
                ""
            };
            styled(BLUE, &format!("{number}│")) + &styled(marks, code)
        } else if let Some(note) = inner.strip_prefix("= ") {
            goes_on = match note.split([':', ' ']).next() {
                Some("help") => GREEN,
                Some("note" | "caused") => "",
                _ => DIM,
            };
            styled(goes_on, line)
        } else if let Some((e, w)) = footer(line) {
            goes_on = "";
            paint_counts(line, e, w)
        } else if line.is_empty() {
            goes_on = "";
            String::new()
        } else {
            styled(goes_on, line)
        };
        out.extend(once(done.as_str()).chain(whole.ends_with('\n').then_some("\n")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPORT: &str = "\
error[plan.unknown_tag]: tag \"lfet\" is not one the mesher makes
   ┌─ p.toml:21:6
   │
21 │ on = \"lfet\"
   │      ^^^^^^ did you mean \"left\"?
   │
   = note: a tag is a name
   = help: its tags are left, right
     and top
   = see: fem explain plan.unknown_tag

warning[linalg.fallback] x3: the solver failed
 = caused by [linalg.singular]: NaN

1 error, 1 warning.
";

    /// The text without its colours.
    fn plain(text: &str) -> String {
        let mut parts = text.split("\u{1b}[");
        let first = parts.next().unwrap_or_default().to_string();
        parts.fold(first, |s, p| s + p.split_once('m').unwrap().1)
    }

    #[test]
    fn colours_change_no_word() {
        let said = paint(REPORT);
        assert_eq!(plain(&said), REPORT);
        for part in [
            "\u{1b}[1;31merror[plan.unknown_tag]\u{1b}[0m",
            "\u{1b}[34m   ┌─ p.toml:21:6\u{1b}[0m",
            "\u{1b}[34m21 │\u{1b}[0m on = \"lfet\"\n",
            "\u{1b}[34m   │\u{1b}[0m\u{1b}[1;31m      ^^^^^^ did you mean",
            "\n   = note: a tag is a name\n",
            "\u{1b}[32m   = help: its tags are left, right\u{1b}[0m\n\u{1b}[32m     and top",
            "\u{1b}[2m   = see:",
            "\u{1b}[1;33mwarning[linalg.fallback] x3\u{1b}[0m",
            "\u{1b}[1;31m1 error, 1 warning.\u{1b}[0m",
        ] {
            assert!(said.contains(part), "no {part:?} in {said:?}");
        }
        assert_eq!(
            paint("0 errors, 2 warnings."),
            "\u{1b}[1;33m0 errors, 2 warnings.\u{1b}[0m"
        );
        assert_eq!(
            paint("a plain line; with 2 errors\n"),
            "a plain line; with 2 errors\n"
        );
    }

    #[test]
    fn a_message_is_what_and_why() {
        use crate::diag::what_and_why as split;
        assert_eq!(split("no mesh"), ("no mesh", None));
        assert_eq!(
            split("no mesh; add one\nnow"),
            ("no mesh", Some("add one\nnow"))
        );
        assert_eq!(
            split("bad cells\n  cell 3; flat"),
            ("bad cells", Some("  cell 3; flat"))
        );
        assert_eq!(split("one line\n"), ("one line", None));
    }
}
