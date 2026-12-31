//! Tokenizer, recursive-descent parser and canonical printer.

use crate::{Dim, Scale, Unit, UnitsError};

type Resolve<'a> = &'a dyn Fn(&str) -> Option<Unit>;

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Sym(String),
    Num(u64),
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
}

#[derive(Clone, Debug)]
struct Token {
    tok: Tok,
    pos: usize,
    /// Whitespace came right before this token.
    spaced: bool,
}

fn tokenize(text: &str) -> Result<Vec<Token>, UnitsError> {
    let mut out = Vec::new();
    let mut chars = text.char_indices().peekable();
    let mut spaced = false;
    while let Some(&(pos, c)) = chars.peek() {
        if c.is_whitespace() {
            spaced = true;
            chars.next();
            continue;
        }
        let tok = if c.is_alphabetic() || c == '_' {
            let mut s = String::new();
            while let Some(&(_, c)) = chars.peek() {
                if c.is_alphabetic() || c == '_' {
                    s.push(c);
                    chars.next();
                } else {
                    break;
                }
            }
            Tok::Sym(s)
        } else if c.is_ascii_digit() {
            let mut n: u64 = 0;
            while let Some(&(_, c)) = chars.peek() {
                if let Some(d) = c.to_digit(10) {
                    n = n
                        .checked_mul(10)
                        .and_then(|n| n.checked_add(d as u64))
                        .ok_or(UnitsError::Overflow)?;
                    chars.next();
                } else {
                    break;
                }
            }
            if let Some(&(p, '.')) = chars.peek() {
                // A decimal point: after `^` it is a real exponent (D-037),
                // elsewhere just bad syntax.
                let after_caret = out.last().is_some_and(|t: &Token| t.tok == Tok::Caret);
                return Err(if after_caret {
                    UnitsError::NonIntegerExponent { pos }
                } else {
                    UnitsError::Syntax {
                        pos: p,
                        expected: "an integer factor",
                    }
                });
            }
            Tok::Num(n)
        } else {
            chars.next();
            match c {
                '*' | '·' => Tok::Star,
                '/' => Tok::Slash,
                '^' => Tok::Caret,
                '(' => Tok::LParen,
                ')' => Tok::RParen,
                '-' | '+' => {
                    // A sign is only valid right after `^`; the exponent
                    // parser reads it from here.
                    out.push(Token {
                        tok: Tok::Sym(c.to_string()),
                        pos,
                        spaced,
                    });
                    spaced = false;
                    continue;
                }
                _ => {
                    return Err(UnitsError::Syntax {
                        pos,
                        expected: "a unit symbol or operator",
                    });
                }
            }
        };
        out.push(Token { tok, pos, spaced });
        spaced = false;
    }
    Ok(out)
}

const MOST_OPEN: usize = 100;

struct Parser<'a> {
    toks: Vec<Token>,
    i: usize,
    end: usize,
    /// Open parentheses.
    open: usize,
    resolve: Resolve<'a>,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Token> {
        self.toks.get(self.i)
    }

    fn pos(&self) -> usize {
        self.peek().map_or(self.end, |t| t.pos)
    }

    fn starts_atom(t: &Token) -> bool {
        matches!(&t.tok, Tok::Num(_) | Tok::LParen)
            || matches!(&t.tok, Tok::Sym(s) if s != "-" && s != "+")
    }

    fn product(&mut self) -> Result<Unit, UnitsError> {
        let mut acc = self.factor()?;
        while let Some(t) = self.peek() {
            match t.tok {
                Tok::Star => {
                    self.i += 1;
                    acc = acc.mul(self.factor()?)?;
                }
                Tok::Slash => {
                    self.i += 1;
                    acc = acc.div(self.factor()?)?;
                }
                _ if t.spaced && Self::starts_atom(t) => {
                    acc = acc.mul(self.factor()?)?;
                }
                _ => break,
            }
        }
        Ok(acc)
    }

    fn factor(&mut self) -> Result<Unit, UnitsError> {
        let base = self.atom()?;
        if matches!(
            self.peek(),
            Some(Token {
                tok: Tok::Caret,
                ..
            })
        ) {
            self.i += 1;
            let n = self.int()?;
            return base.powi(n);
        }
        Ok(base)
    }

    fn int(&mut self) -> Result<i8, UnitsError> {
        let mut neg = false;
        if let Some(Token {
            tok: Tok::Sym(s), ..
        }) = self.peek()
        {
            if s == "-" || s == "+" {
                neg = s == "-";
                self.i += 1;
            }
        }
        let pos = self.pos();
        match self.peek() {
            Some(Token {
                tok: Tok::Num(n), ..
            }) => {
                let n = *n;
                self.i += 1;
                let v = i64::try_from(n).map_err(|_| UnitsError::Overflow)?;
                i8::try_from(if neg { -v } else { v }).map_err(|_| UnitsError::Overflow)
            }
            _ => Err(UnitsError::Syntax {
                pos,
                expected: "an integer exponent",
            }),
        }
    }

    fn atom(&mut self) -> Result<Unit, UnitsError> {
        let pos = self.pos();
        let Some(t) = self.peek().cloned() else {
            return Err(UnitsError::Syntax {
                pos,
                expected: "a unit",
            });
        };
        self.i += 1;
        match t.tok {
            Tok::Sym(s) if s == "-" || s == "+" => Err(UnitsError::Syntax {
                pos,
                expected: "a unit",
            }),
            Tok::Sym(s) => (self.resolve)(&s).ok_or(UnitsError::UnknownSymbol { symbol: s, pos }),
            Tok::Num(0) => Err(UnitsError::Syntax {
                pos,
                expected: "a positive factor",
            }),
            Tok::Num(n) => Ok(Unit {
                dim: Dim::NONE,
                scale: Scale::new(0, 0, n, 1)?,
            }),
            Tok::LParen => {
                // Each takes a part of the stack.
                if self.open == MOST_OPEN {
                    return Err(UnitsError::Syntax {
                        pos,
                        expected: "at most 100 parentheses inside each other",
                    });
                }
                self.open += 1;
                let inner = self.product()?;
                self.open -= 1;
                match self.peek() {
                    Some(Token {
                        tok: Tok::RParen, ..
                    }) => {
                        self.i += 1;
                        Ok(inner)
                    }
                    _ => Err(UnitsError::Syntax {
                        pos: self.pos(),
                        expected: "`)`",
                    }),
                }
            }
            _ => Err(UnitsError::Syntax {
                pos,
                expected: "a unit",
            }),
        }
    }
}

pub(crate) fn parse(text: &str, resolve: Resolve<'_>) -> Result<Unit, UnitsError> {
    let toks = tokenize(text)?;
    let mut p = Parser {
        toks,
        i: 0,
        open: 0,
        end: text.len(),
        resolve,
    };
    let unit = p.product()?;
    if p.i != p.toks.len() {
        return Err(UnitsError::Syntax {
            pos: p.pos(),
            expected: "`*`, `/` or the end",
        });
    }
    Ok(unit)
}

/// Base symbols in canonical order, with their index in [`Dim`].
const BASE: [(&str, usize); 7] = [
    ("kg", 1),
    ("m", 0),
    ("s", 2),
    ("A", 3),
    ("K", 4),
    ("mol", 5),
    ("cd", 6),
];

pub(crate) fn canonical(u: Unit) -> String {
    let mut parts: Vec<String> = Vec::new();
    let pow = |base: &str, n: i64| {
        if n == 1 {
            base.to_string()
        } else {
            format!("{base}^{n}")
        }
    };
    let s = u.scale;
    if s.pi_pow != 0 {
        parts.push(pow("pi", s.pi_pow as i64));
    }
    if s.num != 1 {
        parts.push(s.num.to_string());
    }
    if s.den != 1 {
        parts.push(format!("{}^-1", s.den));
    }
    // Exponents are i8 in the grammar, so a large power of ten is written
    // in pieces of at most 100.
    let mut p10 = s.pow10 as i64;
    while p10 != 0 {
        let step = p10.clamp(-100, 100);
        parts.push(pow("10", step));
        p10 -= step;
    }
    for (sym, idx) in BASE {
        let n = u.dim.0[idx];
        if n != 0 {
            parts.push(pow(sym, n as i64));
        }
    }
    if parts.is_empty() {
        "1".to_string()
    } else {
        parts.join("*")
    }
}
