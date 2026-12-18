//! Hand-written Pratt parser for the fixed weak-form syntax (D-032):
//! numbers, names, strings, `+ - * / ^`, function calls `name(args)`,
//! postfix `.T` and side restriction `expr('+')`, and one optional `=`.
//!
//! Binding powers, loosest first: `+ -` 10, `* /` 20, unary `-` 30,
//! `^` 40 (right associative), postfix 50. So `-a^2` is `-(a^2)` and
//! `a^b^c` is `a^(b^c)`.

use crate::error::{FormError, Result, Span};

/// A binary operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `^`
    Pow,
}

/// One node of the parsed text.
#[derive(Clone, Debug, PartialEq)]
pub struct Ast {
    /// What it is.
    pub kind: AstKind,
    /// Where it is in the text.
    pub span: Span,
}

/// The kinds of syntax.
#[derive(Clone, Debug, PartialEq)]
pub enum AstKind {
    /// A number literal (dimensionless).
    Num(f64),
    /// A name: field, test function, coefficient, define, `x`, `n`, `dx` ...
    Name(String),
    /// A string literal, e.g. a measure tag `ds("left")` or a side `'+'`.
    Str(String),
    /// Unary minus.
    Neg(Box<Ast>),
    /// A binary operator.
    Bin(BinOp, Box<Ast>, Box<Ast>),
    /// A function call `name(args)`.
    Call {
        /// The operator name (`ext.<module>.<op>` for module operators).
        name: String,
        /// Where the name is.
        name_span: Span,
        /// The arguments.
        args: Vec<Ast>,
    },
    /// A call on an expression, e.g. `grad(u)('+')` (side restriction).
    Apply(Box<Ast>, Vec<Ast>),
    /// Postfix transpose `A.T`.
    Transpose(Box<Ast>),
    /// `lhs = rhs` (top level only).
    Equation(Box<Ast>, Box<Ast>),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Str(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Dot,
    Eq,
    Eof,
}

fn describe(t: &Tok) -> String {
    match t {
        Tok::Num(x) => format!("number {x}"),
        Tok::Name(n) => format!("'{n}'"),
        Tok::Str(s) => format!("string '{s}'"),
        Tok::Plus => "'+'".into(),
        Tok::Minus => "'-'".into(),
        Tok::Star => "'*'".into(),
        Tok::Slash => "'/'".into(),
        Tok::Caret => "'^'".into(),
        Tok::LParen => "'('".into(),
        Tok::RParen => "')'".into(),
        Tok::Comma => "','".into(),
        Tok::Dot => "'.'".into(),
        Tok::Eq => "'='".into(),
        Tok::Eof => "end of input".into(),
    }
}

fn lex(src: &str) -> Result<Vec<(Tok, Span)>> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let start = i;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let tok = if c.is_ascii_digit()
            || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    i = j;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let text = &src[start..i];
            match text.parse::<f64>() {
                Ok(x) => Tok::Num(x),
                Err(_) => {
                    return Err(FormError::Parse(
                        Span::new(start, i).render(src, &format!("invalid number '{text}'")),
                    ));
                }
            }
        } else if c.is_ascii_alphabetic() || c == b'_' {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            // Module operators are namespaced: ext.<module>.<op> (D-032).
            if &src[start..i] == "ext" {
                while i + 1 < b.len()
                    && b[i] == b'.'
                    && (b[i + 1].is_ascii_alphabetic() || b[i + 1] == b'_')
                {
                    i += 1;
                    while i < b.len()
                        && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'-')
                    {
                        i += 1;
                    }
                }
            }
            Tok::Name(src[start..i].to_string())
        } else if c == b'\'' || c == b'"' {
            i += 1;
            while i < b.len() && b[i] != c {
                i += 1;
            }
            if i >= b.len() {
                return Err(FormError::Parse(
                    Span::new(start, start + 1).render(src, "unterminated string"),
                ));
            }
            i += 1;
            Tok::Str(src[start + 1..i - 1].to_string())
        } else {
            i += 1;
            match c {
                b'+' => Tok::Plus,
                b'-' => Tok::Minus,
                b'*' => Tok::Star,
                b'/' => Tok::Slash,
                b'^' => Tok::Caret,
                b'(' => Tok::LParen,
                b')' => Tok::RParen,
                b',' => Tok::Comma,
                b'.' => Tok::Dot,
                b'=' => Tok::Eq,
                _ => {
                    let ch = src[start..].chars().next().unwrap_or('?');
                    let end = start + ch.len_utf8();
                    return Err(FormError::Parse(
                        Span::new(start, end).render(src, &format!("unexpected character '{ch}'")),
                    ));
                }
            }
        };
        out.push((tok, Span::new(start, i)));
    }
    out.push((Tok::Eof, Span::new(src.len(), src.len())));
    Ok(out)
}

struct Parser<'s> {
    src: &'s str,
    toks: Vec<(Tok, Span)>,
    pos: usize,
}

impl Parser<'_> {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].0
    }

    fn span(&self) -> Span {
        self.toks[self.pos].1
    }

    fn next(&mut self) -> (Tok, Span) {
        let t = self.toks[self.pos].clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn err(&self, span: Span, msg: &str) -> FormError {
        FormError::Parse(span.render(self.src, msg))
    }

    fn expect(&mut self, want: Tok) -> Result<Span> {
        if *self.peek() == want {
            Ok(self.next().1)
        } else {
            Err(self.err(
                self.span(),
                &format!(
                    "expected {} but found {}",
                    describe(&want),
                    describe(self.peek())
                ),
            ))
        }
    }

    fn args(&mut self) -> Result<(Vec<Ast>, Span)> {
        self.expect(Tok::LParen)?;
        let mut args = Vec::new();
        if *self.peek() != Tok::RParen {
            loop {
                args.push(self.expr(0)?);
                if *self.peek() == Tok::Comma {
                    self.next();
                } else {
                    break;
                }
            }
        }
        let end = self.expect(Tok::RParen)?;
        Ok((args, end))
    }

    fn primary(&mut self) -> Result<Ast> {
        let (tok, span) = self.next();
        Ok(match tok {
            Tok::Num(x) => Ast {
                kind: AstKind::Num(x),
                span,
            },
            Tok::Str(s) => Ast {
                kind: AstKind::Str(s),
                span,
            },
            Tok::Name(name) => {
                if *self.peek() == Tok::LParen {
                    let (args, end) = self.args()?;
                    Ast {
                        kind: AstKind::Call {
                            name,
                            name_span: span,
                            args,
                        },
                        span: span.to(end),
                    }
                } else {
                    Ast {
                        kind: AstKind::Name(name),
                        span,
                    }
                }
            }
            Tok::LParen => {
                let inner = self.expr(0)?;
                let end = self.expect(Tok::RParen)?;
                Ast {
                    kind: inner.kind,
                    span: span.to(end),
                }
            }
            Tok::Minus => {
                let arg = self.expr(30)?;
                let s = span.to(arg.span);
                Ast {
                    kind: AstKind::Neg(Box::new(arg)),
                    span: s,
                }
            }
            Tok::Plus => self.expr(30)?,
            other => {
                return Err(self.err(
                    span,
                    &format!("expected an expression but found {}", describe(&other)),
                ));
            }
        })
    }

    fn expr(&mut self, min_bp: u8) -> Result<Ast> {
        let mut lhs = self.primary()?;
        loop {
            let tok = self.peek().clone();
            // Postfix: .T and a call on an expression.
            if tok == Tok::Dot && 50 >= min_bp {
                let dot = self.next().1;
                match self.next() {
                    (Tok::Name(n), s) if n == "T" => {
                        let sp = lhs.span.to(s);
                        lhs = Ast {
                            kind: AstKind::Transpose(Box::new(lhs)),
                            span: sp,
                        };
                        continue;
                    }
                    (t, s) => {
                        return Err(self.err(
                            dot.to(s),
                            &format!("expected 'T' after '.' but found {}", describe(&t)),
                        ));
                    }
                }
            }
            if tok == Tok::LParen && 50 >= min_bp {
                let (args, end) = self.args()?;
                let sp = lhs.span.to(end);
                lhs = Ast {
                    kind: AstKind::Apply(Box::new(lhs), args),
                    span: sp,
                };
                continue;
            }
            let (op, lbp, rbp) = match tok {
                Tok::Plus => (BinOp::Add, 10, 11),
                Tok::Minus => (BinOp::Sub, 10, 11),
                Tok::Star => (BinOp::Mul, 20, 21),
                Tok::Slash => (BinOp::Div, 20, 21),
                Tok::Caret => (BinOp::Pow, 41, 40),
                _ => break,
            };
            if lbp < min_bp {
                break;
            }
            self.next();
            let rhs = self.expr(rbp)?;
            let sp = lhs.span.to(rhs.span);
            lhs = Ast {
                kind: AstKind::Bin(op, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }
}

/// Parses weak-form text into an [`Ast`]. One top-level `=` is allowed
/// (`... = 0`, or `lhs = rhs`, read as `lhs - rhs`).
pub fn parse(src: &str) -> Result<Ast> {
    let toks = lex(src)?;
    let mut p = Parser { src, toks, pos: 0 };
    if *p.peek() == Tok::Eof {
        return Err(p.err(p.span(), "the weak form is empty"));
    }
    let lhs = p.expr(0)?;
    let ast = if *p.peek() == Tok::Eq {
        p.next();
        let rhs = p.expr(0)?;
        let sp = lhs.span.to(rhs.span);
        Ast {
            kind: AstKind::Equation(Box::new(lhs), Box::new(rhs)),
            span: sp,
        }
    } else {
        lhs
    };
    if *p.peek() != Tok::Eof {
        let t = p.peek().clone();
        return Err(p.err(
            p.span(),
            &format!(
                "unexpected {} after the end of the expression",
                describe(&t)
            ),
        ));
    }
    Ok(ast)
}

/// Parses an expression without `=` (defines and macro bodies).
pub(crate) fn parse_expr(src: &str) -> Result<Ast> {
    let ast = parse(src)?;
    if let AstKind::Equation(..) = ast.kind {
        return Err(FormError::Parse(
            ast.span.render(src, "'=' is not allowed here"),
        ));
    }
    Ok(ast)
}

/// Splits `"name = expr"` (a define) into the name and the expression text.
pub(crate) fn split_define(src: &str) -> Result<(String, &str)> {
    let Some(eq) = src.find('=') else {
        return Err(FormError::Parse(
            Span::new(0, src.len()).render(src, "a define must read 'name = expression'"),
        ));
    };
    let name = src[..eq].trim();
    if name.is_empty()
        || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        || name.starts_with(|c: char| c.is_ascii_digit())
    {
        return Err(FormError::Parse(
            Span::new(0, eq).render(src, "a define must read 'name = expression'"),
        ));
    }
    Ok((name.to_string(), &src[eq + 1..]))
}
