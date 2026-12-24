"""Point expressions, as the kernel reads them for ``core.form.eval``: numbers,
names, ``+ - * / ^``, parentheses and a few functions (D-104)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .. import codes
from ..errors import FemError

_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|(\w+)|(.))")

_FUNCTIONS: dict[str, tuple[int, Callable[..., Any]]] = {
    "exp": (1, np.exp),
    "log": (1, np.log),
    "sqrt": (1, np.sqrt),
    "sin": (1, np.sin),
    "cos": (1, np.cos),
    "abs": (1, np.abs),
    "min": (2, np.minimum),
    "max": (2, np.maximum),
    "pow": (2, np.power),
    "atan2": (2, np.arctan2),
    "ifelse": (3, lambda c, a, b: np.where(c > 0, a, b)),
}

#: operator = (how strongly it binds on the left, and on the right)
_BINDS = {"+": (1, 2), "-": (1, 2), "*": (3, 4), "/": (3, 4), "^": (7, 6)}


class _Parser:
    def __init__(self, text: str, names: Mapping[str, Any]) -> None:
        self.text = text
        self.names = names
        self.tokens = [m.groups() for m in _TOKEN.finditer(text.strip())]
        self.at = 0

    def error(self, message: str) -> FemError:
        return FemError(codes.form.parse, f'"{self.text}": {message}')

    def peek(self) -> str | None:
        """The next token when it is an operator."""
        return self.tokens[self.at][2] if self.at < len(self.tokens) else None

    def expect(self, c: str) -> None:
        if self.peek() != c:
            raise self.error(f"expected {c!r}")
        self.at += 1

    def value(self, least: int = 0) -> Any:
        if self.at == len(self.tokens):
            raise self.error("unexpected end of expression")
        number, name, op = self.tokens[self.at]
        self.at += 1
        left: Any
        if number:
            left = np.float64(number)
        elif name:
            left = self.name(name)
        elif op in "+-":
            left = self.value(5)
            left = -left if op == "-" else left
        elif op == "(":
            left = self.value()
            self.expect(")")
        else:
            raise self.error(f"unexpected {op!r}")
        while (op := self.peek()) in _BINDS and _BINDS[op][0] >= least:
            self.at += 1
            right = self.value(_BINDS[op][1])
            if op == "+":
                left = left + right
            elif op == "-":
                left = left - right
            elif op == "*":
                left = left * right
            elif op == "/":
                left = np.divide(left, right)
            else:
                left = np.power(left, right)
        return left

    def name(self, name: str) -> Any:
        if name in self.names:
            v = self.names[name]
            return v() if callable(v) else v
        if name == "pi":
            return np.float64(np.pi)
        if name not in _FUNCTIONS:
            raise self.error(f"unknown name {name!r}")
        count, f = _FUNCTIONS[name]
        self.expect("(")
        args = [self.value()]
        while self.peek() == ",":
            self.at += 1
            args.append(self.value())
        self.expect(")")
        if len(args) != count:
            raise self.error(f"{name} takes {count} argument(s), got {len(args)}")
        return f(*args)


def evaluate(text: str, names: Mapping[str, Any]) -> Any:
    """The value of an expression. A name may stand for a function, which is called
    when the expression uses the name."""
    p = _Parser(text, names)
    with np.errstate(all="ignore"):  # the kernel gives inf and nan too
        v = p.value()
    if p.at != len(p.tokens):
        raise p.error("unexpected text after the expression")
    return v
