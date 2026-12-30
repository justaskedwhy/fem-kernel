"""The Python in the guide (docs/book) does what the pages say: every block of a page runs, one
after the other in one namespace, with the asserts in them."""

import re
from pathlib import Path

import pytest

BOOK = Path(__file__).parents[3] / "docs/book/src"

#: The other pages with Python show parts of a module, or the templates, which have their own test.
PAGES = [
    "types/element.md",
    "types/formulation.md",
    "types/mesher.md",
    "types/time_integrator.md",
    "writing/objects.md",
    "writing/reference-cells.md",
]


def blocks(page: str) -> list[tuple[int, str]]:
    """The line and the text of every Python block, without the template of a module."""
    text = (BOOK / page).read_text(encoding="utf-8")
    found = [
        (text.count("\n", 0, m.start(1)) + 1, m[1])
        for m in re.finditer(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    ]
    return [(line, code) for line, code in found if "Module.from_manifest" not in code]


@pytest.mark.skipif(not BOOK.is_dir(), reason="the guide is not here")
@pytest.mark.parametrize("page", PAGES)
def test_the_blocks_run(page: str) -> None:
    space: dict[str, object] = {}
    found = blocks(page)
    assert found
    for line, code in found:
        # Empty lines before it, so that an error names the line of the page.
        exec(compile("\n" * (line - 1) + code, str(BOOK / page), "exec"), space)  # noqa: S102
