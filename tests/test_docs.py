"""Check that no example in the docs is left out of the doctest run."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
#: A fenced block: its fence, its info line and its code.
BLOCK = re.compile(r"^[ \t>]*(```|~~~)(.*)\n([\s\S]*?)^[ \t>]*\1", re.MULTILINE)
#: Info lines of the blocks that pytest runs, that the docs build runs (the
#: tutorials' figures), or that hold no Python. Plain `python` blocks would run
#: too, but with no check on what they print, so the docs use `pycon`.
KNOWN = re.compile(r'pycon( exec="on" .*)?|python exec="on" html="on" .*|bash')


def test_every_code_block_is_run():
    """Sybil says nothing about a block it passes over."""
    not_run = []
    for page in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]:
        for _, info, code in BLOCK.findall(page.read_text("utf-8")):
            no_example = info.startswith("pycon") and ">>> " not in code
            if no_example or not KNOWN.fullmatch(info):
                not_run.append((page.name, info, code))
    assert not not_run
