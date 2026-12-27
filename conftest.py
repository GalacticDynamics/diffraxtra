"""Doctest configuration."""

import os
from collections.abc import Callable, Iterable, Sequence
from doctest import ELLIPSIS, NORMALIZE_WHITESPACE

import jax
from sybil import Document, Region, Sybil
from sybil.parsers.myst import (
    CodeBlockParser as MystCodeBlockParser,
    DocTestDirectiveParser as MystDocTestDirectiveParser,
    PythonCodeBlockParser as MystPythonCodeBlockParser,
    SkipParser as MystSkipParser,
)
from sybil.parsers.rest import DocTestParser as ReSTDocTestParser
from sybil.sybil import SybilCollection

jax.config.update("jax_enable_x64", True)  # noqa: FBT003
os.environ.setdefault("MPLBACKEND", "agg")  # the tutorials draw figures

optionflags = ELLIPSIS | NORMALIZE_WHITESPACE


class PyconLexer(MystCodeBlockParser):
    """Find ```` ```pycon ```` blocks, with or without markdown-exec options.

    Sybil's own parser compares the whole info line with the language, so it
    would silently leave out a block like ```` ```pycon exec="on" ````.
    """

    def __call__(self, document: Document) -> Iterable[Region]:
        """Yield each block's source, to be parsed as doctests."""
        for region in self.lexers(document):
            if (region.lexemes["arguments"] or "").split()[:1] == ["pycon"]:
                region.parsed = region.lexemes["source"]
                region.evaluator = self._evaluator
                yield region


class PyconCodeBlockParser(MystPythonCodeBlockParser):
    """Run the doctests in ```` ```pycon ```` blocks."""

    codeblock_parser_class = PyconLexer


parsers: Sequence[Callable[[Document], Iterable[Region]]] = [
    MystDocTestDirectiveParser(optionflags=optionflags),
    MystPythonCodeBlockParser(doctest_optionflags=optionflags),
    MystSkipParser(),
]

docs = Sybil(
    parsers=[*parsers, PyconCodeBlockParser(doctest_optionflags=optionflags)],
    patterns=["*.md"],
)
python = Sybil(
    parsers=[ReSTDocTestParser(optionflags=optionflags), *parsers], patterns=["*.py"]
)

pytest_collect_file = SybilCollection([docs, python]).pytest()
