"""Nox setup."""

import os
import shutil
from pathlib import Path

import nox
from nox_uv import session

nox.needs_version = ">=2024.3.2"
nox.options.default_venv_backend = "uv"

DIR = Path(__file__).parent.resolve()
FAILED = "&lt;code block:"  # how markdown-exec names a block in a traceback
FIGURE = '```python exec="on" html="on"'


# =============================================================================
# Linting


@session(uv_groups=["lint"], reuse_venv=True)
def lint(s: nox.Session, /) -> None:
    """Run the linter."""
    s.notify("precommit")
    s.notify("pylint")
    s.notify("mypy")


@session(uv_groups=["lint"], reuse_venv=True)
def precommit(s: nox.Session, /) -> None:
    """Run the pre-commit hooks (via prek)."""
    # Not a real commit -- no-commit-to-branch would always fail here, and
    # graphify-update would rebuild the committed graph over every file.
    # Merge into any SKIP already set, rather than clobber it.
    skip = ",".join(
        filter(None, [os.environ.get("SKIP"), "no-commit-to-branch", "graphify-update"])
    )
    s.run("prek", "run", "--all-files", *s.posargs, env={"SKIP": skip})


@session(uv_groups=["lint"], reuse_venv=True)
def pylint(s: nox.Session, /) -> None:
    """Run PyLint."""
    s.run("pylint", "src", *s.posargs)


@session(uv_groups=["lint"], reuse_venv=True)
def mypy(s: nox.Session, /) -> None:
    """Run mypy."""
    s.run("mypy", "src", *s.posargs)


# =============================================================================
# Testing


@session(uv_groups=["test"], reuse_venv=True)
def test(s: nox.Session, /) -> None:
    """Run the tests."""
    s.run("pytest", *s.posargs)


# =============================================================================
# Documentation


@session(uv_groups=["docs"], reuse_venv=True)
def docs(s: nox.Session, /) -> None:
    """Build the docs into site/, failing on warnings. `-- --serve` previews them."""
    s.env["MPLBACKEND"] = "agg"  # pages build in threads, where a GUI backend fails
    if "--serve" in s.posargs:
        s.run("zensical", "serve")
        return
    s.run("zensical", "build", "--strict", "--clean", *s.posargs)
    # `--strict` passes when a figure block raises; its traceback is in the page.
    # It also passes when a block prints nothing, which leaves out the figure.
    pages = "".join(p.read_text("utf-8") for p in Path("site").rglob("*.html"))
    wanted = sum(p.read_text("utf-8").count(FIGURE) for p in Path("docs").rglob("*.md"))
    if FAILED in pages or pages.count('role="img"') != wanted:
        s.error("a figure block raised or printed nothing: look for it in site/")


# =============================================================================
# Packaging


def rm_build(_: nox.Session, /) -> None:
    """Remove the build directory."""
    build_path = DIR.joinpath("build")
    if build_path.exists():
        shutil.rmtree(build_path)


@session(uv_groups=["build"])
def build(s: nox.Session, /) -> None:
    """Build an SDist and wheel."""
    rm_build(s)
    s.run("python", "-m", "build")
