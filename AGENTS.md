# diffraxtra — Agent Instructions

`diffraxtra` is a few extras for [`diffrax`](https://docs.kidger.site/diffrax/):
`DiffEqSolver`, an `equinox.Module` that pre-configures `diffrax.diffeqsolve`
behind a callable object; `VectorizedDenseInterpolation`, which makes the
`diffrax.DenseInterpolation` produced by a batched solve evaluable at
arbitrarily-shaped arrays of times; and `ScanAdjoint`, a
`diffrax.AbstractAdjoint` that runs a fixed-step solve as a block-checkpointed
`lax.scan`. A small helper, `fixed_steps`, builds a `diffrax.StepTo` grid for a
fixed number of steps.

The design goal is to extend diffrax without diverging from it: follow diffrax's
own API conventions, keep dependencies minimal, and keep every object a PyTree
that survives `jit`, `vmap` and `grad`. When in doubt, do what diffrax does.

For _using_ diffraxtra from outside this repo — the shape contract, the two call
forms, the `from_` constructors, subclassing the ABCs — read
[skills/diffraxtra/SKILL.md](skills/diffraxtra/SKILL.md). This file is for
working inside the repo.

## Essential Commands

```bash
uv run pytest                # the whole suite (almost entirely doctests)
uv run nox -s test           # the same, in an isolated env
uv run nox -s lint           # chains to `precommit`, `pylint`, and `mypy`
uv run nox -s precommit      # pre-commit on all files
uv run nox -s pylint         # pylint over src/
uv run nox -s mypy           # mypy over src/
uv run nox -s docs           # strict docs build into site/; `-- --serve` previews
uv run nox -s build          # sdist + wheel
```

Always use `uv run` — never bare `python`/`pytest`. The noxfile uses
[`nox-uv`](https://github.com/dantebben/nox-uv): each session declares
`uv_groups=[...]` matching a PEP-735 dependency group in `pyproject.toml`, so a
new session needs its group to exist.

## Architecture

The public API is the eight names re-exported from
[src/diffraxtra/\_\_init\_\_.py](src/diffraxtra/__init__.py); everything else
lives under `src/diffraxtra/_src/` and is private. Each public class is an
abstract/`@final` pair of `equinox.Module`s, with `eqx.AbstractVar` fields on
the ABC.

| Module                                                       | Provides                                                                                                                                                                                                                                                                            |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [\_src/diffeq_abc.py](src/diffraxtra/_src/diffeq_abc.py)     | `AbstractDiffEqSolver`: the five `AbstractVar` fields, the plum-dispatched `__call__` pair that forwards to `dfx.diffeqsolve`, the `params` signature scrape, and four `from_` overloads                                                                                            |
| [\_src/diffeq.py](src/diffraxtra/_src/diffeq.py)             | `DiffEqSolver`: the `@final` concrete module, plus the `default_stepsize_controller` / `default_max_steps` / `default_adjoint` re-exports                                                                                                                                           |
| [\_src/interp.py](src/diffraxtra/_src/interp.py)             | `AbstractVectorizedDenseInterpolation` and `VectorizedDenseInterpolation`: the static `batch_shape` and keyword-only `y_batch_ndim` fields, the batch-flattening `__init__`, the doubly-vmapped `evaluate`, the `DenseInterpolation` property forwards, and three `from_` overloads |
| [\_src/steps.py](src/diffraxtra/_src/steps.py)               | `fixed_steps`: the `optimization_barrier`-wrapped `StepTo` grid and `(t0, t1, StepTo, max_steps)`                                                                                                                                                                                   |
| [\_src/scan_adjoint.py](src/diffraxtra/_src/scan_adjoint.py) | `ScanAdjoint`: a `diffrax.AbstractAdjoint` (not an abstract/final pair) whose `loop` swaps diffrax's outer while loop for a block-checkpointed `lax.scan`                                                                                                                           |
| [\_src/batching.py](src/diffraxtra/_src/batching.py)         | `solve_batched`: the `loop_strategy` / `y0_core_ndim` path of `__call__` — resolves `Determine`, solves the batch as one system (`NoLoop`) or per element through `jaxmore.loop`, and returns it batch-first                                                                        |
| [conftest.py](conftest.py)                                   | sybil collection and x64                                                                                                                                                                                                                                                            |

`__call__` is **two** methods: a `@dispatch`ed positional one on the class, and
a keyword-only overload registered underneath as
`@AbstractDiffEqSolver.__call__.dispatch`, which pops
`t0`/`t1`/`dt0`/`y0`/`args` out of `**kwargs` and re-enters the positional one.
Both are separately `eqx.filter_jit`-wrapped. That is why
`solver(term, t0=..., t1=..., y0=...)` works without `dt0`.

## Defaults are read out of diffrax at import time

[diffeq_abc.py](src/diffraxtra/_src/diffeq_abc.py) does not hard-code
`diffeqsolve`'s defaults. It scrapes them:

```py
params = inspect.signature(dfx.diffeqsolve.__wrapped__).parameters
```

`.__wrapped__` exists only because diffrax wraps `diffeqsolve` in
`eqx.filter_jit`. If upstream stops wrapping it, renames a parameter, or drops
one, **`import diffraxtra` fails** — at import, not at some downstream call
site. `default_saveat`, `default_progress_meter`, `default_event`,
`default_throw` (here) and `default_stepsize_controller`, `default_max_steps`,
`default_adjoint` (in [diffeq.py](src/diffraxtra/_src/diffeq.py)) all come from
this one line, so diffraxtra's "defaults" are whatever the installed diffrax
says they are. A doctest printing `max_steps=4096` is asserting on upstream, not
on us.

## Doctests are the test suite

`tests/` holds the version check, the `subsample` regressions, the
`loop_strategy` tests in `tests/test_loop_strategy.py`, and
[tests/test_scan_adjoint.py](tests/test_scan_adjoint.py), which checks
`ScanAdjoint` against `diffrax.DirectAdjoint`. Everything else collected is an
example run by [sybil](https://sybil.readthedocs.io) from
[conftest.py](conftest.py); `testpaths` is `README.md`, `docs/`, `src/`,
`skills/`, `tests/`.

- **A new public function, field, or `from_` overload needs a doctest**, or it
  ships untested and uncovered. There is no unit-test layer to fall back on.
- `>>>` examples in `src/**.py` are parsed as reST doctests, and in `README.md`
  and `docs/` they go in ` ```pycon ` blocks. ` ```python ` blocks in Markdown
  (i.e. [skills/diffraxtra/SKILL.md](skills/diffraxtra/SKILL.md)) are executed
  by the MyST parser as plain code, so a claim made there only becomes a test if
  you write it as an `assert`. Fence a block ` ```py ` to have it collected but
  not run — use that for examples that are meant to fail or are pseudocode.
  `docs/` and `README.md` take no such block: `tests/test_docs.py` refuses it.
- **diffrax releases print different `repr`s**, and CI tests the oldest and the
  newest. Nothing is skipped for it: the examples elide the parts diffrax owns —
  field ordering, whether defaults are printed, `weak_i64` vs `i64`,
  `<class '...'>` vs the bare path — with `...` under `ELLIPSIS`, and stay exact
  on what diffraxtra owns. A new example that pastes a diffrax `repr` verbatim
  passes locally and fails CI's oldest-dependency job; elide the varying tokens
  instead of guarding it.
- x64 is enabled in `conftest.py`, which is why the examples print `f64[…]`.
- `filterwarnings = ["error"]` — a new warning anywhere is a test failure.
- Output is matched with `ELLIPSIS | NORMALIZE_WHITESPACE`; that is what makes
  the `Solution( t0=f64[], ... )` style of eliding work.

## Documentation

The site is `docs/` built by [Zensical](https://zensical.org) from
[zensical.toml](zensical.toml), in the [Diátaxis](https://diataxis.fr) layout:
`tutorials/`, `how-to/`, `reference/`, `explanation/`, plus `start/`. Read the
Docs builds it from [.readthedocs.yaml](.readthedocs.yaml), and CI runs
`nox -s docs`.

- **A new page goes in the `nav` of `zensical.toml`** and on its section's
  `index.md`.
- **Reference pages are generated** by mkdocstrings from the docstrings, which
  are numpy-style Markdown: `Parameters` and `Returns` sections, no reST roles.
  `griffe-sphinx` turns the `#:` comments above fields into their descriptions.
- **Every example runs under pytest.** `tests/test_docs.py` fails on a code
  block that nothing would run.
- **The tutorials' figures are drawn while the site builds.** Their
  ` ```pycon exec="on" ` blocks run twice, once under pytest, which checks the
  output, and once in the build, where the hidden `python exec="on" html="on"`
  block prints the figure with
  [docs/\_static/figure.py](docs/_static/figure.py). A new block in a tutorial
  needs the same `session`.

## Pitfalls

- **Two fields use a `MISSING` sentinel, and the sentinel is the point.**
  `__call__` defaults both `max_steps` and `event` to `dataclasses.MISSING`, so
  "not passed" (use the field) stays distinguishable from an explicit `None`
  (unbounded / no event). Never "simplify" either default to `None`. `max_steps`
  is additionally `static=True`, so each distinct value is a separate
  compilation. The `max_steps` field defaults to `"auto"`, resolved at solve
  time to `len(ts) - 1` for a `diffrax.StepTo` controller and to the scraped
  `default_max_steps` otherwise.
- **`__call__` is `eqx.filter_jit`-wrapped, twice.** `throw`,
  `vectorize_interpolation`, `y0_core_ndim` and `max_steps` are static, as is
  the `loop_strategy` field; a structurally different `solver` /
  `stepsize_controller` / `adjoint` retraces. Both dispatch overloads need the
  decorator — the keyword one is jitted independently of the positional one it
  delegates to.
- **The classes are not `strict=True`.** Equinox still enforces the
  `AbstractVar` contract, but only at **instantiation**: a subclass that forgets
  a field defines fine and then raises
  `TypeError: Can't instantiate abstract class ... with abstract attributes {'event'}`
  on first construction. Adding an `AbstractVar` to `AbstractDiffEqSolver` is
  therefore a breaking change for every downstream subclass, deferred to
  runtime. That is why `loop_strategy` is a concrete field with a default on the
  ABC, not an `AbstractVar`.
- **The `from_` overloads are module-bottom side effects.** They all shadow one
  name, so `# type: ignore[no-redef]` and ruff's `F811` ignore are load-bearing,
  not noise. Note the asymmetry: solver overloads register on the ABC
  (`AbstractDiffEqSolver.from_`), interpolation overloads register on the
  concrete `VectorizedDenseInterpolation`.
- **`numpy` is imported in `src/` but not declared** in
  `[project.dependencies]`. It arrives transitively.
- **CI runs `--resolution lowest`**, so new code must work on `diffrax>=0.7.1`,
  not just the newest release. Because that lowers _transitive_ deps too, a
  dependency that only publishes an old sdist can break the job during install,
  before a single test runs — hence the transitive lower bounds in
  `constraint-dependencies`.
- **`ScanAdjoint` reaches into diffrax's private loop.** It replaces the
  `outer_while_loop` that `diffrax._integrate.loop` takes and hands back
  diffrax's private `State` and `SaveState`, which is why `pyproject.toml` caps
  `diffrax<0.8`. Before raising the cap, read the new `loop`, `State` and
  `SaveState`, then run `tests/test_scan_adjoint.py` against the oldest and the
  newest diffrax. It requires the same saved times and step counts as
  `DirectAdjoint`, so a change to diffrax's step arithmetic shows up there.
- **Commits use gitmoji** plus conventional commits (`cz_gitmoji`): `✨ feat:`,
  `🐛 fix:`, `📝 docs:`, `💥 boom:`. Match the existing log.
- **When working from a fork, PRs land on `upstream`, not `origin`.** Check
  `git remote -v` before assuming which is which, and note that `main` here
  moves fast. Fetch the upstream `main` immediately before **each** push and
  `gh pr create` — not once per session — and rebase if
  `git rev-list --count HEAD..upstream/main` is non-zero. A stale checkout's
  `git log` looks perfectly healthy, so staleness is invisible without the
  fetch. When asked to fix a "pre-existing failure on `main`", reproduce it
  against a freshly-fetched upstream `main` first: it may already be fixed
  there.
- **Import aliases are enforced by ruff**: `dfx`, `eqx`, `np`. Fields are
  documented with `#:` comments above them, not docstrings below. pylint runs
  over `src/`, so a few `# pylint: disable=` comments are load-bearing too.

## Dependencies

`diffrax>=0.7.1,<0.8`, `equinox>=0.13.1`, `jax>=0.7.2`, `jaxmore>=0.5`,
`jaxtyping>=0.3.7`, `packaging>=23.2` (declared for jaxmore's dependency
`optional-dependencies`), `plum-dispatch>=2.5.7`, `typing_extensions>=4.12.2`;
Python >=3.11. Minimum supported versions follow
[SPEC 0](https://scientific-python.org/specs/spec-0000/).

## Code graph

This repository has a committed graphify knowledge graph at
`graphify-out/graph.json`: every symbol under `src/`, the links between them,
the architectural hubs, and which subsystem each symbol belongs to. It is built
from the source by tree-sitter, so it is as current as the last commit. Tests
are not indexed, so the graph cannot say which tests cover a symbol; grep is the
answer for that.

Querying it is cheaper and more accurate than grepping. The rules:

- For any question about this codebase, query the graph **before** your first
  grep, glob or source-file read:
  - `graphify query "<question>"` — a scoped subgraph for a plain-language
    question
  - `graphify explain "<symbol>"` — one symbol and its neighbours
  - `graphify path "<A>" "<B>"` — how two things connect
  - `graphify-out/GRAPH_REPORT.md` — hubs and subsystems, for broad architecture
    review only (it is not committed; a rebuild writes it)

  Read source files for the lines a query has already located, not to find them.

- Put this rule in every subagent prompt you write that explores the code. A
  subagent that greps from scratch undoes the point of the graph.
- After changing code, refresh it: `PYTHONHASHSEED=0 graphify update . --force`
  — tree-sitter only, no model call, no network. `--force` keeps your rebuild
  equal to the one the commit hook and CI produce; without it the rebuild is
  incremental and drifts.
- The committed graph is built on **Linux**. On Linux, the commit hook refreshes
  it and you commit the result. On macOS or Windows the hook does not rebuild,
  and a rebuild you run is for querying only: graphify builds a slightly
  different graph there, so committing it would be rewritten by the weekly Linux
  job. Run `git restore graphify-out/graph.json` before you stage, and do not
  stage it. The committed graph then lags code that changed since the last Linux
  build; the weekly job brings it up to date.
- Ignore `built_at_commit` in the graph, and `GRAPH_REPORT.md`'s "built from
  commit … compare to check if the graph is stale". `update` leaves that field
  alone when nothing changed and sets it to the current HEAD whenever it
  rebuilds, so it names whichever commit last rebuilt the graph and is not a
  staleness signal. Do not rebuild on the strength of it.
- Use the pinned release, the one in `.pre-commit-config.yaml`, so your rebuild
  clusters the same way the hook does:
  `uvx --python 3.12 --from graphifyy==0.9.130 graphify ...`.
- `graphify-out/graph.json` is generated. Do not read it directly, do not review
  it in a diff, and do not hand-resolve a conflict in it: rebuild it instead.
- Skip the graph only when the task is about the graph tooling itself being
  stale or wrong, or when asked to. An uncommitted or just-rebuilt graph file is
  normal and is not a reason to skip it.

## Further Reading

- [skills/diffraxtra/SKILL.md](skills/diffraxtra/SKILL.md) — using diffraxtra:
  the shape contract, the two call forms, the constructors, subclassing,
  troubleshooting
- [.github/skills/code-review/SKILL.md](.github/skills/code-review/SKILL.md) —
  what to look for when reviewing a diffraxtra change
- [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md) — environment setup
- [README.md](README.md) — install and quick start
- [diffrax docs](https://docs.kidger.site/diffrax/) — the library being extended
