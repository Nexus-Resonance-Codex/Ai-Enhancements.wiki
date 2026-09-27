# Configuration

This page documents every setting the `nrc-ai` package respects, as defined in
the repository source (`pyproject.toml`, `src/nrc_ai/`).

## Environment variables

**The package reads no environment variables.** A scan of the entire
`src/nrc_ai/` tree for `os.environ`, `os.getenv`, and `environ[...]` returns
zero hits: module behavior is controlled solely by constructor arguments at
instantiation time (e.g. `GoldenFlowNorm(hidden_dim=128, eps=1e-6)`), never by
process environment.

Likewise, the package reads no config files at runtime: `src/nrc_ai/` imports
no YAML/JSON/TOML parsing. The `configs/default.yaml` file in the repo root is
a reference experiment template (NRC constants, model sizes, training
hyperparameters) — it is not loaded by any package code.

## `pyproject.toml` options

The package's behavior as a *build artifact* is governed by `pyproject.toml`.
The sections below are the ones that affect developers and contributors.

### Project metadata and dependency floor

```toml
[project]
name = "nrc-ai"
version = "0.1.0b1"
requires-python = ">=3.10,<3.14"
dependencies = [
    "torch>=2.2.0",
    "numpy>=1.26.0",
    "pyyaml>=6.0",
    "transformers>=4.38.0",
    "mpmath>=1.3.0",
]
```

- **Python floor/ceiling:** 3.10 through 3.13 are accepted; 3.9 and older, or
  3.14 and newer, will make pip refuse the install.
- **Runtime dependency floor:** PyTorch 2.2+, NumPy 1.26+, PyYAML 6+,
  transformers 4.38+, mpmath 1.3+. There is no upper pin, so newer compatible
  releases install normally.

### Dev extras

```toml
[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-cov>=4.1.0",
    "mypy>=1.9.0",
    "ruff>=0.3.0",
    "hypothesis>=6.98.0",
    "mkdocs-material>=9.5.0",
    "mkdocstrings[python]>=0.24.0",
]
```

Installed with `pip install -e ".[dev]"`. These add the test runner,
coverage, linter/formatter, type checker, property-based testing, and the
MkDocs documentation stack.

### Build layout

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/nrc_ai"]
```

The project uses a **`src/` layout**: importable code lives in `src/nrc_ai/`
and is *not* importable from a bare repo checkout — an install
(`pip install -e .`) is required. This is why the
[[Installation-Guide|Installation Guide]] troubleshooting entry for
`ModuleNotFoundError: No module named 'nrc_ai'` exists.

### Ruff (lint/format)

```toml
[tool.ruff]
line-length = 150
target-version = "py312"

[tool.ruff.lint]
select = ["E", "W", "F", "I", "C", "B", "ANN", "D"]
ignore = ["D100", "D104", "ANN101", "ANN204", "ANN001", "ANN201", "ANN205", "D102", "D107", "E501"]

[tool.ruff.lint.per-file-ignores]
"tests/*" = ["D", "ANN", "C901", "E722", "B018"]
"examples/*" = ["D", "ANN", "C901", "E722"]
"proofs/*" = ["D", "ANN", "C901", "E722"]
"src/nrc_ai/_nrc_math/*" = ["D"]
```

- Line length is **150**; the target grammar is Python 3.12.
- Lint rules cover errors, warnings, pyflakes, import sorting, complexity,
  bugbears, annotations, and docstrings (Google convention).
- Tests, examples, and proofs are exempt from docstring/annotation rules;
  the vendored NRC core math under `src/nrc_ai/_nrc_math/` is exempt from
  docstring rules so upstream formatting stays intact.

### Pytest

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
```

Running bare `pytest` from the repo root collects from `tests/`. See the
[[Testing-Guide|Testing Guide]] for the full workflow.

### Mypy

```toml
[tool.mypy]
python_version = "3.12"
ignore_missing_imports = true
follow_imports = "silent"
warn_redundant_casts = false
warn_unused_ignores = false
disallow_any_generics = false
check_untyped_defs = false
disallow_untyped_defs = false
explicit_package_bases = true
namespace_packages = true
mypy_path = "src"
exclude = ["examples", "tests"]
```

Type checking runs as `mypy src/nrc_ai` (per `CONTRIBUTING.md`); examples and
tests are excluded from type checking.

---

## Summary

| Setting kind | Exists? | Where it lives |
|---|---|---|
| Environment variables read by the package | No | — |
| Config files read by the package at runtime | No | — |
| Constructor hyperparameters (per module) | Yes | Each module's `__init__` signature |
| Dependency floors / Python range | Yes | `[project]` in `pyproject.toml` |
| Dev tooling | Yes | `[project.optional-dependencies]` → `".[dev]"` |
| Lint/format rules | Yes | `[tool.ruff]` |
| Test discovery | Yes | `[tool.pytest.ini_options]` (`testpaths = ["tests"]`) |
| Type-check rules | Yes | `[tool.mypy]` |
