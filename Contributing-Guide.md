# Contributing Guide

This is the full contributor guide for the `nrc-ai` package, expanded from `CONTRIBUTING.md`. The project is pure open source: all code contributions are provided under **AGPL-3.0**, and data/weights under **CC BY-NC-SA 4.0**.

Related: [[FAQ|FAQ]] · [[Troubleshooting|Troubleshooting]] · [[Architecture-Deep-Dive|Architecture Deep Dive]]

## 1. Development setup

**Requirements:** Python 3.10–3.13 (`requires-python = ">=3.10,<3.14"`) and, recommended, [`uv`](https://docs.astral.sh/uv/).

```bash
# Clone and enter the repo
git clone https://github.com/Nexus-Resonance-Codex/Ai-Enhancements.git
cd Ai-Enhancements

# Create a virtual environment and install editable with dev tools
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Without `uv`, standard `pip` works the same way:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The `dev` extra installs `pytest`, `pytest-cov`, `hypothesis`, `ruff`, and `mypy`. Confirm the install with `python -c "import nrc_ai; print(nrc_ai.__version__)"` (expect `0.1.0b1`).

## 2. Branch workflow

1. **Fork** the repository (or, if you have write access, branch directly).
2. Create a **feature branch from `main`** with a focused name, e.g. `feature/golden-spiral-rope-v2`. One logical change per PR.
3. Never work on `main` directly, and never force-push to shared branches.

## 3. Code style

Style is enforced by the CI lint workflow (`.github/workflows/lint.yml`); run it locally before opening a PR:

```bash
ruff check src/ tests/          # lint
ruff format --check src/ tests/ # formatting (apply with: ruff format src/ tests/)
mypy src/nrc_ai                 # type checking
```

Key rules (from `pyproject.toml`):

- **Line length 150** (not the ruff default 88).
- New modules need **Google-convention docstrings** and **type annotations on the public API** (ruff enables `ANN` and `D`).
- Import sorting matters (rule `I`).
- Mathematical claims in docstrings should reference the corresponding proof or derivation in `proofs/` or `docs/` where one exists.
- **`src/nrc_ai/_nrc_math/` is vendored verbatim** from the upstream NRC repo — do not reformat or restyle it (it is exempt from docstring-style rules).

## 4. Running tests

```bash
pytest tests/ -v          # full suite: 68 tests
pytest tests/test_<module>.py -v   # one module
```

- Place new tests under `tests/`, named `test_<module>.py`.
- Cover **both** the happy path **and** the stability invariant the module claims (e.g. bounded gradients, non-collapsing representations).
- Property-based tests with `hypothesis` are welcome for numeric invariants.

CI also runs the suite on Python 3.10, 3.11, and 3.12 (3.13 is an experimental, allowed-to-fail job) and gates merges on an aggregate `ci-success` check.

## 5. Adding a new module

1. Create `src/nrc_ai/<module_name>.py` with the class, Google-style docstrings, and typed public API.
2. Export it from `src/nrc_ai/__init__.py` (both the import and the `__all__` list — keep them in sync; the [[API-Index|API Index]] is generated from `__all__`).
3. Add `tests/test_<module_name>.py` covering behavior and the stability invariant.
4. Update documentation if the public API changes: `README.md`, `docs/`, and the module's wiki page.
5. Verify the class is importable: `python -c "from nrc_ai import YourClass"`.

## 6. Pull request process

1. Push your feature branch and open the PR **against `main`**.
2. Complete the PR template checklist.
3. Make sure the full check suite passes locally (Section 3 + Section 4).
4. Update docs if the public API changed (`README.md`, `docs/`, the module wiki page).
5. A maintainer reviews for correctness of **both the code and the underlying mathematics** — be prepared to point at the proof in `proofs/`.

## 7. Reporting bugs and requesting features

Use the **issue forms** in the Issues tab (bug report / feature request). A good bug report includes: `nrc_ai.__version__`, Python and torch versions, a minimal reproducer, and the full traceback. Feature requests should fit the project's scope: deterministic, mathematically grounded PyTorch primitives based on NRC geometry. Security issues follow `SECURITY.md`, not public issues.

## 8. Code of conduct

Be precise, be kind, and cite your math. Disagreements about formulations are settled with derivations, not volume.
