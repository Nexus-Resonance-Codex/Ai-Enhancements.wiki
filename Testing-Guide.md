# Testing Guide

How to run the `nrc-ai` test suite, interpret the results, and add new tests.
Prerequisite: the dev install from the [[Installation-Guide|Installation Guide]]
(`pip install -e ".[dev]"`, which provides `pytest`).

## The suite at a glance

- **68 tests** collected from `tests/` (verified with
  `pytest tests/ --collect-only -q`).
- Layout is one file per module: `tests/test_<module>.py` (e.g.
  `tests/test_golden_flow_norm.py`).
- What the 68 tests cover:

| Test file(s) | Tests | Coverage |
|---|---|---|
| `test_enhancements_bulk.py` | 30 | `test_all_py_modules_export` (every name in `nrc_ai.__all__` importable), a parametrized `test_enhancement_instantiation` that instantiates 28 of the 33 exported enhancement classes, and `test_protein_engine_smoke` |
| `test_memory.py` | 4 | `ExecutiveAgent` / `PhiInfinityPersistentMemory` |
| `test_golden_flow_norm.py`, `test_mst_lyapunov.py`, `test_sync_seed.py` | 2 each | Module init + forward/behavior invariants (e.g. norm clamps `1e10`-scale outliers without NaN/Inf) |
| 28 single-test files (`test_e8_basis.py`, `test_entropy_stopping.py`, `test_exclusion_router.py`, `test_floor_sinh.py`, `test_geometric_isomorphism.py`, `test_golden_rope.py`, `test_gtt_entropy.py`, `test_hodge_torsion.py`, `test_lucas_mask.py`, `test_lucas_pell.py`, `test_modular_dropout.py`, `test_navier_stokes.py`, `test_nrc_protein.py`, `test_phi_lora.py`, `test_phi_momentum.py`, `test_phi_sharding.py`, `test_phi_void.py`, `test_phi_weighting.py`, `test_pisano_lr.py`, `test_prime_generation.py`, `test_qrt_attention_bias.py`, `test_qrt_convolution.py`, `test_qrt_optimizer.py`, `test_resonance_kv.py`, `test_shard_folding.py`, `test_shard_unfolder.py`, `test_triple_theta.py`, `test_tupt_pruning.py`) | 1 each | Per-module smoke test: construct the component and exercise its core operation |
| `verify_resonance_parity.py` | 0 (not collected) | Manual double-precision parity sweep script — it is **not** a pytest test (file name does not start with `test_`), so it never runs in the suite |

## Step 1 — Run the full suite

From the repo root, with the venv activated:

```bash
pytest tests/
```

Because `pyproject.toml` sets `testpaths = ["tests"]`, a bare `pytest` does
the same thing.

Expected tail of a healthy run:

```
============================== 68 passed in ~Xs ==============================
```

(Exact timing varies by machine.)

## Step 2 — Run a single file

```bash
pytest tests/test_golden_flow_norm.py
```

## Step 3 — Run a single test

```bash
pytest tests/test_golden_flow_norm.py::test_golden_flow_norm_forward -v
```

Expected output:

```
tests/test_golden_flow_norm.py::test_golden_flow_norm_forward PASSED     [100%]

============================== 1 passed in 4.88s ==============================
```

## Step 4 — Useful variants

```bash
# Verbose: one line per test with PASSED/FAILED
pytest tests/ -v

# Filter by name (runs every test whose id contains the string)
pytest tests/ -k "rope or lora"

# With coverage (pytest-cov comes with the dev extras)
pytest tests/ --cov=nrc_ai

# Show what would run without running it
pytest tests/ --collect-only -q
```

## Interpreting output

- **Dots / `PASSED`** — the assertion held. A clean suite ends with
  `68 passed` and exit code 0.
- **`FAILED`** — pytest prints the failing test id, the source line, and the
  assertion diff. Read the traceback bottom-up: the last lines show the actual
  vs expected values. Fix the code or the expectation, then re-run just that
  test with the `file::test` form from Step 3.
- **Collection errors** (`ERROR` at import time) — almost always mean the
  package is not installed in the active environment; reinstall with
  `pip install -e ".[dev]"` (see the [[Installation-Guide|Installation Guide]]
  troubleshooting table).
- **Warnings** — PyTorch may emit advisory `UserWarning`s (e.g. scheduler
  step ordering); they do not fail the suite.

## Adding a new test

Per `CONTRIBUTING.md`, follow the existing `tests/` layout:

1. Create `tests/test_<module>.py`, where `<module>` is the snake_case module
   file name (e.g. `tests/test_phi_lora.py` for `src/nrc_ai/phi_lora_adapter.py`).
2. Cover **both** the happy path **and** the stability invariant the module
   claims (bounded gradients, non-collapsing representations, no NaN/Inf, …).
3. Property-based tests with `hypothesis` are welcome for numeric invariants.
4. Keep the file's functions annotated (`-> None`) and docstring'd in Google
   convention; tests are exempt from most ruff rules
   (`"tests/*" = ["D", "ANN", "C901", "E722", "B018"]`), but a short docstring
   per test is the house style.

Template (mirrors `tests/test_golden_flow_norm.py`):

```python
"""Tests for <YourModule> module."""

import torch

from nrc_ai.<module_file> import <YourClass>


def test_<your_module>_forward() -> None:
    """Happy path: forward pass preserves shape."""
    mod = <YourClass>(<args>)
    x = torch.randn(2, 4, <dim>)
    out = mod(x)
    assert out.shape == x.shape


def test_<your_module>_stability() -> None:
    """Stability invariant: extreme inputs stay finite and bounded."""
    mod = <YourClass>(<args>)
    x_extreme = torch.randn(2, 4, <dim>) * 1e10
    out = mod(x_extreme)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()
```

5. Run the new file, then the full suite, before opening a PR:

```bash
pytest tests/test_<module>.py -v
pytest tests/
```

The project's CI runs the same `pytest tests/` command, so a locally green
suite is the PR gate for tests.
