# Frequently Asked Questions

Answers are grounded in the repository's own files (`README.md`, `pyproject.toml`, `LICENSE`, `CHANGELOG.md`, `CONTRIBUTING.md`). For terminology, see the [[Glossary|Glossary]]; for the full class list, the [[API-Index|API Index]].

## 1. What is this repository?

`Ai-Enhancements` (package name `nrc-ai`) is a suite of 33 PyTorch modules that replace standard stochastic heuristics — random initialization, uniform dropout, quadratic KV caching, heuristic Adam momentum — with deterministic golden-ratio (φ) geometry, modular-residue exclusion (TUPT), and Lyapunov-bounded stability manifolds (MST / TTT-7). See the [[Architecture-Overview|Architecture Overview]] for the theory and [[API-Index|API Index]] for every class.

## 2. What do I need to run it?

- **Python:** ≥ 3.10 and < 3.14 (`pyproject.toml` `requires-python`).
- **Core dependencies** (installed automatically): `torch>=2.2.0`, `numpy>=1.26.0`, `pyyaml>=6.0`, `transformers>=4.38.0`, `mpmath>=1.3.0`.
- **Dev tools** (optional, for contributors): `pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy` via the `dev` extra.

## 3. How do I install it?

The package is installed from source (it is not on PyPI as of 2026-09-27):

```bash
git clone https://github.com/Nexus-Resonance-Codex/Ai-Enhancements.git
cd Ai-Enhancements
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or with plain `pip`: `python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`.

## 4. Is it production-ready?

Treat it as a **beta**: the package version is `0.1.0b1`, `pyproject.toml` classifies it "Development Status :: 4 - Beta", and `CHANGELOG.md` calls this the "first public beta". The test suite (68 tests, covering module numerics and stability invariants) passes on the hardened build branch, and CI runs tests on Python 3.10–3.12 plus lint and type checks — but evaluate it like research software, not a finished product.

## 5. What license does it use?

- **Code:** GNU Affero General Public License v3.0 ([LICENSE](https://github.com/Nexus-Resonance-Codex/Ai-Enhancements/blob/main/LICENSE)). Note AGPL's network copyleft: if you run modified versions as a network service, you must offer the source.
- **Data & weights:** CC BY-NC-SA 4.0 (LICENSE-DATA) — non-commercial, share-alike.
- **Patents:** a Tesla-style patent pledge (PATENT_PLEDGE.md); **naming:** a trademark policy (TRADEMARK_POLICY.md).

Contributions are accepted under AGPL-3.0 (see [[Contributing-Guide|Contributing Guide]]).

## 6. How is this different from standard PyTorch (or libraries like x-transformers)?

Standard libraries ship stochastic primitives: Xavier/Kaiming random init, uniform dropout, Adam's heuristic β values, quadratic KV caches. `nrc-ai` provides drop-in alternatives grounded in one deterministic framework: e.g. `TripleThetaInitializer` replaces random init with theta-function rotations, `TUPTModularDropout` drops by residue class instead of uniformly, `QRTTurbulenceOptimizer` damps gradients fractally, and `ResonanceShardKVCache` compresses old cache entries into φ⁻ⁿ shards instead of evicting them.

## 7. Where do I start?

1. Read the README's "Complete Drop-in Transformer Example" — it assembles `GoldenFlowNorm`, `HodgePhiTTorsionAttention`, `GoldenSpiralRotaryEmbedding`, and `PhiInfinityLosslessLoRA` into one block.
2. Browse the [[API-Index|API Index]] for exact constructor signatures.
3. Check the module's dedicated wiki page (linked from the API index) for the mathematical anchor.

**Caution:** a number of README quickstart snippets use keyword arguments the constructors don't actually accept (e.g. `normalized_shape`, `max_lyapunov`, `phi_damping`) — always check the [[API-Index|API Index]] signature first. Details in [[Troubleshooting|Troubleshooting]].

## 8. Do I need a GPU?

No. The CI workflow installs the CPU build of PyTorch and runs the full test suite on CPU; everything is verified CPU-compatible. CUDA works through your normal torch install, but no module requires a GPU.

## 9. How do I run the tests?

```bash
pytest tests/ -v
```

The suite collects 68 tests (verified 2026-09-27 on the hardened-build branch), covering each module's numerics and the stability invariants it claims.

## 10. How do I check that my contribution passes the project's checks?

```bash
ruff check src/ tests/        # lint
ruff format --check src/ tests/  # formatting
mypy src/nrc_ai                # type checking (lenient config in pyproject.toml)
```

These are exactly what the CI lint workflow runs. Full workflow in the [[Contributing-Guide|Contributing Guide]].

## 11. What is the vendored `_nrc_math` package?

`src/nrc_ai/_nrc_math/` (modules `phi`, `qrt`, `tupt_exclusion`, `quantum_shadow_veil`, `mst`) is copied **verbatim** from the public Nexus Resonance Codex `NRC` repository (`src/nrc/math/`) so `nrc-ai` installs and imports standalone, without the external NRC core package. It is exempt from docstring-style ruff rules so the upstream formatting stays intact.

## 12. Are the mathematical claims proven?

The repo ships a `proofs/` directory alongside `docs/`, and `CONTRIBUTING.md` asks that mathematical claims in docstrings reference the corresponding proof or derivation where one exists. Treat each module's formula as the project's stated claim (labeled as such on the module wiki pages) and check `proofs/` for the backing derivation.

## 13. How does this repo relate to the main Nexus-Resonance-Codex organization?

This repository is the **PyTorch enhancement suite** of the Nexus Resonance Codex. The org's other repos carry the core NRC mathematics; this repo consumes a vendored copy of that core (`_nrc_math`) and builds the 33 neural-architecture modules on top. The main org page is https://github.com/nexus-resonance-codex.

## 14. Can I use it commercially?

**Code** is AGPL-3.0: you may use it commercially only within AGPL's terms (copyleft applies, including over a network). **Data and weights** are CC BY-NC-SA 4.0: explicitly non-commercial. Note the changelog: the project deliberately removed all commercial-licensing language and `COMMERCIAL_USE.md` in the 0.1.0b1 hardening, so there is no separate commercial license on offer.

## 15. Who maintains it, and how do I report a bug?

The package author is James Trageser (`NexusResonanceCodex@gmail.com`). Use the **issue forms** in the repo's Issues tab (bug report / feature request) — see the [[Contributing-Guide|Contributing Guide]] for what a good report includes. Security issues go through the process in `SECURITY.md`, not public issues.
