# Troubleshooting

Common errors when installing, importing, and running `nrc-ai`, with fixes. Entries marked **[reproduced]** were triggered on the verification machine against branch `cleanup/hardened-build-v0.1.0` (`nrc-ai` 0.1.0b1); entries marked **[from source/config]** follow directly from the code or packaging metadata but were not executed.

Related pages: [[FAQ|FAQ]] · [[API-Index|API Index]] · [[Contributing-Guide|Contributing Guide]]

---

## 1. `TypeError: __init__() got an unexpected keyword argument '...'` **[reproduced]**

**Symptom:** you copy a usage snippet from the README and get, for example:

```
TypeError: PhiShardingCompression.__init__() got an unexpected keyword argument 'in_features'
```

**Cause:** several README quickstart snippets use keyword names that the actual constructors do not accept. The signatures in [[API-Index|API Index]] were extracted from the real source; the README snippets drifted from them.

**Affected constructors and corrections.** The four marked ★ were executed and reproduced; the rest were identified by comparing the README snippets against the real signatures extracted from source (keyword names that do not exist in the constructor):

| README snippet | Actual constructor (use these kwargs) |
|---|---|
| ★ `PhiShardingCompression(in_features=…, out_features=…)` | `PhiShardingCompression(input_dim, compress_dim=512, phi=1.6180339887)` |
| ★ `GoldenFlowNorm(normalized_shape=…)` | `GoldenFlowNorm(hidden_dim, eps=1e-6)` |
| ★ `MSTLyapunovClipping(max_lyapunov=…)` | `MSTLyapunovClipping(clip_val=0.381)` |
| ★ `QRTTurbulenceOptimizer(params, phi_damping=…)` | `QRTTurbulenceOptimizer(params, lr=0.001, beta1=0.9, beta2=0.999)` |

Other README snippets with the same problem (keyword names not in the real signature): `ResonanceShardKVCache(dim=…, num_heads=…, max_shards=…)` → real `(folding_steps, shard_capacity, qsv_seed)`; `LucasWeightedSparseAttention(embed_dim=…, num_heads=…)` → real `(max_seq_length=4096)`; `QRTGeometricAttentionBias(num_heads=…)` → real `(max_seq_len=4096)`; `PisanoModulatedLRSchedule(optimizer, modulo=…, base_lr=…)` → real `(optimizer, pisano_period=24, last_epoch=-1)`; `PhiInfinityShardFolding(dim=…, depth=…)` → real `(k_steps=3, virtual_modulus=1e8)`; `InfiniteEInfinityContextUnfolder(dim=…, depth=…)` → real `(folding_threshold=4096)`; `PhiInfinityPersistentMemory(memory_dim=…)` → real `(hidden_dim, k_steps=4)`; `PhiVoidResonancePositionalEncoding(d_model=…, max_len=…)` → real `(d_model, max_seq_len=8192)`; `NavierStokesDampingRegularizer(viscosity=…)` → real `(damping_strength=0.01)`; `GTTEntropyCollapseRegularizer(weight=…)` → real `(gtt_safe_boundary=10.96)`; `NRCEntropyAttractorEarlyStopping(patience=…, min_delta=…)` → real `(phi_tolerance=0.0001)`; `LucasPellHybridWeightDecay(base_decay=…)` → real `()`; `TUPTExclusionTokenPruning(keep_ratio=…)` → real `()`; `GeometricLatticeIsomorphism(in_dim=…, out_dim=…)` → real `(high_dim_features)`; `NRCProteinFoldingEngine(d_model=…)` → real `(sequence_dim=256, gtt_target_nats=10.96)`.

**Fix:** always construct from the [[API-Index|API Index]] signature. When in doubt, `help(nrc_ai.ClassName)` in your interpreter shows the true signature.

---

## 2. `ModuleNotFoundError: No module named 'nrc_ai'` **[from source/config]**

**Cause:** the package uses a `src/` layout (`src/nrc_ai/`), so it is only importable once installed — running Python from the repo root without installing is not enough.

**Fix:**

```bash
cd Ai-Enhancements
pip install -e .        # or: uv pip install -e ".[dev]"
python -c "import nrc_ai; print(nrc_ai.__version__)"   # expect 0.1.0b1
```

If you cloned the repo for the wiki/source but have the published `nrc-ai` wheel installed elsewhere, check which copy Python resolves: `python -c "import nrc_ai; print(nrc_ai.__file__)"`. The `adapters` submodule exists only in the published 0.1.0 wheel, not on this branch.

---

## 3. `ModuleNotFoundError: No module named 'torch'` (or `numpy`, `mpmath`) **[from source/config]**

**Cause:** every one of the 33 modules does `import torch` at module top level; the vendored `_nrc_math` core imports `numpy` and `mpmath`. These are hard dependencies, not optional.

**Fix:** install the package with its dependencies rather than copying files:

```bash
pip install -e ".[dev]"   # pulls torch>=2.2.0, numpy>=1.26.0, pyyaml>=6.0, transformers>=4.38.0, mpmath>=1.3.0
```

---

## 4. Install fails with "requires-python" / "no matching distribution" **[from source/config]**

**Cause:** `pyproject.toml` declares `requires-python = ">=3.10,<3.14"`. On Python 3.9 or 3.14+, pip refuses to resolve the package.

**Fix:** use a supported interpreter — the CI matrix tests 3.10, 3.11, and 3.12 (3.13 runs as an experimental, allowed-to-fail job). Check yours with `python --version`.

---

## 5. CPU vs GPU / device mismatch **[from source/config]**

**Symptom:** `RuntimeError: Expected all tensors to be on the same device`.

**Cause:** nothing NRC-specific — standard PyTorch behavior. The modules are device-agnostic (`nn.Module` subclasses); CI runs the whole suite on CPU-only torch, so CPU is fully supported. You must move both model and inputs to the same device, e.g. `model.to("cuda"); x = x.to("cuda")`.

---

## 6. Tests fail after a fresh clone **[from source/config]**

Run the suite exactly as CI does, in this order:

```bash
pip install -e ".[dev]"
pytest tests/ -v          # expect: 68 tests collected, all passing
```

Notes:
- `tests/verify_resonance_parity.py` is a standalone script (no `test_` prefix), so pytest does not collect it — run it directly with `python tests/verify_resonance_parity.py` if you want the double-precision parity sweep.
- Tests assume a CPU torch build is fine; GPU is not required.
- If a single module's test fails, run it in isolation to see the assertion: `pytest tests/test_<module>.py -v`.

---

## 7. `ruff` or `mypy` fail on my change **[from source/config]**

**Fix:** run the same commands CI runs (see [[Contributing-Guide|Contributing Guide]]):

```bash
ruff check src/ tests/
ruff format --check src/ tests/     # apply with: ruff format src/ tests/
mypy src/nrc_ai
```

Common gotchas: line length is 150 (not 88); new public APIs need Google-convention docstrings and type annotations (ruff rules `ANN`, `D` are on); the mypy config is lenient (`check_untyped_defs = false`, untyped defs allowed), so a mypy failure usually means a real annotation error, not a missing one. Do not touch `src/nrc_ai/_nrc_math/` formatting — it is vendored verbatim and exempt from docstring-style rules.

---

## 8. `PisanoModulatedLRSchedule` behaves oddly with `torch` schedulers **[from source/config]**

The scheduler subclasses the **private** `torch.optim.lr_scheduler._LRScheduler` API. This works on the supported `torch>=2.2.0` range, but private APIs can change without notice: if a future torch release breaks it, pin `torch` to a known-good version and file an issue so the scheduler can migrate to the public `LRScheduler` base.

---

## Still stuck?

Open a bug report with the issue form (include `nrc_ai.__version__`, your Python and torch versions, and the full traceback) — details in the [[Contributing-Guide|Contributing Guide]].
