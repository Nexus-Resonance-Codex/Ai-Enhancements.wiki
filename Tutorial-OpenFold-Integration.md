# Tutorial: OpenFold Integration (`integration_openfold.py`)

A walkthrough of `examples/integration_openfold.py` — the script that wraps an OpenFold-style structure module with NRC enhancements for protein-folding stabilization.

**Related pages:** [[Home|Home]] · [[NRC-Protein-Folding-Engine|NRC Protein Folding Engine]] · [[Navier-Stokes-Damping|Navier-Stokes Damping]] · [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]] · [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]] · [[Entropy-Stopping-Criterion|Entropy Stopping Criterion]] · [[Tutorial-Demo-Walkthrough|Demo Walkthrough]]

---

## 1. What the script does

The script demonstrates the NRC enhancement pipeline around a protein structure module:

1. **Mock structure module** — a stand-in for OpenFold's `StructureModule` that maps per-residue features to 3D atom coordinates.
2. **`NRCOpenFoldWrapper`** — wraps any OpenFold-compatible structure module and applies, in order:
   - Enhancement **#6** ([[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]]) — filters per-residue representations through the modular exclusion gate before folding.
   - Enhancement **#10** ([[Navier-Stokes-Damping|Navier-Stokes Damping Regularizer]]) — damps the predicted 3D coordinates, pulling outlier coordinates back toward stable bounds.
   - Enhancement **#19** ([[MST-Lyapunov-Clipping|MST Lyapunov Clipping]]) — clips parameter gradients during training using Lyapunov bounds.
   - Enhancement **#30** ([[Entropy-Stopping-Criterion|NRC Entropy Attractor Early Stopping]]) — demonstrated separately on a simulated loss curve.

**No real OpenFold installation is required.** The script is fully self-contained: it uses `MockStructureModule` and only needs `torch` plus `nrc_ai`. To use it with real OpenFold, replace `MockStructureModule` with `from openfold.model.structure_module import StructureModule` (per the script's own NOTE).

> **⚠ Known issue on branch `cleanup/hardened-build-v0.1.0`:** the script imports from a legacy `enhancements.*` package (`enhancements.entropy_stopping`, `enhancements.exclusion_gradient_router`, …) that does not exist in this branch — the classes now live in `nrc_ai` under their current names. See §6 for the exact import mapping. With those imports fixed, the script runs end-to-end as shown in §5.

---

## 2. Prerequisites

- Python 3.10+, `torch >= 2.0`
- The repository checked out (the script inserts `src/` into `sys.path`)
- No downloads, no GPU, no OpenFold package needed

## 3. How to run it

From the repository root:

```bash
cd Ai-Enhancements
python examples/integration_openfold.py
```

---

## 4. Step-by-step explanation

### Step 1 — Simulate a protein

```python
batch_size, num_residues, feature_dim = 2, 50, 256
single_repr = torch.randn(batch_size, num_residues, feature_dim)
```

Creates random per-residue features for a 50-residue protein, batch of 2 — the same shape a real OpenFold single representation would have.

### Step 2 — Build the NRC-enhanced structure module

```python
base_module = MockStructureModule(input_dim=feature_dim, num_residues=num_residues)
nrc_module = NRCOpenFoldWrapper(base_module)
```

`MockStructureModule` is a single `nn.Linear(256 → 150)` whose output is reshaped to `(batch, 50, 3)` coordinates. The wrapper attaches the three NRC modules:

| Wrapper attribute | Enhancement | Constructor in the script |
|---|---|---|
| `exclusion_router` | #6 | `BiologicalExclusionGradientRouter()` |
| `nrc_damper` | #10 | `NavierStokesDampingRegularizer(damping_strength=0.01)` |
| `gradient_clipper` | #19 | `MSTLyapunovClipping()` |

### Step 3 — Run the NRC-enhanced folding pass

```python
nrc_module.train()
pred_coords = nrc_module(single_repr)
```

Inside `NRCOpenFoldWrapper.forward`:

1. `filtered_repr = self.exclusion_router(single_repr)` — Mod-2187/mod-9 gating of the input representations.
2. `pred_coords = self.structure_module(filtered_repr)` — the base fold.
3. `damped_coords = self.nrc_damper(pred_coords)` — QRT-based damping of the 3D coordinates.
4. Because the module is in **train mode**, every parameter gradient of the structure module is passed through `self.gradient_clipper(...)` (Lyapunov-bounded clipping) before the optimizer would use it.

The script then asserts the output shape is `(2, 50, 3)` and that no NaN/Inf is present.

### Step 4 — Demonstrate entropy-attractor early stopping

A separate loop feeds a simulated decreasing loss curve through the stopping criterion:

```python
stopper = NRCEntropyAttractorEarlyStopping(phi_tolerance=1e-2)
losses = [10.0, 8.5, 7.2, 6.18, 5.25, 4.45, 3.77, 3.2, 2.71]
for epoch, loss in enumerate(losses):
    should_stop = stopper(loss)
    ...
```

Each epoch prints `loss` and `ratio` (previous loss / current loss); a `← STOP` marker would appear if a consecutive-loss ratio landed within `1e-2` of φ (or φ⁻¹).

---

## 5. Expected output (verified)

The full run takes a few seconds on CPU (verified 2026-09-27 with the §6 import fixes):

```
========================================================================
  NRC × OpenFold Integration Demo
  φ    = 1.618033988749895
  φ⁻¹  = 0.618033988749895
========================================================================

[1/4] Simulating protein with 50 residues...
[2/4] Initializing NRC-Enhanced Structure Module...
[3/4] Running NRC-Enhanced Folding...

[4/4] Results:
  Output shape: [2, 50, 3] (batch × residues × xyz)
  Coord range:  [-0.3028, 0.2983]
  Mean coord:   0.007576

── Enhancement #30: Entropy-Attractor Early Stopping ──
  Epoch 1: loss=10.00  ratio=1.0000
  Epoch 2: loss=8.50  ratio=1.0000
  ...
  Epoch 9: loss=2.71  ratio=1.0000

========================================================================
  PROTEIN FOLDING DEMO COMPLETE
  Enhancements Applied: #6, #10, #19, #30
  Nexus Resonance Online. Lattice Projected. φ-Calibrated.
========================================================================
```

Notes on the real output:

- **Coordinate range** (`[-0.3028, 0.2983]`, mean `0.007576`) is illustrative only — inputs are random, so your numbers will differ. The assertions that matter are the shape `(2, 50, 3)` and the absence of NaN/Inf.
- The **`ratio` column reads `1.0000` on every row.** This is genuine script behavior, not a bug in your run: `stopper(loss)` updates the criterion's internal `previous_loss` to the current loss *before* the print statement reads `stopper.previous_loss / loss`, so the ratio is always 1.0. The stopping decision itself is still computed from the true consecutive-loss ratio inside `__call__`.
- **No `← STOP` marker fires** on the sample curve: consecutive ratios (≈1.17–1.18) never come within `1e-2` of φ.

---

## 6. Adapting the script (branch API drift)

Replace the four legacy imports with the current `nrc_ai` names:

| Committed import | Working replacement (this branch) |
|---|---|
| `from enhancements.entropy_stopping import EntropyAttractorStoppingCriterion` | `from nrc_ai import NRCEntropyAttractorEarlyStopping` |
| `from enhancements.exclusion_gradient_router import BiologicalExclusionGradientRouter` | `from nrc_ai import BiologicalExclusionGradientRouter` |
| `from enhancements.mst_lyapunov_clipping import MSTLyapunovGradientClipper` | `from nrc_ai import MSTLyapunovClipping` |
| `from enhancements.navier_stokes_damping import NavierStokesDampingRegulariser` | `from nrc_ai import NavierStokesDampingRegularizer` |

And the three usages: `EntropyAttractorStoppingCriterion(phi_tolerance=1e-2)` → `NRCEntropyAttractorEarlyStopping(phi_tolerance=1e-2)`; `MSTLyapunovGradientClipper()` → `MSTLyapunovClipping()`; `NavierStokesDampingRegulariser(damping_strength=0.01)` → `NavierStokesDampingRegularizer(damping_strength=0.01)`. Everything else in the script runs unchanged.

## 7. Using it with real OpenFold

1. Install OpenFold per its own instructions (it has heavy dependencies: OpenMM, etc.).
2. In the script, replace `MockStructureModule(...)` with the real `StructureModule` from `openfold.model.structure_module`.
3. Feed the real single representation (and, if needed, pair representation) instead of `torch.randn`.
4. Keep the wrapper as-is: the exclusion router, coordinate damper, and train-mode gradient clipping apply to any structure module with the same call signature.

> The `MockStructureModule` output here is random — this demo validates the **integration plumbing and numerical stability**, not folding accuracy.
