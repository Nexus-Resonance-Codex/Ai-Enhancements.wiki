# Tutorial: Full Demo Walkthrough (`demo_all_enhancements.py`)

A step-by-step walkthrough of `examples/demo_all_enhancements.py` — the script that instantiates every NRC enhancement on synthetic data, runs a forward pass through each one, and validates the outputs.

**Related pages:** [[Home|Home]] · [[Quickstart-Tutorial|Quickstart]] · [[Architecture-Overview|Architecture Overview]] · [[Testing-Guide|Testing Guide]]

---

## 1. What the script does

The demo (author: James Paul Trageser, `@jtrag`) exercises **all 30 enhancements** plus the NRC math foundation, on small synthetic tensors, and checks that every module produces valid output (no NaN / Inf). It is the fastest way to confirm that the package is installed correctly and that every public class can be constructed and called.

The script is organized into five blocks:

| Block | Contents |
|---|---|
| Banner | Prints φ, φ⁻¹, and a Binet-formula sanity check (F₁₀ = 55) |
| NRC Math Foundation | `qrt_damping`, `execute_qrt_damping_tensor`, `mst_step`, `apply_exclusion_gate` from `nrc_ai._nrc_math` |
| Enhancements 1–10 | Core architecture (shard folding, protein engine, GAFEN, init, KV cache, router, attention, embedding, LoRA, damping) |
| Enhancements 11–20 | Generation & stability (prime-density gen, GTT regularizer, optimizers, seed, convolution, sparse mask, weighting, isomorphism, clipping, LR schedule) |
| Enhancements 21–30 | Automation & boundaries (weight decay, token pruning, positional encoding, unfolder, dropout, turbulence optimizer, attention bias, activation, RoPE, early stopping) |

A helper, `check_tensor(name, t)`, asserts that a tensor contains no NaN or Inf and prints a `✓` line with its shape. Optimizer-style enhancements (#13, #21, #26) are instead validated by running one real optimizer step; the schedulers and seed/stopping utilities print a status line.

Shared synthetic data used throughout:

```python
BATCH, SEQ_LEN, EMBED_DIM = 2, 64, 128
NUM_HEADS, HEAD_DIM, VOCAB = 4, 32, 1000
x       = torch.randn(BATCH, SEQ_LEN, EMBED_DIM)   # hidden states
x_small = torch.randn(BATCH, SEQ_LEN, 32)
tokens  = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))  # token ids
```

---

## 2. Prerequisites

- Python 3.10+ with `torch >= 2.0` installed
- The repository checked out (the script adds `src/` to `sys.path` itself, so `pip install -e .` is optional but recommended — see [[Installation-Guide|Installation Guide]])

## 3. How to run it

From the repository root:

```bash
cd Ai-Enhancements
python examples/demo_all_enhancements.py
```

Runtime is a few seconds on CPU. No network access or GPU is required.

> **⚠ Known issue on branch `cleanup/hardened-build-v0.1.0`:** the script as committed does **not** run cleanly on this branch — several constructor and call signatures have drifted since the script was written. See §6 for the exact fixes. With those fixes applied, the full run below is the verified output.

---

## 4. Section-by-section explanation

### 4.1 Banner and math foundation

The banner prints the golden-ratio constants and verifies the Binet formula:

```
φ  = 1.618033988749895
φ⁻¹= 0.618033988749895
F₁₀= 55.0  (Binet check)
```

The foundation block then checks the four low-level math utilities:

- `qrt_damping(x)` — the QRT wave function on `(2, 64, 128)`
- `execute_qrt_damping_tensor(x)` — the tensor alias of the same function
- `mst_step(...)` — the MST step on a 4-element vector
- `apply_exclusion_gate(arange(20))` — the TTT modular-residue gate on 20 values

### 4.2 Enhancements 1–10 (Core Architecture)

| # | Class | What the demo does |
|---|---|---|
| 01 | [[Phi-Infinity-Shard-Folding|PhiInfinityShardFolding]] | `PhiInfinityShardFolding(k_steps=3)(x)` |
| 02 | [[NRC-Protein-Folding-Engine|NRCProteinFoldingEngine]] | `NRCProteinFoldingEngine(sequence_dim=128)(x)` — dim must match input |
| 03 | [[Golden-Flow-Norm|GoldenFlowNorm]] | `GoldenFlowNorm(hidden_dim=128)(x)` |
| 04 | [[Triple-Theta-Initializer|TripleThetaInitializer]] | `TripleThetaInitializer(128, 128)` — an `nn.Linear` subclass whose weights are triple-theta initialized at construction; demo checks `.weight` |
| 05 | [[Resonance-Shard-KV-Cache|ResonanceShardKVCache]] | `ResonanceShardKVCache()(k_cache, v_cache)` on `(2, 4, 64, 32)` K/V |
| 06 | [[Biological-Exclusion-Gradient-Router|BiologicalExclusionGradientRouter]] | `(x)` |
| 07 | [[Hodge-Phi-Torsion-Attention|HodgePhiTTorsionAttention]] | `(embed_dim=128, num_heads=4)(x)` |
| 08 | [[E8-Golden-Basis-Embedding|E8GoldenBasisEmbedding]] | `(num_embeddings=1000, embedding_dim=128)(tokens)` |
| 09 | [[Phi-Infinity-Lossless-LoRA|PhiInfinityLosslessLoRA]] | `(in_features=128, out_features=128, rank=16)(x)` |
| 10 | [[Navier-Stokes-Damping|NavierStokesDampingRegularizer]] | `(damping_strength=0.01)(x)` |

### 4.3 Enhancements 11–20 (Generation & Stability)

| # | Class | What the demo does |
|---|---|---|
| 11 | [[Prime-Density-Generation|PrimeDensityConditionedGeneration]] | `(vocab_size=1000)(tokens, logits)` — takes **both** input ids and next-step logits `(2, 1000)` |
| 12 | [[GTT-Entropy-Regularizer|GTTEntropyCollapseRegularizer]] | `(x)` |
| 13 | [[Phi-Inverse-Momentum|PhiInverseMomentumAccelerator]] | Optimizer on a dummy `nn.Linear`; one `loss.backward()` + `step()` |
| 14 | [[TUPT-Sync-Seed|TUPTSyncSeed]] | `TUPTSyncSeed().synchronize()` — locks torch/CPU/CUDA RNGs |
| 15 | [[QRT-Convolution|QRTKernelConvolution]] | `(in_channels=128, out_channels=128, kernel_size=3, padding=1)` on a **4-D** input `(2, 128, 8, 64)` (the forward uses `F.conv2d`) |
| 16 | [[Lucas-Sparse-Tension-Mask|LucasWeightedSparseAttention]] | `(max_seq_length=64)` then called as `e16(64)` → `(64, 64)` mask |
| 17 | [[Phi-Powered-Resonant-Weighting|PhiPoweredResonantWeighting]] | `(in_features=128)(x)` |
| 18 | [[Geometric-Lattice-Isomorphism|GeometricLatticeIsomorphism]] | `(high_dim_features=128)(x)` |
| 19 | [[MST-Lyapunov-Clipping|MSTLyapunovClipping]] | Applied to a `(128, 128)` gradient scaled ×100 |
| 20 | [[Pisano-Modulated-LR-Schedule|PisanoModulatedLRSchedule]] | `(sgd_opt, pisano_period=24)` stepped 24 times; LR ends at `0.001618` (= 10⁻³·φ, the cycle peak) |

> The Pisano section emits a benign PyTorch `UserWarning` (`lr_scheduler.step()` called before `optimizer.step()`). It does not affect the check.

### 4.4 Enhancements 21–30 (Automation & Boundaries)

| # | Class | What the demo does |
|---|---|---|
| 21 | [[Lucas-Pell-Hybrid-Weight-Decay|LucasPellHybridWeightDecay]] | Static utility — `apply_hybrid_decay_(model.parameters())` (not an optimizer) |
| 22 | [[TUPT-Token-Pruning|TUPTExclusionTokenPruning]] | `(x)` on hidden states — prunes 64 → **42** tokens |
| 23 | [[Phi-Void-Positional-Encoding|PhiVoidResonancePositionalEncoding]] | `(d_model=128)(x)` |
| 24 | [[Infinite-Context-Unfolder|InfiniteEInfinityContextUnfolder]] | `(x, 2)` — forward requires the fold `depth_layer` |
| 25 | [[TUPT-Modular-Dropout|TUPTModularDropout]] | `(x)` |
| 26 | [[QRT-Turbulence-Optimizer|QRTTurbulenceOptimizer]] | Optimizer on a dummy `nn.Linear`; one `loss.backward()` + `step()` |
| 27 | [[QRT-Geometric-Attention-Bias|QRTGeometricAttentionBias]] | `(max_seq_len=64)` on zeros `(2, 4, 64, 64)` |
| 28 | [[Floor-Sinh-Activation|FloorSinhActivation]] | `(x_small)` |
| 29 | [[Golden-Spiral-RoPE|GoldenSpiralRotaryEmbedding]] | `(dim=128, max_seq_len=64)(x)` → shape `(1, 2, 64, 128)` |
| 30 | [[Entropy-Stopping-Criterion|NRCEntropyAttractorEarlyStopping]] | `e30(10.0)` → `False`; `e30(6.18)` → `True` — the ratio 10/6.18 = 1.61812 lands on φ within tolerance, printing the `TERMINATION` line |

---

## 5. Expected output (verified)

With the §6 fixes applied, the run completes in a few seconds on CPU and ends with:

```
── Enhancements 21-30 (Automation & Boundaries) ─────────────────
  ✓ #21 Lucas-Pell Weight Decay............................ apply_hybrid_decay_ OK
  ✓ #22 TUPT Token Pruning................................. shape=[2, 42, 128]
  ✓ #23 Phi Void Positional................................ shape=[2, 64, 128]
  ✓ #24 Shard Unfolder..................................... shape=[2, 64, 128]
  ✓ #25 Modular Dropout.................................... shape=[2, 64, 128]
  ✓ #26 QRT Turbulence Optimizer........................... optimizer step OK
  ✓ #27 QRT Attention Bias................................. shape=[2, 4, 64, 64]
  ✓ #28 Floor-Sinh Activation.............................. shape=[2, 64, 32]
  ✓ #29 Golden Spiral RoPE................................. shape=[1, 2, 64, 128]
TERMINATION: Structural Loss mapped natively onto NRC Golden bounds. Ratio: 1.61812
  ✓ #30 Entropy Early Stopping............................. stop=False, True

========================================================================
  ALL 30 ENHANCEMENTS VALIDATED SUCCESSFULLY
  Nexus Resonance Online. Systems Calibrated to Phi.
========================================================================
```

Key values to sanity-check in your own run: banner shows `F₁₀= 55.0`; `#20` ends with `lr=0.001618`; `#22` prunes to 42 tokens; `#30` prints the `TERMINATION` line with ratio `1.61812` and reports `stop=False, True`.

---

## 6. Adapting the script (branch API drift)

The committed script targets an older API. To run it on the current branch, apply these changes (verified 2026-09-27 — each was confirmed against `src/nrc_ai/` and the full run above):

| Line (approx.) | Committed code | Working replacement |
|---|---|---|
| import | `GoldenAttractorFlowNorm` | `GoldenFlowNorm` |
| #02 | `NRCProteinFoldingEngine()` | `NRCProteinFoldingEngine(sequence_dim=EMBED_DIM)` |
| #03 | `GoldenFlowNorm(normalized_shape=EMBED_DIM)` | `GoldenFlowNorm(hidden_dim=EMBED_DIM)` |
| #04 | `TripleThetaInitializer()` + `e4.initialise(w)` | `TripleThetaInitializer(EMBED_DIM, EMBED_DIM)`; check `e4.weight` |
| #05 | `ResonanceShardKVCache(head_dim=HEAD_DIM)` | `ResonanceShardKVCache()` |
| #08 | `E8GoldenBasisEmbedding(vocab_size=…, embed_dim=…)` | `E8GoldenBasisEmbedding(num_embeddings=…, embedding_dim=…)` |
| #11 | `e11(logits)` with `(B, S, V)` | `e11(tokens, logits)` with logits `(B, V)` — forward is `(input_ids, logits)` |
| #14 | `e14.seed()` | `e14.synchronize()` |
| #15 | `QRTKernelConvolution(in, out)` on 3-D input | add `kernel_size=3, padding=1`; input must be 4-D, e.g. `(B, C, 8, S)` |
| #16 | `LucasWeightedSparseAttention(seq_len=…)`; `e16()` | `LucasWeightedSparseAttention(max_seq_length=…)`; `e16(SEQ_LEN)` |
| #17 | `PhiPoweredResonantWeighting()` | `PhiPoweredResonantWeighting(in_features=EMBED_DIM)` |
| #21 | optimizer-style `LucasPellHybridWeightDecay(params, lr=…)` + `.step()` | `LucasPellHybridWeightDecay.apply_hybrid_decay_(params)` (static method) |
| #22 | `e22(tokens)` | `e22(x)` — forward takes hidden states `(B, S, D)` |
| #23 | `PhiVoidResonancePositionalEncoding(dim=…)` | `PhiVoidResonancePositionalEncoding(d_model=…)` |
| #24 | `e24(x)` | `e24(x, 2)` — forward requires `depth_layer: int` |

Do not commit modified example scripts to `examples/` without maintainer review — keep adaptations in your own copy.

---

## 7. How to adapt it for your own work

1. **Smoke-test your install** — run the script first; every `✓` means the class constructs and forwards cleanly.
2. **Borrow a block** — each enhancement block is self-contained; copy the 2–3 lines for the module you need into your own script.
3. **Scale the synthetic data** — change `BATCH`, `SEQ_LEN`, `EMBED_DIM` at the top to match your model's dimensions; the checks are shape-agnostic as long as constructor dims agree.
4. **Swap synthetic for real tensors** — replace `torch.randn(...)` with your model's hidden states, token ids, or K/V caches; keep `check_tensor` as a NaN/Inf guard while integrating.
5. **Extend the check** — `check_tensor` only asserts finiteness; for training use, add your own assertions (e.g. expected shapes, gradient flow) per the module's page linked above.
