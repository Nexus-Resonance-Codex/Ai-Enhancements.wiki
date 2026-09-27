# Architecture Deep Dive

Technical companion to the [[Architecture-Overview|Architecture Overview]]. Everything below is traceable to the source on branch `cleanup/hardened-build-v0.1.0` — imports were grepped, not assumed. For the public class list, see [[API-Index|API Index]]; for terminology, the [[Glossary|Glossary]].

## 1. Layered system layout

The package is organized as a strict three-layer stack:

```
┌──────────────────────────────────────────────────────────────┐
│ Layer 2 — Public surface (nrc_ai/__init__.py)                │
│ 33 classes re-exported via __all__ + __version__ ("0.1.0b1") │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│ Layer 1 — 32 module files (src/nrc_ai/*.py)                  │
│ Each file = one or two nn.Module / Optimizer / scheduler     │
│ 25 modules import the vendored core directly; 7 do not        │
│ 3 modules compose PhiInfinityShardFolding (memory, LoRA, KV)  │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│ Layer 0 — Vendored core (src/nrc_ai/_nrc_math/)               │
│ phi · qrt · tupt_exclusion · quantum_shadow_veil · mst       │
│ Copied verbatim from the upstream NRC repo (src/nrc/math/)   │
│ so the package installs standalone                           │
└──────────────────────────────────────────────────────────────┘
```

**Layer 0 contents** (`_nrc_math/__init__.py` re-exports):
- `phi` — `PHI_FLOAT`, `PHI_INVERSE_FLOAT`, `SQRT_5_FLOAT`, `binet_formula`, plus `THETA_QRT ≈ 51.853°`
- `qrt` — `qrt_damping`, `execute_qrt_damping_tensor` (Quantum Resonance Transform damping)
- `tupt_exclusion` — `TUPT_MODULUS = 9`, `TUPT_PATTERN`, `TUPT_UNSTABLE`, `apply_exclusion_gate`
- `quantum_shadow_veil` — `QuantumShadowVeil`, `MST_MODULUS`, `QSV_PATTERN` (residue-hiding)
- `mst` — `MST_LAMBDA = 0.381966` (= 1/φ²), `mst_step` (Modular Synchronisation Theory map)

**Layer 1 dependency facts** (from `grep` over the 32 module files):
- 25 of the 32 modules import from `_nrc_math` directly.
- The 7 that do **not**: `entropy_stopping`, `floor_sinh_activation`, `memory`, `mst_lyapunov_clipping`, `phi_sharding_compression`, `prime_density_generation`, `tupt_sync_seed`. (`memory.py` reaches the core transitively — see below.)
- The only **cross-module** imports in the entire package are three files composing the shard-folding primitive:
  - `memory.py`: `from .shard_folding import PHI, PhiInfinityShardFolding`
  - `phi_lora_adapter.py`: `from .shard_folding import PhiInfinityShardFolding`
  - `resonance_kv_cache.py`: `from .shard_folding import PhiInfinityShardFolding`

## 2. How modules compose: the shard-folding hub

`PhiInfinityShardFolding` (`shard_folding.py`) is the package's composition hub. It defines its own local `PHI = (1 + √5)/2` and recursively folds activation partitions into a unified residual channel (`s_k = x·φᵏ + roll(x,k)·φ⁻ᵏ`). Three higher-level modules build on it rather than reimplementing it:

1. **`PhiInfinityPersistentMemory` / `ExecutiveAgent`** (`memory.py`) — long-horizon agent state folds episodic context through the shared folding primitive, so memory compression and KV-cache compression share one math core.
2. **`PhiInfinityLosslessLoRA`** (`phi_lora_adapter.py`) — the (A⊗B) adapter update is passed through shard folding, unifying parameter-efficient fine-tuning with the same compression primitive.
3. **`ResonanceShardKVCache`** (`resonance_kv_cache.py`) — older key/value tensors are folded into φ⁻ⁿ spectral shards (with a `QuantumShadowVeil` residue-hiding layer seeded by `qsv_seed=137`) instead of being evicted.

The inverse operation lives in `InfiniteEInfinityContextUnfolder` (`shard_unfolder.py`), which is the mathematical mirror of the folding hub: fold for storage, unfold for retrieval.

## 3. Dataflow: a training step through the stack

Tracing the README's reference transformer block plus the optimization pipeline, a full forward–backward pass flows as follows:

```
Input tokens
  │  E8GoldenBasisEmbedding      — φ-scaled E8-lattice proxy embedding
  │  PhiVoidResonancePositionalEncoding — φ-scale sinusoids (replaces 1/10000 base)
  ▼
Attention
  │  HodgePhiTTorsionAttention   — QKᵀ + φ⁻¹³·arctan(√φ)·J torsion bias
  │  LucasWeightedSparseAttention — Lucas-distance sparse mask
  │  QRTGeometricAttentionBias   — wave penalty at θ_QRT ≈ 51.85°
  ▼
Normalization & feed-forward
  │  GoldenFlowNorm              — x/(‖x‖₂ + φ⁻²) scaling
  │  PhiInfinityLosslessLoRA     — (A⊗B)·φ⁻ʳ/² adapters
  │  FloorSinhActivation         — ⌊sinh(x·φ)⌋/φ quantization
  ▼
Gradient shaping (backward pass)
  │  BiologicalExclusionGradientRouter — custom autograd fn; drops grads
  │       in TUPT void residues {0,3,6,9} mod 9
  │  MSTLyapunovClipping         — clamps to ±0.381 ≈ 1/φ² boundary
  │  GTTEntropyCollapseRegularizer — collapses blocks with H(x) > 10.96 nats by φ
  │  NavierStokesDampingRegularizer — viscosity damping on activations
  ▼
Optimization
  │  QRTTurbulenceOptimizer / PhiInverseMomentumAccelerator — parameter updates
  │  PisanoModulatedLRSchedule   — LR cycles on Pisano period (default 24 = mod-9 period)
  │  LucasPellHybridWeightDecay  — per-layer decay by Lucas–Pell position
  │  TUPTModularDropout / TUPTExclusionTokenPruning — residue-gated regularization
  ▼
Stopping
     NRCEntropyAttractorEarlyStopping — halts at entropy resonance (φ-tolerance)
```

The **memory side-channel** runs in parallel: `ResonanceShardKVCache` accumulates past K/V into folded shards, and `PhiInfinityPersistentMemory` + `ExecutiveAgent` maintain cross-turn agent state — both through the shared folding hub.

## 4. Design principles evident from the code

1. **Deterministic over stochastic.** Constructors take fixed geometric constants, not RNG seeds; initialization (`TripleThetaInitializer`) uses theta-function rotations instead of Xavier/Kaiming randomness; dropout (`TUPTModularDropout`) drops by residue class instead of uniformly. The one seed in the codebase (`qsv_seed=137` in the KV cache) seeds a residue-hiding veil, not sampling.
2. **Bound every update.** Clipping (`MSTLyapunovClipping`), damping (`qrt_damping`, Navier–Stokes viscosity), entropy collapse (`GTTEntropyCollapseRegularizer`), and exclusion gating (`apply_exclusion_gate`) form four independent guardrails between the loss and the parameters.
3. **One core, thin wrappers.** All geometry lives in `_nrc_math`; modules are thin `nn.Module` / `torch.optim.Optimizer` / `_LRScheduler` subclasses around it — drop-in compatible with existing PyTorch training loops.
4. **Composition over reimplementation.** The folding hub is imported, not copied, by the memory, LoRA, and KV-cache modules (the only three cross-module imports in the package).
5. **Vendored for standalone install.** `_nrc_math` is copied verbatim from the upstream NRC repo and exempted from docstring-style lint so upstream formatting stays intact; `nrc-ai` has no dependency on the external NRC core package.

## 5. Where the narrative overstates the code

Two spots where README prose does not match the implementation, found during verification:

- **README claims** `PhiInverseMomentumAccelerator` anchors momentum to `v_t = φ⁻¹·v_{t-1} + (1−φ⁻¹)·g_t`. **The code** takes a conventional `beta` (default 0.9) EMA and multiplies the update by `φ` or `φ⁻¹` via a sign-agreement gate (`torch.where(sign_agreement == 1, PHI_FLOAT, 1/PHI_FLOAT)`). The φ influence is real, but it is a gate on the update, not the momentum coefficient.
- **README usage snippets** for ~19 constructors use keyword arguments the constructors don't accept (e.g. `normalized_shape`, `max_lyapunov`, `phi_damping`). The [[API-Index|API Index]] signatures are extracted from source; the README snippets raise `TypeError`. Full list in [[Troubleshooting|Troubleshooting §1]].
