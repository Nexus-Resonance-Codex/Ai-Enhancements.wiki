# API Index — `nrc_ai` Public Surface

Complete reference of every public name exported by `nrc_ai` (`src/nrc_ai/__init__.py`), with the real constructor signature taken from the source and a one-line description from each class's docstring.

**Verified 2026-09-27** against branch `cleanup/hardened-build-v0.1.0` (`nrc-ai` 0.1.0b1): all 34 names in `nrc_ai.__all__` (33 classes + `__version__`) are importable from `nrc_ai`. Categories follow the README's neural taxonomy. For per-module deep dives, see the linked module pages and the [[Glossary|Glossary]] for NRC terminology.

## Attention & Positional Encoding

### `HodgePhiTTorsionAttention` (`nrc_ai.hodge_torsion_attention`)
**Signature:** `HodgePhiTTorsionAttention(embed_dim: int, num_heads: int)`
Multi-head attention augmented with a deterministic Hodge-φ^T geometric torsion field to model multi-scale harmonic relationships. → [[Hodge-Phi-Torsion-Attention|Hodge-Phi Torsion Attention]]

### `LucasWeightedSparseAttention` (`nrc_ai.lucas_sparse_mask`)
**Signature:** `LucasWeightedSparseAttention(max_seq_length: int = 4096)`
Sparse attention mask that connects tokens at Lucas-sequence index distances for non-colliding global receptive fields. → [[Lucas-Sparse-Tension-Mask|Lucas Sparse Attention]]

### `GoldenSpiralRotaryEmbedding` (`nrc_ai.golden_spiral_rope`)
**Signature:** `GoldenSpiralRotaryEmbedding(dim: int, max_seq_len: int = 4096)`
Rotary position embedding whose rotation angles follow the golden spiral angle (~137.507764°) for self-similar relative distances. → [[Golden-Spiral-RoPE|Golden Spiral RoPE]]

### `PhiVoidResonancePositionalEncoding` (`nrc_ai.phi_void_positional`)
**Signature:** `PhiVoidResonancePositionalEncoding(d_model: int, max_seq_len: int = 8192)`
Sinusoidal positional encoding using transfinite golden-ratio scales instead of the standard power-of-10000 base. → [[Phi-Void-Positional-Encoding|Phi-Void Positional Encoding]]

### `QRTGeometricAttentionBias` (`nrc_ai.qrt_attention_bias`)
**Signature:** `QRTGeometricAttentionBias(max_seq_len: int = 4096)`
Deterministic quantum-resonance wave penalty on attention logits, anchored at the QRT geometric damping angle (θ_QRT ≈ 51.85°). → [[QRT-Geometric-Attention-Bias|QRT Geometric Bias]]

## Context Memory, KV-Cache & Compression

### `ResonanceShardKVCache` (`nrc_ai.resonance_kv_cache`)
**Signature:** `ResonanceShardKVCache(folding_steps: int = 3, shard_capacity: int = 1024, qsv_seed: int = 137)`
Hierarchical KV-cache that compresses older key/value tensors into φ⁻ⁿ spectral shards instead of evicting tokens. Composes `PhiInfinityShardFolding`. → [[Resonance-Shard-KV-Cache|Resonance Shard KV-Cache]]

### `PhiInfinityShardFolding` (`nrc_ai.shard_folding`)
**Signature:** `PhiInfinityShardFolding(k_steps: int = 3, virtual_modulus: float = 1e8)`
Recursively folds multi-dimensional activation partitions into a unified residual channel; the core compression primitive also imported by the memory, LoRA, and KV-cache modules. → [[Phi-Infinity-Shard-Folding|Phi-Infinity Shard Folding]]

### `InfiniteEInfinityContextUnfolder` (`nrc_ai.shard_unfolder`)
**Signature:** `InfiniteEInfinityContextUnfolder(folding_threshold: int = 4096)`
Mathematical inverse of shard folding; reconstructs compressed historical latent states back into explicit sequences. → [[Infinite-Context-Unfolder|Infinite Context Unfolder]]

### `PhiShardingCompression` (`nrc_ai.phi_sharding_compression`)
**Signature:** `PhiShardingCompression(input_dim: int, compress_dim: int = 512, phi: float = 1.6180339887)`
Compression matrix that groups parameters along modular golden-ratio coordinate shards to shrink footprint while retaining expressive rank. → [[Phi-Sharding-Compression|Phi Sharding Compression]]

### `PhiInfinityPersistentMemory` (`nrc_ai.memory`)
**Signature:** `PhiInfinityPersistentMemory(hidden_dim: int, k_steps: int = 4)`
Long-term agent state and episodic task context across arbitrary conversation turns, with φ⁻ᵏ folding via `PhiInfinityShardFolding`. → [[Phi-Infinity-Persistent-Memory|Persistent Memory]]

### `ExecutiveAgent` (`nrc_ai.memory`)
**Signature:** `ExecutiveAgent(name: str)`
Dynamic sub-model manager for NRC-enhanced cognitive scaling; routes subtasks to optimal solver modules backed by `PhiInfinityPersistentMemory`. → [[Executive-Agent|Executive Agent]]

## Optimizers, Schedulers & Gradient Regularization

### `QRTTurbulenceOptimizer` (`nrc_ai.qrt_optimizer`)
**Signature:** `QRTTurbulenceOptimizer(params, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999)`
Adaptive optimizer (PyTorch `Optimizer` subclass) modeling gradient dynamics as turbulent kinetic energy fields with fractal damping. → [[QRT-Turbulence-Optimizer|QRT Turbulence Optimizer]]

### `PhiInverseMomentumAccelerator` (`nrc_ai.phi_momentum_accelerator`)
**Signature:** `PhiInverseMomentumAccelerator(params, lr: float = 0.001, beta: float = 0.9)`
PyTorch optimizer whose momentum update is scaled by φ or φ⁻¹ depending on sign agreement between gradient and running velocity (`PHI_FLOAT` gate), with a conventional `beta` (default 0.9) EMA term. → [[Phi-Inverse-Momentum|Phi-Inverse Momentum]]

### `PisanoModulatedLRSchedule` (`nrc_ai.pisano_lr_schedule`)
**Signature:** `PisanoModulatedLRSchedule(optimizer: Optimizer, pisano_period: int = 24, last_epoch: int = -1)`
Cyclic learning-rate schedule driven by Pisano periods (Fibonacci sequences modulo a base); default period 24 is the Pisano period of mod 9. → [[Pisano-Modulated-LR-Schedule|Pisano LR Schedule]]

### `LucasPellHybridWeightDecay` (`nrc_ai.lucas_pell_decay`)
**Signature:** `LucasPellHybridWeightDecay()`
Dynamically scales weight regularization by the layer's position in the Lucas-Pell harmonic sequence, preserving feature manifolds while pruning noisy weights. → [[Lucas-Pell-Hybrid-Weight-Decay|Lucas-Pell Weight Decay]]

### `MSTLyapunovClipping` (`nrc_ai.mst_lyapunov_clipping`)
**Signature:** `MSTLyapunovClipping(clip_val: float = 0.381)`
Clamps gradient magnitudes to a Lyapunov stability boundary (default ≈ 1/φ² = MST_LAMBDA 0.381966) to prevent latent-state divergence. → [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]]

### `BiologicalExclusionGradientRouter` (`nrc_ai.exclusion_gradient_router`)
**Signature:** `BiologicalExclusionGradientRouter()`
Custom autograd function filtering backward gradients whose modular indices fall into the TUPT chaotic void {0, 3, 6, 9} mod 9. → [[Biological-Exclusion-Gradient-Router|Exclusion Gradient Router]]

### `GTTEntropyCollapseRegularizer` (`nrc_ai.gtt_entropy_regulariser`)
**Signature:** `GTTEntropyCollapseRegularizer(gtt_safe_boundary: float = 10.96)`
Regularizer enforcing cross-layer entropy bounds against internal representation collapse (default boundary 10.96 nats). → [[GTT-Entropy-Regularizer|GTT Entropy Regularizer]]

### `NavierStokesDampingRegularizer` (`nrc_ai.navier_stokes_damping`)
**Signature:** `NavierStokesDampingRegularizer(damping_strength: float = 0.01)`
Fluid-dynamic viscosity damping term on activations, suppressing turbulent representation drift. → [[Navier-Stokes-Damping|Navier-Stokes Damping]]

### `NRCEntropyAttractorEarlyStopping` (`nrc_ai.entropy_stopping`)
**Signature:** `NRCEntropyAttractorEarlyStopping(phi_tolerance: float = 0.0001)`
Stops training when validation-entropy convergence reaches theoretical resonance, per Lyapunov stabilization thresholds. → [[Entropy-Stopping-Criterion|Entropy Early Stopping]]

## Layers, Encodings & Activations

### `E8GoldenBasisEmbedding` (`nrc_ai.e8_golden_basis`)
**Signature:** `E8GoldenBasisEmbedding(num_embeddings: int = 163840, embedding_dim: int = 256)`
Token embedding projected onto an E8-lattice proxy scaled by powers of φ, replacing random lookup embeddings with regular lattice anchors. → [[E8-Golden-Basis-Embedding|E8 Golden Basis Embedding]]

### `FloorSinhActivation` (`nrc_ai.floor_sinh_activation`)
**Signature:** `FloorSinhActivation(physical_floor: float = -1.0)`
Discrete-continuous activation that quantizes signals onto deterministic resonant energy bands via ⌊sinh(x·φ)⌋/φ. → [[Floor-Sinh-Activation|Floor-Sinh Activation]]

### `GoldenFlowNorm` (`nrc_ai.golden_flow_norm`)
**Signature:** `GoldenFlowNorm(hidden_dim: int, eps: float = 1e-6)`
LayerNorm/RMSNorm alternative scaling feature norms along the golden flow vector path with a φ⁻²-bounded denominator. → [[Golden-Flow-Norm|Golden Flow Normalization]]

### `PhiInfinityLosslessLoRA` (`nrc_ai.phi_lora_adapter`)
**Signature:** `PhiInfinityLosslessLoRA(in_features: int, out_features: int, rank: int = 16, alpha: float = 32.0)`
Low-Rank Adaptation adapter with (A ⊗ B) matrices scaled by φ⁻ʳ/², composed on top of `PhiInfinityShardFolding`. → [[Phi-Infinity-Lossless-LoRA|Phi-Infinity Lossless LoRA]]

### `PhiPoweredResonantWeighting` (`nrc_ai.phi_resonant_weighting`)
**Signature:** `PhiPoweredResonantWeighting(in_features: int)`
Re-weights feature channels by φ-powered resonance coefficients for deterministic emphasis of stable manifolds. → [[Phi-Powered-Resonant-Weighting|Phi-Powered Resonant Weighting]]

### `TUPTModularDropout` (`nrc_ai.modular_dropout`)
**Signature:** `TUPTModularDropout(probability: float = 0.1)`
Dropout variant that drops units according to TTT modular-residue stability (resonant residues {1,2,4,5,7,8} retained) rather than uniform randomness. → [[TUPT-Modular-Dropout|TUPT Modular Dropout]]

### `TripleThetaInitializer` (`nrc_ai.triple_theta_init`)
**Signature:** `TripleThetaInitializer(in_features: int, out_features: int, bias: bool = True, device=None, dtype=None)`
Drop-in `nn.Linear` subclass whose weights are initialized by deterministic triple-theta coordinate rotations instead of Xavier/Kaiming randomness. → [[Triple-Theta-Initializer|Triple Theta Initializer]]

### `PrimeDensityConditionedGeneration` (`nrc_ai.prime_density_generation`)
**Signature:** `PrimeDensityConditionedGeneration(vocab_size: int, boost_factor: float = 1.0)`
Token logit sampler conditioned on prime-density distributions for structured generation. → [[Prime-Density-Generation|Prime Density Generation]]

### `TUPTExclusionTokenPruning` (`nrc_ai.tupt_token_pruning`)
**Signature:** `TUPTExclusionTokenPruning()`
Dynamically prunes low-entropy sequence tokens whose positions fall in the TUPT chaotic-void residue classes. → [[TUPT-Token-Pruning|TUPT Token Pruning]]

### `GeometricLatticeIsomorphism` (`nrc_ai.geometric_isomorphism`)
**Signature:** `GeometricLatticeIsomorphism(high_dim_features: int)`
Projects high-dimensional representations between domains (metamaterials, biophysics, LLM latents) via lattice isomorphism. → [[Geometric-Lattice-Isomorphism|Geometric Lattice Isomorphism]]

### `NRCProteinFoldingEngine` (`nrc_ai.nrc_protein_engine`)
**Signature:** `NRCProteinFoldingEngine(sequence_dim: int = 256, gtt_target_nats: float = 10.96)`
Macromolecular biophysics engine folding sequences under NRC entropy-target constraints (default 10.96 nats GTT boundary). → [[NRC-Protein-Folding-Engine|NRC Protein Folding Engine]]

### `TUPTSyncSeed` (`nrc_ai.tupt_sync_seed`)
**Signature:** `TUPTSyncSeed()`
Trageser Universal Parity Transfer sync-seed: deterministic seeding primitive aligning RNG state to the TUPT resonance lattice. → [[TUPT-Sync-Seed|TUPT Sync Seed]]

### `QRTKernelConvolution` (`nrc_ai.qrt_convolution`)
**Signature:** `QRTKernelConvolution(in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0)`
Convolution layer whose kernel dynamics use Quantum Resonance Transform damping instead of stochastic regularization.

## Package Version

### `__version__`
**Type:** `str` — currently `"0.1.0b1"` (`nrc_ai.__about__`). Use it to pin behavior in bug reports: `from nrc_ai import __version__`.

---

**Note on keyword arguments:** signatures above are the exact parameter names from the source. A few README quickstart snippets use different keyword names (e.g. `normalized_shape`, `max_lyapunov`, `phi_damping`); those snippets raise `TypeError` — see [[Troubleshooting|Troubleshooting]] for the affected constructors and corrections.
