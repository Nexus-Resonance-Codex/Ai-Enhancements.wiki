# NRC Cookbook: Copy-Paste Recipes

Short, self-contained recipes for common tasks with the NRC AI enhancements. **Every recipe below was executed and verified** in the project verification environment on 2026-09-27 (nrc_ai 0.1.0, torch, CPU). Copy any block into a script and run it.

**Common prerequisites for all recipes:** Python 3.10+, `torch >= 2.0`, and `nrc_ai` importable (`pip install -e .` from the repo root). All imports use the public paths from `src/nrc_ai/__init__.py`.

**Related pages:** [[Tutorial-Demo-Walkthrough|Demo Walkthrough]] · [[API-Index|API Index]] · [[Quickstart-Tutorial|Quickstart]]

---

## Recipe 1 — Deterministic seeding with TUPT-Sync-Seed

**Goal:** lock every RNG in the training environment to the TTT-resonant seed so runs are bit-for-bit reproducible.

**Module:** [[TUPT-Sync-Seed|TUPT Sync Seed]]

```python
import torch
from nrc_ai import TUPTSyncSeed

TUPTSyncSeed.synchronize()      # static method — no constructor args needed
a = torch.randn(4, 4)

TUPTSyncSeed.synchronize()      # re-seed -> identical stream
b = torch.randn(4, 4)

assert torch.equal(a, b)
print("reproducible:", torch.equal(a, b))
```

**What it does:** composes the seed `3697 * 9 + 7`, then calls `torch.manual_seed` (+ CUDA seeds when available) and forces deterministic cuDNN. **Expected result:** `reproducible: True`.

---

## Recipe 2 — Phi-based LR schedule in a training loop

**Goal:** modulate the learning rate on a 24-step Pisano (Fibonacci-mod-9) cycle, oscillating between `base_lr × φ` and `base_lr ÷ φ`.

**Module:** [[Pisano-Modulated-LR-Schedule|Pisano-Modulated LR Schedule]]

```python
import torch
from nrc_ai import PisanoModulatedLRSchedule

model = torch.nn.Linear(16, 1)
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
sched = PisanoModulatedLRSchedule(opt, pisano_period=24)

for step in range(24):
    loss = model(torch.randn(8, 16)).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    sched.step()                                # optimizer.step() BEFORE scheduler.step()
    print(f"step {step:2d}  lr={sched.get_last_lr()[0]:.6f}")
```

**Expected result:** a 24-step cosine pulse — LR peaks at `0.001618` (= 10⁻³·φ) at the cycle boundary, falls to `0.000618` (= 10⁻³/φ) mid-cycle (step 11), and the pattern repeats exactly every 24 steps. (The printed first value is the epoch-1 point of the cycle; the peak value was set at scheduler construction per standard PyTorch scheduler semantics.)

---

## Recipe 3 — KV-cache compression on an existing model

**Goal:** attach the resonance shard cache to a model's K/V stream so buffered tokens are phase-folded once they reach capacity.

**Module:** [[Resonance-Shard-KV-Cache|Resonance Shard KV Cache]]

```python
import torch
from nrc_ai import ResonanceShardKVCache

cache = ResonanceShardKVCache(folding_steps=2, shard_capacity=128)

for chunk in range(4):                       # 4 chunks x 64 tokens = 256 tokens
    k = torch.randn(2, 64, 4, 32)            # (batch, seq, heads, head_dim)
    v = torch.randn(2, 64, 4, 32)
    k_out, v_out = cache(k, v)               # fold triggers when dim-1 hits capacity
    print(f"chunk {chunk}: folds={cache.fold_counter}")

assert cache.fold_counter == 2
assert not torch.isnan(k_out).any()
```

**Expected result:** `folds=1` after chunk 1, `folds=2` after chunk 3 — each fold phase-folds the buffered block with [[Phi-Infinity-Shard-Folding|PhiInfinityShardFolding]], veil-protects it, and archives it; retrieval re-unveils all archived shards. Outputs stay finite throughout.

---

## Recipe 4 — Early stopping on entropy

**Goal:** stop training when the ratio of consecutive losses lands on the golden ratio — the "entropy attractor" signal.

**Module:** [[Entropy-Stopping-Criterion|NRC Entropy Attractor Early Stopping]]

```python
from nrc_ai import NRCEntropyAttractorEarlyStopping

stopper = NRCEntropyAttractorEarlyStopping(phi_tolerance=1e-3)

print(stopper(1.0))            # False — first call just records the baseline
print(stopper(1.0 / 1.618034)) # True  — ratio 1.0/0.618 = φ within tolerance
```

**Expected result:** `False` then `True`, with the criterion printing `TERMINATION: Structural Loss mapped natively onto NRC Golden bounds. Ratio: 1.61803`. In a real loop, call `stopper(loss)` each epoch and `break` when it returns `True`.

---

## Recipe 5 — Structured pruning of tokens

**Goal:** drop tokens whose positions fall on TUPT-excluded residues, shrinking the sequence before expensive layers.

**Module:** [[TUPT-Token-Pruning|TUPT Exclusion Token Pruning]]

```python
import torch
from nrc_ai import TUPTExclusionTokenPruning

pruner = TUPTExclusionTokenPruning()
x = torch.randn(2, 64, 128)          # (batch, seq, dim) hidden states
x_pruned = pruner(x)

print("before:", list(x.shape), "-> after:", list(x_pruned.shape))
assert x_pruned.shape[1] < 64 and not torch.isnan(x_pruned).any()
```

**Expected result:** `before: [2, 64, 128] -> after: [2, 42, 128]` — 22 of 64 positions are gated out (exact count depends on `seq_len`). Note: the module takes **hidden states**, not token ids.

---

## Recipe 6 — Triple-Theta weight initialization

**Goal:** initialize a layer's weights with the φ-exponential / mod-9 exclusion mask instead of plain random noise.

**Module:** [[Triple-Theta-Initializer|TripleThetaInitializer]]

```python
import torch
from nrc_ai import TripleThetaInitializer

layer = TripleThetaInitializer(128, 128)   # nn.Linear subclass, init applied at construction
w = layer.weight.detach()

print("finite:", bool((torch.isfinite(w)).all()))
print("zero fraction:", (w == 0).float().mean().item())  # exclusion-gated positions
out = layer(torch.randn(2, 10, 128))
print("forward:", list(out.shape))
```

**Expected result:** weights finite, roughly ~29% exact zeros (the biological exclusion mask), and a normal linear forward pass `(2, 10, 128) → (2, 10, 128)`.

---

## Recipe 7 — MST Lyapunov gradient clipping

**Goal:** bound exploding gradients to the Lyapunov stability limit (λ ≈ 0.381) before the optimizer step.

**Module:** [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]]

```python
import torch
from nrc_ai import MSTLyapunovClipping

clipper = MSTLyapunovClipping()          # clip_val=0.381 default
grad = torch.randn(128, 128) * 100       # simulated exploding gradient
clipped = clipper(grad)

print("max abs before:", grad.abs().max().item())
print("max abs after: ", clipped.abs().max().item())
assert clipped.abs().max() <= 0.381 + 1e-6
```

**Expected result:** `max abs before: ~400` → `max abs after: 0.3810`. Drop this into a training loop as `p.grad = clipper(p.grad)` for every parameter after `loss.backward()`.

---

## Recipe 8 — Swap in the Floor-Sinh activation

**Goal:** replace ReLU/GELU with the floor-bounded sinh activation so negative activations saturate instead of dying.

**Module:** [[Floor-Sinh-Activation|Floor-Sinh Activation]]

```python
import torch
import torch.nn as nn
from nrc_ai import FloorSinhActivation

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 32)
        self.act = FloorSinhActivation()   # drop-in replacement for nn.ReLU()
        self.fc2 = nn.Linear(32, 1)
    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

net = TinyNet()
y = net(torch.randn(8, 32) * 10)
print("min activation output:", FloorSinhActivation()(torch.randn(1000) * 10).min().item())
```

**Expected result:** activation outputs are floored at `-1.0` (the default `physical_floor`) no matter how negative the input — verified minimum `-1.000` on inputs scaled ×10. No NaN.

---

## Recipe 9 — Damp hidden states with Navier-Stokes regularization

**Goal:** apply QRT-based fluid-dynamics damping to hidden states to tame outlier activations.

**Module:** [[Navier-Stokes-Damping|Navier-Stokes Damping Regularizer]]

```python
import torch
from nrc_ai import NavierStokesDampingRegularizer

damp = NavierStokesDampingRegularizer(damping_strength=0.5)
x = torch.randn(2, 64, 128)
x[0, 0, 0] = 50.0                                   # injected outlier
xd = damp(x)

print("max before:", x.abs().max().item())
print("max after: ", xd.abs().max().item())
assert xd.abs().max() < x.abs().max()
```

**Expected result:** `max before: 50.0` → `max after: ≈49.5`. The effect is a gentle per-step pull (stronger with larger `damping_strength`), not a hard clamp — pair it with [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]] (Recipe 7) when gradients are the problem.

---

## Recipe 10 — Lucas sparse attention mask

**Goal:** build a static 0/1 sparsity mask from Lucas-sequence gaps to sparsify attention logits.

**Module:** [[Lucas-Sparse-Tension-Mask|Lucas-Weighted Sparse Attention]]

```python
import torch
from nrc_ai import LucasWeightedSparseAttention

mask_mod = LucasWeightedSparseAttention(max_seq_length=64)
mask = mask_mod(64)                       # (64, 64) binary mask

print("shape:", list(mask.shape))
print("sparsity:", 1.0 - mask.mean().item())
logits = torch.randn(2, 4, 64, 64)
sparse_logits = logits * mask             # or logits + (1 - mask) * -1e9 before softmax
```

**Expected result:** a `(64, 64)` mask containing only 0.0/1.0 with sparsity ≈ 0.67 — about two-thirds of attention links are structurally blocked. Add it to QKᵀ scores before softmax (multiplicatively as shown, or additively with a large negative bias).

---

## Recipe 11 — Add a QRT geometric bias to attention scores

**Goal:** inject the φ-torsion positional bias into attention logits for structural geometric alignment.

**Module:** [[QRT-Geometric-Attention-Bias|QRT Geometric Attention Bias]]

```python
import torch
from nrc_ai import QRTGeometricAttentionBias

bias_mod = QRTGeometricAttentionBias(max_seq_len=64)
logits = torch.randn(2, 4, 64, 64)        # (batch, heads, seq, seq)
biased = logits + bias_mod(torch.zeros(2, 4, 64, 64))

print("shape:", list(biased.shape))
assert biased.shape == logits.shape and torch.isfinite(biased).all()
```

**Expected result:** shape-preserving `(2, 4, 64, 64)` bias added to the raw attention scores — call it once per layer and add before `softmax`, exactly like a relative-position bias.

---

## Verification log

All 11 recipes were run verbatim (modulo print formatting) in `/home/hatch/.venvs/nrc-verify` on 2026-09-27: **11/11 passed**, including determinism of the seeding recipe, the φ/φ⁻¹ LR bounds of the Pisano schedule, the exact `0.3810` clip bound, the `-1.000` activation floor, and the 64→42 token prune. If a recipe ever fails on a newer branch, check the module's wiki page — constructor signatures are the usual drift point (see the adaptation tables in [[Tutorial-Demo-Walkthrough|Demo Walkthrough]]).
