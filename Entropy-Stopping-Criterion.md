# NRC Entropy Attractor Early Stopping (`NRCEntropyAttractorEarlyStopping`)

## 1. What it is
A plain-Python early-stopping callable (Enhancement #30) — not an `nn.Module`. Instead of a patience counter, it watches the ratio of consecutive epoch losses (`previous_loss / current_loss`) and stops training when that ratio lands on the golden ratio φ ≈ 1.618 or its inverse 1/φ ≈ 0.618 within a tolerance ("terminal resonance"). A loss of exactly 0.0 also stops immediately. When triggered, it prints a `TERMINATION: ...` message to stdout.

## 2. When to use it
- In a training loop: call it once per epoch with the current loss and break when it returns `True`.
- When you want a deterministic, patience-free stopping rule tied to NRC golden-ratio bounds.

## 3. Minimal working example
```python
from nrc_ai import NRCEntropyAttractorEarlyStopping

stopper = NRCEntropyAttractorEarlyStopping()  # only parameter is phi_tolerance
for epoch_loss in [1.0, 0.9, 0.8]:
    if stopper(epoch_loss):  # call positionally with a float, returns bool
        print("stop at", epoch_loss)
        break
# stopper(1.0) then stopper(1.0 / 1.61803398875) -> True (ratio hits phi)
```

## 4. Parameter reference
- `__init__(phi_tolerance: float = 1e-4)` — how close the loss ratio must be to φ or 1/φ to trigger. There are **no** `patience` or `min_delta` parameters.
- `__call__(current_loss: float) -> bool` — positional float argument; returns `True` when training should stop. First call always returns `False` (initializes `previous_loss`/`best_loss`).
- Stop conditions: `current_loss == 0.0`, or `|previous/current − φ| < tolerance`, or `|previous/current − 1/φ| < tolerance`.
- Attributes: `best_loss`, `previous_loss`, `tolerance`, `golden_target` (φ), `inverse_golden` (1/φ).

## 5. Common pitfalls
- The call signature is `stopper(current_loss)` — a positional float. There is no `val_loss=` keyword; passing one raises `TypeError`.
- Steady training (ratio ≈ 1.0) never triggers — the rule only fires on a sudden φ-proportional loss drop, or 0.0. Do not treat it as a general convergence detector.
- Triggering prints to stdout; suppress or redirect if your logs must stay clean.
- Despite the docstring's mention of "Shannon Entropy", the code compares consecutive **loss ratios** against φ — document and use it as implemented.

## 6. See also
- [[GTT-Entropy-Regularizer|GTT Entropy Collapse Regularizer]]
- [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]]
- [[Pisano-Modulated-LR-Schedule|Pisano Modulated LR Schedule]]
