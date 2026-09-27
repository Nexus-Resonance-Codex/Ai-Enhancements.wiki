# Executive Agent (`ExecutiveAgent`)

## 1. What it is
A plain-Python coordinator class (in `nrc_ai/memory.py`) that manages a `PhiInfinityPersistentMemory` (hidden_dim=512) under a human-readable name. It exposes `spawn_sub_model(task)`, which returns a context dict describing a specialized sub-model for a cognitive task. It is a lightweight orchestration helper — the "dynamic sub-model manager for NRC-enhanced cognitive scaling" — not a neural network itself.

## 2. When to use it
- To namespace and track sub-model contexts for decomposed tasks (e.g. multi-step pipelines), each tagged with the parent agent name and its resonance status.
- When you need the persistent memory scaffold (`agent.memory`) alongside task bookkeeping.

## 3. Minimal working example
```python
from nrc_ai import ExecutiveAgent

agent = ExecutiveAgent(name="Planner")  # name is a required argument
ctx = agent.spawn_sub_model("Fold protein with structural constraints")
print(ctx["agent"])       # e.g. "Planner-SubModel-976"
print(ctx["parent"])      # "Planner"
print(ctx["resonance"])   # "STABILIZED"
print(ctx["instruction"]) # "Solve: Fold protein with structural constraints"
```

## 4. Parameter reference
- `__init__(name: str)` — human-readable agent name. **Required**; `ExecutiveAgent()` with no arguments raises `TypeError`.
- `spawn_sub_model(task: str) -> dict` — returns `{"agent", "parent", "resonance", "instruction"}`. The `"agent"` id is derived from `id(task) % 1000` (a simulated spawn, not a real process).
- Attributes: `name`, `memory` (a `PhiInfinityPersistentMemory` with `hidden_dim=512`), `status` (starts as `"STABILIZED"`).
- There is no `route_task` method — the only method is `spawn_sub_model`.

## 5. Common pitfalls
- `spawn_sub_model` is simulated: it returns a context dict, it does not launch a real sub-model or training run.
- The `"agent"` key uses `id(task) % 1000`, so ids are not stable across processes — do not persist them as identifiers.
- It is not an `nn.Module`; there are no parameters to optimize and no `forward`.

## 6. See also
- [[Phi-Infinity-Persistent-Memory|Phi Infinity Persistent Memory]]
- [[Phi-Infinity-Shard-Folding|Phi Infinity Shard Folding]]
- [[Infinite-Context-Unfolder|Infinite E∞ Context Unfolder]]
