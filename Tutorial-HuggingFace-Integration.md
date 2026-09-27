# Tutorial: HuggingFace Integration (`integration_huggingface.py`)

A walkthrough of `examples/integration_huggingface.py` — the script that wraps a HuggingFace GPT-2 model with NRC enhancements and generates text through it.

**Related pages:** [[Home|Home]] · [[Golden-Flow-Norm|Golden Flow Norm]] · [[Navier-Stokes-Damping|Navier-Stokes Damping]] · [[Floor-Sinh-Activation|Floor-Sinh Activation]] · [[Hodge-Phi-Torsion-Attention|Hodge φᵀ Torsion Attention]] · [[Tutorial-Demo-Walkthrough|Demo Walkthrough]]

---

## 1. What the script does

The script defines `NRCEnhancedGPT2`, a `torch.nn.Module` that wraps `GPT2LMHeadModel` and post-processes its hidden states:

1. Run the standard GPT-2 transformer stack with `output_hidden_states=True` and take `last_hidden_state`.
2. Apply Enhancement **#10** ([[Navier-Stokes-Damping|Navier-Stokes Damping Regularizer]], `damping_strength=0.005`) to smooth the hidden states.
3. Apply Enhancement **#3** ([[Golden-Flow-Norm|Golden Flow Norm]]) in place of the final LayerNorm, pulling values toward the golden attractor.
4. Project to vocabulary with the standard `lm_head`.

`main()` then loads the GPT-2 tokenizer, tokenizes the prompt `"The golden ratio in nature governs"`, and **greedy-decodes 30 new tokens** — each step re-runs the NRC-enhanced forward pass and takes `argmax` of the last-position logits.

> **⚠ Accuracy notes (read before using):**
> - The script's header comment claims four replacements (LayerNorm→GAFEN, Attention→Hodge attention, GELU→Floor-Sinh, post-output damping). **In the actual code, only #3 (GAFEN) and #10 (damping) are applied in the forward pass.** The Floor-Sinh module (#28) is *constructed* in `__init__` but never called in `forward`, and the Hodge attention (#7) is not wired in anywhere. Treat the header as aspirational; the effective pipeline is *transformer → damper → GAFEN → lm_head*.
> - On branch `cleanup/hardened-build-v0.1.0` the script imports from a legacy `enhancements.*` package that no longer exists. See §6 for the working import mapping.

---

## 2. Prerequisites

- Python 3.10+, `torch >= 2.0`
- `pip install transformers` (verified present as transformers 5.17.0 in the project venv)
- **Network access** to download GPT-2 weights and tokenizer from the Hugging Face Hub (~548 MB for `gpt2`)
- ~4 GB RAM for CPU inference on GPT-2 small (per the script header)
- The repository checked out (the script inserts `src/` into `sys.path`)

## 3. How to run it

From the repository root:

```bash
cd Ai-Enhancements
pip install -e .        # optional; the script also adds src/ to sys.path itself
pip install transformers
python examples/integration_huggingface.py
```

First run downloads the model — allow several minutes depending on bandwidth. Subsequent runs reuse the cached weights.

---

## 4. Step-by-step explanation

### Step [1/3] — Load GPT-2 and the NRC enhancements

```python
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
nrc_model = NRCEnhancedGPT2(model_name="gpt2")
nrc_model.eval()
```

Downloads (first run) and instantiates `GPT2LMHeadModel`, then constructs the three NRC modules sized to the model's hidden dimension (`n_embd = 768` for GPT-2 small):

| Module | Enhancement | Role |
|---|---|---|
| `GoldenFlowNorm(hidden_dim=768)` | #3 | Replaces the final LayerNorm |
| `NavierStokesDampingRegularizer(damping_strength=0.005)` | #10 | Damps hidden states after the transformer blocks |
| `FloorSinhActivation()` | #28 | Constructed but **not applied** in `forward` (see §1) |

### Step [2/3] — Tokenize the prompt

```python
prompt = "The golden ratio in nature governs"
inputs = tokenizer(prompt, return_tensors="pt")
```

### Step [3/3] — Generate with NRC enhancements active

```python
with torch.no_grad():
    generated_ids = inputs["input_ids"].clone()
    for _ in range(30):
        next_logits = nrc_model(generated_ids)              # NRC-enhanced forward
        next_token = next_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)

output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
```

A manual greedy loop: 30 iterations, each appending the single most likely next token. Because decoding is greedy (`argmax`, no sampling), the output is deterministic for a given model checkpoint.

The script finishes by printing the generated text and the "Enhancements Applied" list (#3, #10, #28).

---

## 5. Expected output

**Typical output** (structure verified from the code; the generated tokens themselves require the GPT-2 download, which could not be completed in this sandbox — see note below):

```
========================================================================
  NRC × HuggingFace GPT-2 Integration
  Golden Ratio: φ = 1.618033988749895
========================================================================

[1/3] Loading GPT-2 and NRC Enhancements...

[2/3] Prompt: "The golden ratio in nature governs"

[3/3] Generating with NRC Enhancements active...

────────────────────────────────────────────────────────────────────────
  NRC OUTPUT: The golden ratio in nature governs <30 model-generated tokens>
────────────────────────────────────────────────────────────────────────

  Enhancements Applied:
    #3  GAFEN — Golden Attractor Flow Normalisation
    #10 Navier-Stokes Damping Regulariser
    #28 Floor-Sinh Activation Regularizer

  Nexus Resonance Optimized Online. φ-Calibrated.
```

> **Verification status:** the full GPT-2 download (≈548 MB) could not be completed in this environment — the download stalled waiting on a network confirmation gate. What *was* verified: the complete wrapper logic (`NRCEnhancedGPT2.forward` + the 30-step greedy loop) was executed against a randomly-initialized tiny GPT-2 config and produced correctly-shaped, NaN-free logits, with 8 prompt tokens growing to 38 ids. The per-step shapes in the loop (`logits` = `(1, seq, vocab)`, `argmax` over the last position) match the code exactly.

---

## 6. Adapting the script (branch API drift)

Replace the three legacy imports with current `nrc_ai` names — everything else runs unchanged:

| Committed import | Working replacement (this branch) |
|---|---|
| `from enhancements.floor_sinh_activation import FloorSinhActivationRegularizer` | `from nrc_ai import FloorSinhActivation` |
| `from enhancements.golden_flow_norm import GoldenAttractorFlowNorm` | `from nrc_ai import GoldenFlowNorm` |
| `from enhancements.navier_stokes_damping import NavierStokesDampingRegulariser` | `from nrc_ai import NavierStokesDampingRegularizer` |

And the usages: `GoldenAttractorFlowNorm(normalized_shape=hidden_size)` → `GoldenFlowNorm(hidden_dim=hidden_size)`; `NavierStokesDampingRegulariser(damping_strength=0.005)` → `NavierStokesDampingRegularizer(damping_strength=0.005)`; `FloorSinhActivationRegularizer()` → `FloorSinhActivation()`.

## 7. Ideas for taking it further

- **Actually wire in #28:** apply `self.nrc_activation(...)` to the hidden states (or inside a copied MLP block) to match the script's documented intent.
- **Wire in #7:** replace GPT-2's attention with [[Hodge-Phi-Torsion-Attention|HodgePhiTTorsionAttention]] — this requires matching head dimensions and is non-trivial; prototype on the tiny-config setup first.
- **Try other checkpoints:** `NRCEnhancedGPT2(model_name=...)` accepts any GPT-2-family id; the wrapper sizes itself from `config.n_embd` automatically.
- **Compare outputs:** generate the same prompt with and without the NRC wrapper to isolate the enhancements' effect on the token distribution.
