# Tutorial: Running the NRC AI Engine with Ollama

How to install Ollama, pull the base model, and create the **NRC AI Engine** — a custom Ollama model whose system prompt embeds the NRC mathematical framework (QRT, MST, TUPT, φ constants) so it reasons using NRC concepts. Distilled from `docs/OLLAMA_GUIDE.md` and verified against the repository's `Modelfile`.

**Related pages:** [[Home|Home]] · [[Installation-Guide|Installation Guide]] · [[Quickstart-Tutorial|Quickstart]] · [[GitHub-Models-Prompts-Suite|GitHub Models Prompts Suite]]

---

## 1. What this does

The repository ships a `Modelfile` (repo root) that builds a custom Ollama model named `nrc-ai-engine` on top of `llama3.2:3b`. The Modelfile:

- Sets inference parameters tuned to NRC constants — temperature `0.618` (= φ⁻¹), `top_k 36`, context window `num_ctx 4096`, repeat penalty `1.1442` (≈ φ/√2). All verified in the actual `Modelfile`.
- Installs a long `SYSTEM` prompt containing the NRC framework: immutable constants (φ, φ⁻¹, θ_QRT = 51.853°, TUPT modulus 2187, MST modulus 24389, …), the QRT wave function, the MST step, the Binet formula, and the TTT/TUPT exclusion rules.

> Understand what this is: the model **simulates NRC reasoning via its system prompt** — it does not execute the `nrc_ai` Python modules. For running the actual PyTorch enhancements, see [[Tutorial-Demo-Walkthrough|Demo Walkthrough]].

---

## 2. Prerequisites

| Requirement | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| GPU VRAM | 4 GB (e.g. GTX 1650, RTX 3050 Ti) | 8 GB (RTX 3060+) |
| Disk | ~5 GB for model weights | ~5 GB |
| OS | Windows 10+, macOS 12+, Linux | Any |

CPU-only systems work — Ollama falls back to CPU inference automatically (slower, roughly 2–5 tokens/sec per the guide, but functional).

---

## 3. Step 1 — Install Ollama

**Linux:**

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

**macOS:** download from [ollama.com/download/mac](https://ollama.com/download/mac), drag `Ollama.app` to Applications, launch it, then verify with `ollama --version` in Terminal.

**Windows:** download the installer from [ollama.com/download/windows](https://ollama.com/download/windows), run it, then verify with `ollama --version` in PowerShell.

> Linux NVIDIA users: make sure the NVIDIA driver (and CUDA toolkit) is installed so Ollama can use the GPU — e.g. `sudo apt install system76-cuda-latest` on Pop!_OS, or the Additional Drivers tool on Ubuntu.

## 4. Step 2 — Pull the base model

The Modelfile builds `FROM llama3.2:3b`. Pull it first (~2 GB download):

```bash
ollama pull llama3.2:3b
ollama list        # confirm llama3.2:3b is present
```

## 5. Step 3 — Create the NRC model

From the repository root (the directory containing `Modelfile`):

```bash
cd /path/to/Ai-Enhancements
ollama create nrc-ai-engine -f Modelfile
```

Typical output:

```
transferring model data...
using existing layer sha256:...
creating new layer sha256:...
writing manifest
success
```

Verify:

```bash
ollama list        # nrc-ai-engine should now appear alongside llama3.2:3b
```

## 6. Step 4 — Run it

```bash
ollama run nrc-ai-engine
```

Per the guide, the engine should open with its activation phrase:

> *"Nexus Resonance Optimized Online. Systems Calibrated to φ. 2048D Lattice Projected. Operating within 4GB VRAM. Ready."*

## 7. Step 5 — Verify the NRC framework is active

Try these test prompts (from `docs/OLLAMA_GUIDE.md`):

1. **Mathematical constants** — *"What is the QRT wave function and what are the exact NRC constants?"*
   Expected: the model recites `QRT(x) = sin(φ·√2·51.853·x)·exp(-x²/φ)+cos(π/φ·x)` and lists φ = 1.618…, θ_QRT = 51.853°, etc.
2. **Enhancement recall** — *"Explain Enhancement #7 (Hodge Torsion Attention) and how it modifies standard self-attention."*
   Expected: a description of the φ·sin(θ_qrt·Δpos) torsion bias added to QKᵀ scores.
3. **Code generation** — *"Write a PyTorch module that implements the Pisano-Modulated Learning Rate Schedule."*
   Expected: working Python importing from `nrc_ai` with a 24-step cycle.
4. **Protein folding** — *"How would you fold a sequence MKTIIALSYIFCLVFA using the 2048D lattice protocol?"*
   Expected: a technical description of residue→lattice mapping with TUPT exclusions and φ⁻¹ contraction.

> These are prompt-level behaviors of the LLM, so exact wording will vary run to run. The guide's "expected" outputs describe the *kind* of answer a correctly built model gives.

---

## 8. Troubleshooting

**Out of memory.** Close GPU-heavy apps, then cap Ollama's VRAM before re-running:

```bash
# Linux/macOS
export OLLAMA_MAX_VRAM=3500000000   # 3.5 GB in bytes
# Windows PowerShell
$env:OLLAMA_MAX_VRAM = "3500000000"
```

**`ollama run nrc-ai-engine` says the model doesn't exist.** You are probably in the wrong directory — `ollama create` must run where the `Modelfile` lives. Re-run step 3 from the repo root.

**Slow generation.** CPU-only inference on a 3B model is typically a few tokens/second. Check GPU detection with `ollama ps`; on Linux verify CUDA with `nvidia-smi`.

---

## 9. Customization (from the Modelfile)

- **Larger base model (8 GB+ VRAM):** change the first line of `Modelfile` to `FROM llama3.2:8b` (or `llama3.1:8b`), then re-run `ollama create nrc-ai-engine -f Modelfile`.
- **Larger context window:** edit `PARAMETER num_ctx 8192` (default in the Modelfile is `4096`, chosen to avoid KV-cache overflow on 4 GB VRAM cards).
- **More creative / more precise:** the default `PARAMETER temperature 0.618` (= φ⁻¹) is the balanced setting; raise toward `0.8` for creativity or lower toward `0.3` for determinism.
