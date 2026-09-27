# Tutorial: NRC Playground (GitHub Models)

How to try the NRC AI enhancements interactively, right in the browser, using the **GitHub Models** ecosystem — no local install needed. Distilled from `docs/NRC-Playground-Guide.md` and verified against the repository's `.github/prompts/` directory.

**Related pages:** [[Home|Home]] · [[GitHub-Models-Prompts-Suite|GitHub Models Prompts Suite]] · [[Quickstart-Tutorial|Quickstart]] · [[Tutorial-Ollama|Ollama Tutorial]]

---

## 1. What this is

The repository ships ready-made **prompt files** under `.github/prompts/` that turn GitHub Models (e.g. GPT-4o) into simulators of individual NRC enhancements — for example, simulating convergence curves under QRT damping or KV-cache folding behavior. You fill in a couple of variables (training step, loss value, sequence length…) and run the prompt from the GitHub web UI.

Available prompts in `.github/prompts/` (9 files, verified in the repo):

| Prompt file | Simulates |
|---|---|
| `qrt-optimizer-tracker.prompt.yml` | [[QRT-Turbulence-Optimizer|QRT Turbulence Optimizer]] convergence with Lyapunov stability |
| `resonance-kv-cache-folding.prompt.yml` | [[Resonance-Shard-KV-Cache|Resonance Shard KV Cache]] folding |
| `e8-lattice-embedding.prompt.yml` | [[E8-Golden-Basis-Embedding|E8 Golden Basis Embedding]] |
| `hodge-torsion-attention.prompt.yml` | [[Hodge-Phi-Torsion-Attention|Hodge φᵀ Torsion Attention]] |
| `mst-lyapunov-auditor.prompt.yml` | [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]] |
| `nrc-master-architect.prompt.yml` | Overall NRC architecture guidance |
| `phi-lossless-lora.prompt.yml` | [[Phi-Infinity-Lossless-LoRA|Phi∞ Lossless LoRA]] |
| `pisano-lr-scheduler.prompt.yml` | [[Pisano-Modulated-LR-Schedule|Pisano-Modulated LR Schedule]] |
| `tupt-modular-router.prompt.yml` | [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]] |

See [[GitHub-Models-Prompts-Suite|GitHub Models Prompts Suite]] for the full catalog.

---

## 2. Prerequisites

- A GitHub account (GitHub Models requires sign-in)
- A web browser — nothing to install

---

## 3. Step-by-step

### Step 1 — Open the repository's Models tab

Go to `https://github.com/Nexus-Resonance-Codex/Ai-Enhancements` and click the **Models** tab at the top of the repository page.

### Step 2 — Select a base model

Choose a model for the simulation. **GPT-4o is recommended** for simulating convergence curves (this matches the `model: "openai/gpt-4o"` field in the prompt files — e.g. `qrt-optimizer-tracker.prompt.yml` pins `openai/gpt-4o` with `temperature: 0.1`).

### Step 3 — Open the Prompts section

In the left sidebar of the Models view, click **Prompts**.

### Step 4 — Load an NRC prompt

Pick one of the NRC prompts, e.g.:

- **QRT Optimizer Tracker** — simulates an optimization step with QRT turbulence damping and Lyapunov stability checks. Its declared variables are `training_step` (e.g. 500, 2000, 10000), `loss_value`, and `gradient_norm`.
- **Resonance KV-Cache Folding** — simulates KV-cache folding behavior for a given sequence length.

Direct links to the prompt sources:

- [qrt-optimizer-tracker.prompt.yml](https://github.com/Nexus-Resonance-Codex/Ai-Enhancements/blob/main/.github/prompts/qrt-optimizer-tracker.prompt.yml)
- [resonance-kv-cache-folding.prompt.yml](https://github.com/Nexus-Resonance-Codex/Ai-Enhancements/blob/main/.github/prompts/resonance-kv-cache-folding.prompt.yml)

### Step 5 — Run the experiment

Enter your values for the prompt's variables (training step, loss value, gradient norm, or sequence length) and click **Run**. The model walks through the NRC procedure defined in the prompt — for the QRT tracker, that means applying the fractal turbulence damping factor, checking the digital-root invariant, and estimating convergence acceleration versus standard AdamW.

---

## 4. Expected output

You get a structured simulation trace following the prompt's steps. For example, the QRT Optimizer Tracker returns the damped update computation, the TTT-7 digital-root check, and a convergence-acceleration estimate. Exact numbers are illustrative — the model is *simulating* the enhancement's mathematics from the prompt, not executing the PyTorch code.

## 5. Evaluation

Per the guide, prompt runs are monitored for convergence fidelity and resonance stability; results can be reviewed in the repository's **Actions** tab.

## 6. Notes and limits

- The playground simulates NRC behavior through a hosted LLM — it is a fast way to explore what an enhancement *does*, but it is not a substitute for running the real modules (see [[Tutorial-Demo-Walkthrough|Demo Walkthrough]]).
- Prompt files live in the repo, so you can read exactly what the model is instructed to do before running anything.
- If the Models tab or a specific prompt isn't visible, check that you're signed in and that the repository's Models integration is enabled.
