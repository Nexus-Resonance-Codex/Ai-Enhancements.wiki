# Copilot Prompts Suite

The `Ai-Enhancements` repository ships **14 ready-made GitHub Copilot prompt files** in `.github/prompts/` (on the `feature/copilot-prompts-suite` branch). Each file is a specialist AI assistant for one part of the `nrc_ai` library: it carries the real class names, exact constructor signatures, and key NRC formulas, then walks you through your task step by step — with example questions, common-pitfall corrections, and a "verify it worked" checklist built in.

> **Note:** these replaced the old `.prompt.yml` suite written for GitHub Models. GitHub Models was retired on 2026-07-30, so the old files were removed. The `.prompt.md` format below is the living standard, runnable in Copilot Chat on github.com and in VS Code.

## How to use them

**On github.com (Copilot Chat):**
1. Open Copilot Chat on the repository page.
2. Click the paperclip and attach the prompt file (e.g. `.github/prompts/attention-suite.prompt.md`) plus any repo files it asks for (each prompt tells you exactly which `src/nrc_ai/*.py` files to attach).
3. Paste the prompt file's contents (or a `#file` reference) into chat and follow its interaction script.

**In VS Code:**
1. Open the repo, then open Copilot Chat.
2. Drag `.github/prompts/<name>.prompt.md` into the chat, or type `/` and pick the prompt file — reusable prompt files in `.github/prompts/` are offered as slash commands.
3. Add repo context with `@workspace` or by dragging in the specific source files the prompt names.

**Tip:** Copilot on github.com does not auto-load repo context, so always attach the files the prompt asks for — every prompt in this suite names its files explicitly.

## The 14 prompts

| File | What it does |
|---|---|
| `nrc-master-architect.prompt.md` | End-to-end NRC system design: goal → module stack → runnable PyTorch skeleton with shape asserts. Start here for new projects. |
| `nrc-quickstart-tutor.prompt.md` | Interactive install + first script in under 10 minutes. Patient, one step per turn, confirms each step before continuing. |
| `attention-suite.prompt.md` | Hodge torsion attention, QRT attention bias, Golden Spiral RoPE, phi-void positional encoding, Lucas sparse masks — including the RoPE shape trap and the single-tensor attention return. |
| `memory-suite.prompt.md` | Resonance KV-cache sharding, phi-infinity persistent memory, shard folding/unfolding, `ExecutiveAgent` orchestration — with the real `spawn_sub_model` API. |
| `optimizer-suite.prompt.md` | QRT turbulence optimizer, phi-inverse momentum (with the φ/φ⁻¹ sign gate explained), and elementwise MST Lyapunov clipping. |
| `scheduler-suite.prompt.md` | Pisano-modulated LR schedules (why the default period is 24) and the no-arg Lucas–Pell weight-decay utility. |
| `stability-auditor.prompt.md` | Triage for exploding gradients, representation collapse, and chaotic drift: audit harness, breach thresholds (0.381966, 10.96 nats), TTT-7 digital-root checks. |
| `tupt-suite.prompt.md` | The mod-9 rule taught properly: TUPT dropout, position-based token pruning (honestly labeled), and deterministic seeding. |
| `compression-suite.prompt.md` | Phi sharding, phi-infinity lossless LoRA (with real parameter-count math), E8-lattice-proxy embeddings, cross-domain lattice projection. |
| `activations-suite.prompt.md` | Floor-sinh activation, golden-flow norm, the drop-in `TripleThetaInitializer` linear, resonant weighting, prime-density sampling. |
| `protein-engine.prompt.md` | `NRCProteinFoldingEngine` under the 10.96-nat GTT target, plus the OpenFold integration walkthrough. |
| `regularizers-lab.prompt.md` | Navier-Stokes activation damping and the no-arg TUPT exclusion gradient router, with before/after micro-experiments. |
| `executive-agent.prompt.md` | Multi-model agent teams: naming agents, shared persistent memory, the forward/update pattern — and proactive correction of the hallucinated `route_task`/`store()`/`recall()` APIs. |
| `repo-contributor.prompt.md` | Contributing the maintainer-approved way: 68 tests, ruff, mypy, the vendored-math exemption, AGPL-3.0 standing rules, PR flow. |

## Accuracy guarantee

Every prompt embeds only **verified ground truth**: class names and constructor signatures taken from the [[API-Index|API Index]], terminology from the [[Glossary|Glossary]], and pitfalls from real bugs found during the docs audit (invented kwargs, the RoPE shape trap, tuple-unpacking the attention output, the non-existent `route_task`). If a prompt ever emits a signature you doubt, check it against the API Index — and file an issue if you find drift.

## For prompt authors

To add a 15th prompt, copy the structure of any existing file: YAML frontmatter (`name` + `description`), role definition, embedded knowledge with real signatures, an ordered interaction script, the exact files to attach, 5+ example Q&As, pitfalls with corrections, and a verification checklist. Validate frontmatter with `python -c "import yaml; yaml.safe_load(open('file.prompt.md').read().split('---')[1])"`.
