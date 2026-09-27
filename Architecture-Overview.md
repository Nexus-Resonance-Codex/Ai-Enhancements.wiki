# Architecture Overview: Deterministic Deep Learning via NRC

The Nexus Resonance Codex replaces classical stochastic assumptions in artificial intelligence with deterministic geometry grounded in number theory, fluid mechanics, and Lyapunov stability.

> This page states the theory. For the implementation view — traced imports, module composition, and dataflow — see [[Architecture-Deep-Dive|Architecture Deep Dive]]. For every public class, see [[API-Index|API Index]]; for term definitions, the [[Glossary|Glossary]].

## Theoretical Pillars

### 1. The Golden Ratio ($\phi$) Scaling Invariant
The golden ratio $\phi = \frac{1 + \sqrt{5}}{2} \approx 1.61803398875$ represents the maximally irrational number, providing optimal non-colliding spacing across high-dimensional projection manifolds:
$$\phi^2 = \phi + 1, \quad \phi^{-1} = \phi - 1 \approx 0.61803398875, \quad \phi^{-2} \approx 0.38196601125$$

In the code, $\phi$ is the universal scaling constant (`PHI_FLOAT` in `src/nrc_ai/_nrc_math/phi.py`): clipping bounds, attention biases, scheduler phases, and compression tiers are all expressed as powers of $\phi$. See [[Glossary|Glossary — phi]].

### 2. Trageser Tensor Theorem (TTT-7 Stability Locus)
Every numerical representation is classified by its digital root modulo 9:
$$\text{dr}(n) = (n - 1) \pmod 9 + 1$$
- **Resonant Stable Locus:** $\mathcal{R}_{\text{stable}} = \{1, 2, 4, 5, 7, 8\}$, anchored at **Digital Root 7**.
- **Chaotic Void:** $\mathcal{C}_{\text{void}} = \{3, 6, 9\}$. Gradient updates and parameter states residing in the chaotic void exhibit high entropy and rapid representation collapse.

This is implemented as the TUPT exclusion gate (`TUPT_MODULUS = 9`, `TUPT_UNSTABLE = {0, 3, 6, 9}` in `src/nrc_ai/_nrc_math/tupt_exclusion.py`; note $9 \bmod 9 = 0$, so the code's set is exactly the void above) and consumed by [[TUPT-Modular-Dropout|TUPT Modular Dropout]], [[TUPT-Token-Pruning|TUPT Token Pruning]], [[TUPT-Sync-Seed|TUPT Sync Seed]], and [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]]. See [[Glossary|Glossary — TUPT, TTT-7, digital root]].

### 3. Modular Sieve Training (MST) & Lyapunov Bounding
Feature propagation and weight updates are strictly bounded by the maximum Lyapunov exponent $\lambda_{\text{max}}$, preventing gradient explosion and numerical overflow during continuous sequence ingestion.

The code calibrates this bound to `MST_LAMBDA = 0.381966` ($= 1/\phi^2$) in `src/nrc_ai/_nrc_math/mst.py`, alongside the MST map modulus `MST_MODULUS = 24389`; [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]] clamps gradients to $\pm 0.381$ by default. See [[Glossary|Glossary — MST, Lyapunov]].

## See also

- [[Architecture-Deep-Dive|Architecture Deep Dive]] — traced module composition and training-step dataflow
- [[API-Index|API Index]] — all 33 public classes with verified signatures
- [[FAQ|FAQ]] and [[Troubleshooting|Troubleshooting]] — getting started and common errors
