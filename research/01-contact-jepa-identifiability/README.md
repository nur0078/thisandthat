# When Do Actions Give a World Model the Right Geometry?

[![Lean 4 Proof Check](https://github.com/nur0078/thisandthat/actions/workflows/lean-ci.yml/badge.svg)](https://github.com/nur0078/thisandthat/actions/workflows/lean-ci.yml)

Focused workshop paper and research suite investigating **when actions alone give a world model the right Euclidean geometry on bounded physical contact domains and when they stop being enough**, accompanied by a zero-custom-axiom Lean 4 (`v4.28.0`) formalization, deterministic PDE/quadrature verification, multi-seed neural/pixel/extension benchmarks, and a closed-loop Two-Room MPC/CEM planning gate against action-conditioned `LeWorldModel`.

## Main Results

1. **Passive Distribution-Matching Obstructions (Theorems 1 & 2):**
   - **Theorem 1 (Neumann Boundary Wall / SFA Context):** Contextualized against Slow Feature Analysis (Franzius et al., 2007; Sprekeler, 2011), whitened passive alignment on bounded reflecting domains solves a Neumann Sturm–Liouville problem whose minimizer collapses boundary sensitivity ($\phi_1'(\pm L) = 0$) and strictly beats linear coordinates even for Truncated-Gaussian OU.
   - **Theorem 2 (Helmholtz–Curl Obstruction):** Even *exact* oracle non-Gaussian distribution matching ($h_\# p = p$) fails whenever $\operatorname{curl}(T_t \mathrm{id}) \not\equiv 0$. On the two-particle contact triangle $\Omega_\triangle$, exact projection onto the $k=2$ Neumann cosine mode yields $c_2(t) = \frac{\sqrt{2}}{\pi^2} e^{-\pi^2 t}(1 - e^{-\pi^2 t}) > 0$ for **all** $t > 0$, guaranteeing strict descent via lag-adapted $(\psi_t, \operatorname{sgn}(\varepsilon_t))$ (while documenting the sign flip of fixed $\psi_\triangle$ near $t \approx 0.035$).
2. **Constructive Baseline — Action-Isometric JEPA (Theorems 3 & 4):**
   - Under explicit interior free-motion, known constant step size $\delta$, full-rank excitation ($d_a \ge d$), and orthogonal action-frame ($B(h) \in O(d)$) hypotheses, Koszul vanishing recovers global unit-scale rigid isometry $h(z, u) = Qz + b$ ($Q \in O(d)$) on connected convex or non-convex domains with $O(\delta^2)$ finite-step stability under $C^{1,1}(\bar{U})$ regularity.
3. **Where Actions Alone Stop Being Enough (Parts A–B & Two-Room Gate = `FAIL`):**
   - **Curved Control Metrics ($G(z) \in GL(d)$, Part A.1):** Pullback metric $J_{\tilde{h}}^\top J_{\tilde{h}} = (G G^\top)^{-1}$ incurs a Riemannian curvature obstruction $\operatorname{Riem}(g_{\mathrm{ctrl}}) \equiv 0$, broken explicitly by conformal $G(z) = (1+\|z\|_2^2)^{-1} I_2$ ($K(z) = -4/(1+\|z\|_2^2)^4 \neq 0$).
   - **Underactuation & 2-Frame Lifting (Parts A.3 & B.3):** Second-order velocity lifting recovers both position (`Scaled Orth R^2 = 0.9827`) and velocity (`0.9410`) on damped inertial Push-Box in L-Room, while contact separation drops effective rank.
   - **Two-Room Closed-Loop MPC/CEM Planning Gate (`FAIL`):** In `pixel_ego` with flickering distractors, `AI-JEPA` decisively outperforms `LeWorldModel` (`Cross Succ = 0.740` vs. `0.000`, `Scaled Orth R^2 = 0.9999` vs. `0.0801`, `Nuis = 0.0000` vs. `71.96%`). In `state_ego`, however, `LeWorldModel` already achieves `Scaled Orth R^2 = 0.9788` and ties `AI-JEPA` (`Cross Succ = 0.780` vs. `0.780`, `Cross Final Dist = 0.153` vs. `0.152`), because neither local predictor captures non-local wall-projection geometry $\Pi_{\mathrm{2R}}$ in open-loop rollouts. Per our pre-registered gate, the manuscript adopts the focused workshop framing centered on Theorems 2 and 3.
4. **Lean 4 Audit (`0` `sorry`s, `0` Custom Axioms):** Across 5 modules (`NeumannWall.lean`, `HelmholtzCurl.lean`, `KoszulRigidity.lean`, `StabilityFJM.lean`, `Extensions.lean`) and 33 proved theorems, the earlier unsound global Neumann axiom was replaced by `NeumannSpectralProblem`, leaving **0 custom axioms**.

## Directory Layout

| Path | Description |
| :--- | :--- |
| [REPORT.md](REPORT.md) | Complete technical report with all metrics (`Lin`, `Scaled Orth`, `Unit Orth`), Two-Room gate analysis, and Lean 4 audit |
| [STATUS.md](STATUS.md) | Verification ledger, Lean 4 theorem/axiom inventory, and completed milestones |
| [lean/](lean/) | Lean 4 (`v4.28.0`) + Mathlib (`v4.28.0`) formalization (`ContactJEPA`: 5 modules, 33 theorems, `0 sorry`, `0` custom axioms) |
| [experiments/](experiments/) | Deterministic, state, pixel, second-order, Part B extensions, and Two-Room planning scripts (`verify_theorems.py`, `train_aijepa.py`, `pixel_benchmark/train_pixel.py`, `second_order_ablation.py`, `extensions_benchmark.py`, `tworoom_planning.py`, `make_figures.py`, and `results/`) |
| [paper/](paper/) | Workshop manuscript ([main.tex](paper/main.tex), compiled [main.pdf](paper/main.pdf), and [figures/](paper/figures/) `fig1..fig5.{pdf,png}`) |

## Quickstart

Run all commands below from `research/01-contact-jepa-identifiability/`.

### Verify Lean 4 Proofs Locally

```bash
cd lean
lake exe cache get
lake build
```

### Reproduce Experiments & Figures

```bash
cd experiments
pip install -r requirements.txt
python verify_theorems.py                                       # Theorems 1 & 2 (FEM + 48x48 Duffy lag checks)
python train_aijepa.py --seeds 0 1 2 --steps 1200 --ablations  # State benchmark + LeWorldModel + FJM trace
python pixel_benchmark/train_pixel.py --seeds 0 1 2 --steps 800 # 64x64 RGB pixel benchmark + LeWorldModel
python second_order_ablation.py --seeds 0 1 2 --steps 1500     # Second-order double-integrator + LeWM 2-frame
python extensions_benchmark.py --seeds 0 1 2                    # Part B: SO(3), Stiefel, Push-Box L-Room
python tworoom_planning.py --seeds 0 1 2 3 4                    # R4 Two-Room CEM planning gate (5 seeds)
python make_figures.py                                          # Generates paper/figures/fig1..fig5.{pdf,png}
```

### Compile the Manuscript

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```
