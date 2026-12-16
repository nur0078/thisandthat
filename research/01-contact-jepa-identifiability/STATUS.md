# Project 01: Status Ledger

**Target Venues:** NeurIPS 2027 / ICML 2027 (Main Track — Theory + Embodied World Models)
**Folder:** `research/01-contact-jepa-identifiability/`

## 1. Proven & Verified Today

| Component | Mathematical Status | Numerical / Empirical Verification | Lean 4 Status (`v4.28.0`) |
| :--- | :--- | :--- | :--- |
| **Theorem 1: Neumann Boundary Wall** | Complete proof via Neumann Sturm-Liouville Rayleigh-Ritz principle ($\lambda_1 < 1/\mathrm{Var}(z)$, $\phi_1'(\pm L) = 0$) | Verified in `experiments/verify_theorems.py`: analytical RBM gap `0.532599`; P1 FEM ($N=400$) RBM gap `0.532586`, wall/mid slope `0.00393`; Truncated Gaussian OU ($L=0.5 \dots 3.0$) gap `2.030801` to `0.003465`, wall/mid slope `0.00418-0.01974` | `lean/ContactJEPA/NeumannWall.lean` (0 `sorry`; 1 axiom; auto-checked by GitHub Actions) |
| **Theorem 2: Helmholtz-Curl Obstruction** | Complete proof via area-preserving Hamiltonian flow $v = \nabla^\perp \psi$, Green's theorem, and 2-particle contact triangle counterexample | Verified in `experiments/verify_theorems.py` (Duffy quadrature $N_q=28$, RK4 flow, $t=0.4$): max row-sum error `1.332e-15`, $\Delta\mathcal{L}_t(h_{0.20}) = -1.3307\times 10^{-4}$, $|\Delta\mathbb{E}\|h\|^2| = 2.22\times 10^{-16}$ ($\le 1.55\times 10^{-15}$ overall) | `lean/ContactJEPA/HelmholtzCurl.lean` (0 `sorry`; 0 axioms; auto-checked by GitHub Actions) |
| **Theorem 3: Action-Isometric Rigidity (AI-JEPA)** | Complete proof via nuisance elimination, orthogonal pullback $J^\top J = I_d$, and 6-step Koszul vanishing ($\nabla^2 h \equiv 0$) | Verified in `experiments/train_aijepa.py` across 3 seeds (`1200` steps, `experiments/results/benchmark_results.json`) on Contact Triangle & Non-Convex L-Room (with ablations): AI-JEPA allo Orth $R^2 = 0.9998 \pm 0.0000$ / $0.9998 \pm 0.0001$, ego Orth $R^2 = 0.9994 \pm 0.0002$ / $0.9992 \pm 0.0004$, Nuis $= 0.0000 \pm 0.0000$ (vs. `aijepa_no_orth` collapse $0.0010$ / $0.0005$) | `lean/ContactJEPA/KoszulRigidity.lean` (0 `sorry`; 0 axioms — `connected_zero_hessian_affine` proved; auto-checked by GitHub Actions) |
| **Theorem 4: Finite-Step Stability (FJM Rigidity)** | Complete proof chaining centered excitation, Friesecke-James-Muller rigidity, and Poincare-Wirtinger | Verified along 1200-step training trajectory (`experiments/results/benchmark_results.json`): empirical FJM ratio stays in `2.04-2.79` as map error drops `0.01031 -> 0.00034` ($30.3\times$ reduction) | `lean/ContactJEPA/StabilityFJM.lean` (0 `sorry`; 0 axioms; auto-checked by GitHub Actions) |

## 2. Explicit Lean 4 Axiom Inventory

1. `neumann_bc_violation_forces_higher_modes` (`NeumannWall.lean`) — Sturm-Liouville Neumann boundary condition consequence on bounded `[-L, L]`.

_(Discharged: `connected_zero_hessian_affine` in `KoszulRigidity.lean` is now a proved `theorem` in Mathlib `v4.28.0` using `IsOpen.exists_is_const_of_fderiv_eq_zero`, `IsOpen.exists_eq_add_of_fderiv_eq`, `ContinuousLinearMap.fderiv`, and `Matrix.toEuclideanLin`; package total is `0` `sorry`s and `1` explicit axiom across all 4 modules.)_

## 3. Milestones

- [x] Discharge `connected_zero_hessian_affine` in `lean/ContactJEPA/KoszulRigidity.lean` (`lake build` green with 0 `sorry`s and 1 axiom).
- [x] Add and execute multi-seed PyTorch neural benchmark & ablations (`experiments/train_aijepa.py --seeds 0 1 2 --steps 1200 --ablations`) and figure generation (`experiments/make_figures.py` -> `paper/figures/fig1..fig4.{pdf,png}`).
- [x] Add and execute 64×64 RGB raw-pixel contact benchmark with flickering visual nuisance (`experiments/pixel_benchmark/train_pixel.py` -> `experiments/results/pixel_benchmark.json`: AI-JEPA ego Orth $R^2 = 0.9998$ / $0.9997$, Nuis $= 0.0000$).
- [x] Add and execute bounded 2D second-order double-integrator velocity-lifting ablation (`experiments/second_order_ablation.py` -> `experiments/results/second_order.json`: AI-JEPA 2-frame lifted Pos Orth $R^2 = 0.9124$, Vel Orth $R^2 = 0.8376$).
- [x] Compile publication-ready manuscript with full proofs and appendices (`paper/main.tex` -> `paper/main.pdf`).
- [ ] Confirm green GitHub Actions checkmark on `.github/workflows/lean-ci.yml`.
- [ ] Future work: scale to 3D raw-pixel manipulation (Push-T, OGBench-Cube, IntPhys 2) and nonholonomic underactuated theory ($d_a < d$).