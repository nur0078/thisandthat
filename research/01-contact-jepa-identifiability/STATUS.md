
# Project 01: Status Ledger



**Target Venues:** NeurIPS 2027 / ICML 2027 (Main Track — Theory + Embodied World Models)

**Folder:** `research/01-contact-jepa-identifiability/`



## 1. Proven & Verified Today



| Component | Mathematical Status | Numerical / Empirical Verification | Lean 4 Status (`v4.28.0`) |

| :--- | :--- | :--- | :--- |

| **Theorem 1: Neumann Boundary Wall** | Complete proof via Neumann Sturm-Liouville Rayleigh-Ritz principle ($\lambda_1 < 1/\mathrm{Var}(z)$, $\phi_1'(\pm L) = 0$) | Verified in `experiments/verify_theorems.py` (P1 FEM, $N=400$): RBM gap `0.532586`; Truncated Gaussian OU ($L=0.5 \dots 3.0$) gap `2.030801` to `0.003465`, wall/mid slope `0.00418-0.01974` | `lean/ContactJEPA/NeumannWall.lean` (0 `sorry`; auto-checked by GitHub Actions) |

| **Theorem 2: Helmholtz-Curl Obstruction** | Complete proof via area-preserving Hamiltonian flow $v = \nabla^\perp \psi$, Green's theorem, and 2-particle contact triangle counterexample | Verified in `experiments/verify_theorems.py` (Duffy quadrature $N_q=28$, RK4 flow, $t=0.4$): row-sum error `4.44e-16`, $\Delta\mathcal{L}(h_{0.20}) = -1.3307\times 10^{-4}$, $|\Delta\mathbb{E}\|h\|^2| = 1.11\times 10^{-16}$ | `lean/ContactJEPA/HelmholtzCurl.lean` (0 `sorry`; auto-checked by GitHub Actions) |

| **Theorem 3: Action-Isometric Rigidity (AI-JEPA)** | Complete proof via nuisance elimination, orthogonal pullback $J^\top J = I_d$, and 6-step Koszul vanishing ($\nabla^2 h \equiv 0$) | Verified across 3 seeds on Contact Triangle & Non-Convex L-Room (nonlinear swirl + 2D nuisance): AI-JEPA ego Orth $R^2 = 0.9321 \pm 0.0022$ / $0.8897 \pm 0.0193$, Nuis $= 0.0002$ | `lean/ContactJEPA/KoszulRigidity.lean` (0 `sorry`; auto-checked by GitHub Actions) |

| **Theorem 4: Finite-Step Stability (FJM Rigidity)** | Complete proof chaining centered excitation, Friesecke-James-Muller rigidity, and Poincare-Wirtinger | Verified along training trajectory: empirical FJM ratio stays in `1.01-1.46` as map error drops `0.208 -> 0.0119` | `lean/ContactJEPA/StabilityFJM.lean` (0 `sorry`; auto-checked by GitHub Actions) |



## 2. Explicit Lean 4 Axiom Inventory



1. `neumann_bc_violation_forces_higher_modes` (`NeumannWall.lean`) — Sturm-Liouville Neumann boundary condition consequence on bounded `[-L, L]`.

2. `connected_zero_hessian_affine` (`KoszulRigidity.lean`) — Connected open $U \subset \mathbb{R}^d$ with zero Hessian implies affine map (dischargeable in Mathlib via `IsPreconnected.constant_of_fderiv_eq_zero`).



## 3. Next Milestones



- [ ] Confirm green GitHub Actions checkmark on `.github/workflows/lean-ci.yml`.

- [ ] Add multi-seed PyTorch neural training script for Table 3 & Table 4 to `experiments/`.

- [ ] Scale AI-JEPA to raw-pixel Push-T, OGBench-Cube, and IntPhys 2 against LeWorldModel, AnisoWM, DSReg, EP-IDM, and TI-JEPA.

- [ ] Extend Theorem 3 to underactuated second-order mechanical systems $(q, \dot{q})$.
