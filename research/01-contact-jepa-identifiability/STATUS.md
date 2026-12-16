# Project 01: Status Ledger

**Manuscript:** Focused Workshop Paper + Extended Appendices (`paper/main.pdf`, 17 pages; main body pp. 1–7)  
**Decision Gate (R4 Two-Room Planning):** **`FAIL`** (`state_ego` ties `0.780` vs. `0.780`, triggering workshop pivot around Theorems 2 & 3)  
**Folder:** `research/01-contact-jepa-identifiability/`

## 1. Proven & Verified Today

| Component | Mathematical Status | Numerical / Empirical Verification | Lean 4 Status (`v4.28.0`) |
| :--- | :--- | :--- | :--- |
| **Theorem 1: Neumann Boundary Wall (SFA Context)** | Contextualized against SFA (Franzius et al. 2007; Sprekeler 2011); Rayleigh–Ritz gap $\lambda_1 < 1/\mathrm{Var}_p(z)$ | `verify_theorems.py`: RBM gap `0.532586` (analytical `0.532599`); OU ($L=0.5\dots 3.0$) gap `2.030801` to `0.003465`, wall/mid slope `0.00418–0.01974` | `NeumannWall.lean`: 6 theorems, `0` `sorry`, **`0` custom axioms** (`NeumannSpectralProblem` replaces prior axiom) |
| **Theorem 2: Helmholtz–Curl Obstruction** | Complete all-$t>0$ proof via $k=2$ Neumann mode $c_2(t) = \frac{\sqrt{2}}{\pi^2} e^{-\pi^2 t}(1-e^{-\pi^2 t}) > 0$ & lag-adapted $(\psi_t, \operatorname{sgn}(\varepsilon_t))$ | `verify_theorems.py` ($N_q=48$, $n_{\mathrm{modes}}=200$): verifies fixed-$\psi_\triangle$ sign flip between $t=0.030$ (`-`) and $t=0.050$ (`+`), strict descent across $t \in \{0.005, 0.030, 0.050, 0.400\}$ (`dNorm ≤ 1.12e-19`) | `HelmholtzCurl.lean`: 12 theorems, `0` `sorry`, `0` custom axioms (incl. `HasDerivAt` links & `two_mode_dirichlet_pos`) |
| **Theorem 3: Action-Isometric Rigidity** | Scoped to interior free-motion, known constant $\delta$, full-rank excitation ($d_a \ge d$), $B(h) \in O(d)$ | `train_aijepa.py` & `train_pixel.py` (3 seeds): State `Scaled Orth R^2 = 0.9994 / 0.9992` (vs. `LeWM` `0.7767 / 0.9346`); Pixel `0.9998 / 0.9998` (vs. `LeWM` `0.1885 / 0.1220`, `42.9%–53.9%` nuisance) | `KoszulRigidity.lean`: 7 theorems, `0` `sorry`, `0` custom axioms (incl. Part A.1 $G \in GL(d)$ pullback) |
| **Theorem 4: Finite-Step Stability** | Strengthened regularity $C^{1,1}(\bar{U}) = W^{2,\infty}(U)$, $\|a_t\|_2 \le A_{\max}$, $E_{\mathrm{tay}} \le \frac{1}{4}L_J^2 V_{\max}^4 \delta^2$, + Part A.2 nonzero mean | `benchmark_results.json`: empirical FJM ratio stays in `2.04–2.79` as map error drops `0.01031 -> 0.00034` (`30.3x`) | `StabilityFJM.lean`: 4 theorems, `0` `sorry`, `0` custom axioms (incl. `nonzero_mean_excitation_decoupling`) |
| **Parts A & B Extensions ($SO(3)$, Stiefel, 2-Frame Lifting)** | Part A.1 curvature obstruction ($\mathrm{Riem}(g_{\mathrm{ctrl}}) \equiv 0$, $K(z) = -4/(1+\|z\|_2^2)^4$), Part A.2 nonzero mean, Part A.3 2-frame velocity lifting | `extensions_results.json` & `second_order.json`: $SO(3)$ `exp`/Cayley `0.9987` ScOrth; Stiefel $d_{\mathrm{lat}}\in\{4,8\}$ `0.9992–0.9995` (`Extra ≤ 0.0003`); Push-Box 2-frame `Pos 0.9827 / Vel 0.9410` | `Extensions.lean`: 4 theorems, `0` `sorry`, `0` custom axioms (`second_order_affine_lifting`, `skew_cayley_orthogonal_of_isUnit`, `stiefel_pullback`) |
| **R4 Two-Room Planning Gate** | Empirical diagnostic of non-local wall-projection boundary where local action-isometry alone stops being enough | `tworoom_planning.json` (5 seeds): `pixel_ego` `AI-JEPA` `0.740` vs. `LeWM` `0.000` (`Nuis 0.0000` vs. `0.7196`); `state_ego` ties `0.780` vs. `0.780` (`Scaled Orth R^2`: `0.9994` vs. `0.9788`) $\implies$ Gate **`FAIL`** | N/A (empirical control benchmark) |

## 2. Explicit Lean 4 Axiom Inventory

- **Custom axioms:** **0** across all 5 modules (`NeumannWall.lean`, `HelmholtzCurl.lean`, `KoszulRigidity.lean`, `StabilityFJM.lean`, `Extensions.lean`).
- **Standard Lean axioms only:** `propext`, `Classical.choice`, `Quot.sound` (verified across all 33 proved theorems).

## 3. Milestones

- [x] **R1:** Reframe manuscript around when actions give the right geometry and when they stop being enough; integrate SFA (2007/2008, 2011), Ahuja et al. (2022/2023), Zhang et al. (`2607.22430`), Liu et al. (`2609.31161`), and LeWorldModel (`2603.19312`); report `Lin R^2`, `Scaled Orth R^2`, and `Unit Orth R^2 (c=1)` everywhere.
- [x] **R2:** Complete Theorem 2 all-$t>0$ $k=2$ Neumann proof & lag sign checks (`t = 0.005, 0.030, 0.050, 0.400`), narrow Theorem 3/PushT scope, strengthen Theorem 4 to $C^{1,1}(\bar{U})$.
- [x] **R3:** Prove Parts A.1–A.3 in Appendices; implement & evaluate Part B (`SO(3)`, Stiefel $d_{\mathrm{lat}}\in\{4,8\}$, Push-Box L-Room).
- [x] **R4:** Implement action-conditioned `LeWorldModel` and run 5-seed Two-Room closed-loop CEM planning gate (`FAIL` -> workshop pivot).
- [x] **R5:** Audit Lean 4 library, eliminate unsound global Neumann axiom, formalize Parts A.1–A.3 & B (`lake build` green, 33 theorems, `0` `sorry`s, `0` custom axioms).
- [x] Compile workshop manuscript (`paper/main.tex` -> `paper/main.pdf`, 17 pages, zero `pdflatex` warnings/errors/overfull hboxes) and update `README.md`, `REPORT.md`, `STATUS.md`.
