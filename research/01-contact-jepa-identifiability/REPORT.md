# Technical Report: When Do Actions Give a World Model the Right Geometry?

## Exact Distribution Obstructions, Action-Isometric Rigidity, and Where Actions Stop Being Enough

**Project:** `01-contact-jepa-identifiability`  
**Repository:** `nur0078/thisandthat` (`research/01-contact-jepa-identifiability/`)  
**Manuscript Format:** Focused Workshop Paper + Extended Appendices (`paper/main.pdf`, 17 pages; main body pp. 1–7)  
**Formal Verification:** Lean 4 (`v4.28.0`) + Mathlib (`v4.28.0`) — **5 modules, 33 theorems, `0` `sorry`s, `0` custom axioms**  
**Two-Room Decision Gate:** **`FAIL`** (drives workshop framing centered on Theorems 2 & 3)  
**Date:** December 2026

---

## Executive Summary

This report documents our complete theoretical, formal, and empirical revision addressing when actions alone give a world model the right Euclidean geometry on bounded physical contact domains—and where they stop being enough.

1. **Theorem 1 (Neumann Boundary Wall — SFA Context):** Contextualized explicitly against classical Slow Feature Analysis (Franzius, Sprekeler, & Wiskott 2007/2008; Sprekeler 2011), whitened passive alignment on bounded $[-L, L]$ solves a homogeneous Neumann Sturm–Liouville Rayleigh–Ritz problem, collapsing wall sensitivity ($\phi_1'(\pm L) = 0$) and incurring a strict gap $\lambda_1 < 1/\operatorname{Var}_p(z)$ even for Truncated-Gaussian OU.
2. **Theorem 2 (Helmholtz–Curl Obstruction for All $t > 0$):** Even under *exact* non-Gaussian pushforward matching $h_\# p = p$, $h = \mathrm{id}$ fails stationarity whenever $\operatorname{curl}(T_t \mathrm{id}) \not\equiv 0$. On the two-particle contact triangle $\Omega_\triangle$, projecting $D(-1, \cdot) - g(\cdot)$ onto the $k=2$ Neumann cosine mode yields the non-cancelling two-term Dirichlet series $c_2(t) = \frac{\sqrt{2}}{\pi^2} e^{-\pi^2 t}(1 - e^{-\pi^2 t}) > 0$ for **all** $t > 0$. We prove strict descent using lag-dependent $(\psi_t, \operatorname{sgn}(\varepsilon_t))$ and report the sign flip of fixed $\psi_\triangle$ between $t = 0.030$ and $t = 0.050$.
3. **Theorems 3 & 4 (Constructive Action-Isometric Rigidity & $C^{1,1}$ Stability):** Under explicit interior free-motion, known constant step size $\delta$, full-rank excitation ($d_a \ge d$), and orthogonal action-frame ($B(h) \in O(d)$) hypotheses, Koszul vanishing yields global unit-scale rigid isometry $h(z, u) = Qz + b$ ($Q \in O(d)$) on connected convex or non-convex domains. Strengthening regularity to $C^{1,1}(\bar{U}) = W^{2,\infty}(U)$ with bounded action support $\|a_t\|_2 \le A_{\max}$ makes $E_{\mathrm{tay}} \le \frac{1}{4} L_J^2 V_{\max}^4 \delta^2 = O(\delta^2)$ rigorous in Theorem 4.
4. **Parts A.1–A.3 & Part B (Exact Boundaries Where Actions Stop Being Enough):**
   - **Part A.1 (Curved Control Metrics):** For $G(z) \in GL(d)$ (including state-dependent step size $\delta(z)$), $J_{\tilde{h}}^\top J_{\tilde{h}} = (G G^\top)^{-1} =: g_{\mathrm{ctrl}}(z)$ incurs a Riemannian curvature obstruction $\operatorname{Riem}(g_{\mathrm{ctrl}}) \equiv 0$, broken by conformal $G(z) = (1+\|z\|_2^2)^{-1} I_2$ ($K(z) = -4/(1+\|z\|_2^2)^4 \neq 0$).
   - **Part A.2 (Nonzero Mean Excitation):** $\mathbb{E}[a_t \mid z_t] = \mu_a(z_t)$ is absorbed cleanly into $\hat{m}(h)$ while preserving orthogonal decoupling under $\operatorname{Cov}(a_t \mid z_t) \succeq \sigma_{\min}^2 I_d$.
   - **Part A.3 (2-Frame Velocity Lifting):** Formalized and validated for second-order underactuated kinematics ($d_a = d < 2d$), with an explicit caveat for contact-separation rank drops (e.g., Push-T).
   - **Part B ($SO(3)$, Stiefel, Push-Box):** Implemented and verified multi-seed across `SO(3)` (`matrix_exp` and Cayley), semi-orthogonal Stiefel frames $\mathrm{St}(2, d_{\mathrm{lat}})$ ($d_{\mathrm{lat}} \in \{4, 8\}$), and damped inertial Push-Box in $\Omega_{\mathrm{L}}$.
5. **Two-Room Closed-Loop MPC/CEM Gate (`FAIL`):** Compared against action-conditioned `LeWorldModel` (`encoder + MLP([h, a]) + SIGReg`) across 5 seeds (`0..4`). In `pixel_ego` with flickering distractors, `AI-JEPA` dominates (`Cross Succ = 0.740` vs. `0.000`, `Scaled Orth R^2 = 0.9999` vs. `0.0801`, `Nuis = 0.0000` vs. `71.96%`). In `state_ego`, `LeWorldModel` recovers `Scaled Orth R^2 = 0.9788` and ties `AI-JEPA` (`Cross Succ = 0.780` vs. `0.780`, `Cross Final Dist = 0.153` vs. `0.152`), triggering our workshop pivot.

---

## 1. Fair Evaluation Metrics & Baselines

All empirical scripts report three complementary geometric recovery metrics alongside nuisance leakage (`nuis_frac`):
- **`Lin R^2`:** Unconstrained affine least-squares fit $Ah + c \to z$.
- **`Scaled Orth R^2`:** Optimal isotropic scale $s^*$ on Procrustes alignment $P = U V^\top$ from thin SVD of $h_c^\top z_c$: $1 - \sum \|z_{c,i} - s^* P^\top h_{c,i}\|_2^2 / \mathrm{SS}_{\mathrm{tot}, z}$.
- **`Unit Orth R^2 (c=1)`:** Exact unit-scale Procrustes fit ($s = 1$).

Reporting `Scaled Orth R^2` ensures whitened and SIGReg-regularized baselines (including action-conditioned `LeWorldModel`, Maes et al. 2026) are not unfairly penalized by global isotropic scaling.

---

## 2. Deterministic Verification (Theorems 1 & 2)

### 2.1 Theorem 1 (P1 Finite Elements, $N = 400$)
- **1D RBM ($[-1, 1]$):** Analytical $\lambda_1 = \pi^2/4 = 2.467401$, gap $= 0.532599$; P1 FEM ($N=400$) gives $\lambda_1 = 2.467414$, gap $= 0.532586$, wall/mid slope $= 0.00393$.
- **Truncated-Gaussian OU ($V(z) = z^2/2$, $L \in \{0.5, 1.0, 1.5, 2.0, 3.0\}$):** Strict energy gap drops from `2.030801` ($L=0.5$) to `0.003465` ($L=3.0$) with wall/center slope $\le 0.01974$.

### 2.2 Theorem 2 Lag Sign Checks ($48 \times 48$ Duffy Quadrature, $n_{\mathrm{modes}} = 200$)

| Lag $t$ | Row-Sum Err | $I_\triangle(t)$ (Sign) | $\varepsilon_{\mathrm{test},\triangle}$ | $\Delta \mathcal{L}_t(\psi_\triangle)$ | $c_2(t)$ | $I_{\mathrm{bump}}(t)$ | $\Delta \mathcal{L}_t(\psi_t)$ | $\lvert \Delta\mathbb{E}\|h\|^2 \rvert_{\mathrm{bump}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.005 | `6.14e-11` | `-2.95e-09` (`-`) | `-6.69e-07` | `-2.89e-15` | `0.00657` | `+1.86e-06` | `-1.00e-09` | `9.97e-21` |
| 0.030 | `3.55e-14` | `-3.40e-07` (`-`) | `-2.96e-05` | `-1.51e-11` | `0.02731` | `+3.10e-05` | `-3.74e-08` | `6.36e-20` |
| 0.050 | `2.55e-14` | `+2.63e-07` (`+`) | `+1.97e-05` | `-7.77e-12` | `0.03407` | `+6.60e-05` | `-1.04e-07` | `1.12e-19` |
| 0.400 | `3.77e-15` | `+6.46e-04` (`+`) | `+1.03e-01` | `-9.99e-05` | `0.00271` | `-4.16e-04` | `-5.09e-06` | `1.02e-19` |

At $t = 0.400$ ($N_q = 28$, max row-sum error `1.332e-15`), $\psi_\triangle$ yields $\Delta \mathcal{L}_{0.4}(h_{0.20}) = -1.3307 \times 10^{-4}$ with $|\Delta \mathbb{E}\|h\|^2| = 2.22 \times 10^{-16}$.

---

## 3. Empirical Results Summary

### 3.1 Core State-Space Benchmark (`benchmark_results.json`, 3 seeds, 1200 steps, $\delta=0.06$)

| Domain | Method | Lin $R^2$ | Scaled Orth $R^2$ | Unit Orth $R^2$ ($c=1$) | Cond. Num. | Nuis. Frac. |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Triangle | LeJEPA (SIGReg) | $0.9283 \pm 0.0009$ | $0.8875 \pm 0.0038$ | $0.5421 \pm 0.0138$ | $3.266 \pm 0.058$ | $0.0000$ |
| Triangle | Whiten JEPA | $0.9214 \pm 0.0071$ | $0.8272 \pm 0.0081$ | $-0.5560 \pm 0.0480$ | $3.588 \pm 0.221$ | $0.0000$ |
| Triangle | LeWorldModel (ego) | $0.8396 \pm 0.0094$ | $0.7767 \pm 0.0061$ | $-0.4995 \pm 0.0371$ | $1.430 \pm 0.010$ | $0.0000$ |
| Triangle | AI-JEPA (allo) | $0.9998 \pm 0.0000$ | $0.9998 \pm 0.0000$ | $0.9998 \pm 0.0000$ | $1.059 \pm 0.002$ | $0.0000$ |
| Triangle | AI-JEPA (ego) | $0.9994 \pm 0.0002$ | $0.9994 \pm 0.0002$ | $0.9994 \pm 0.0002$ | $1.061 \pm 0.002$ | $0.0000$ |
| Triangle | AI-JEPA (no-orth B) | $0.7753 \pm 0.0694$ | $0.7380 \pm 0.0351$ | $0.0010 \pm 0.0004$ | $7.260 \pm 1.282$ | $0.0134$ |
| Triangle | AI-JEPA (MSE) | $0.9994 \pm 0.0001$ | $0.9994 \pm 0.0001$ | $0.9994 \pm 0.0001$ | $1.068 \pm 0.002$ | $0.0000$ |
| L-Room | LeJEPA (SIGReg) | $0.9520 \pm 0.0024$ | $0.9325 \pm 0.0029$ | $0.7740 \pm 0.0033$ | $2.188 \pm 0.075$ | $0.0000$ |
| L-Room | Whiten JEPA | $0.9688 \pm 0.0004$ | $0.9315 \pm 0.0022$ | $0.2613 \pm 0.0184$ | $1.959 \pm 0.016$ | $0.0000$ |
| L-Room | LeWorldModel (ego) | $0.9645 \pm 0.0011$ | $0.9346 \pm 0.0008$ | $0.4201 \pm 0.0036$ | $1.804 \pm 0.047$ | $0.0000$ |
| L-Room | AI-JEPA (allo) | $0.9999 \pm 0.0001$ | $0.9999 \pm 0.0001$ | $0.9998 \pm 0.0001$ | $1.044 \pm 0.008$ | $0.0000$ |
| L-Room | AI-JEPA (ego) | $0.9993 \pm 0.0004$ | $0.9992 \pm 0.0004$ | $0.9992 \pm 0.0004$ | $1.058 \pm 0.012$ | $0.0000$ |
| L-Room | AI-JEPA (no-orth B) | $0.5581 \pm 0.0691$ | $0.5081 \pm 0.1114$ | $0.0005 \pm 0.0002$ | $4.784 \pm 1.825$ | $0.0251$ |
| L-Room | AI-JEPA (MSE) | $0.9988 \pm 0.0008$ | $0.9986 \pm 0.0009$ | $0.9986 \pm 0.0009$ | $1.066 \pm 0.011$ | $0.0000$ |

### 3.2 Raw-Pixel $64 \times 64$ RGB Benchmark (`pixel_benchmark.json`, 3 seeds, 800 steps, $\delta=0.10$)

| Domain | Method | Lin $R^2$ | Scaled Orth $R^2$ | Unit Orth $R^2$ ($c=1$) | Nuis. Frac. |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Triangle | LeJEPA (SIGReg) | $0.3335 \pm 0.1238$ | $0.1727 \pm 0.0313$ | $0.0001 \pm 0.0000$ | $0.3569 \pm 0.1465$ |
| Triangle | Whiten JEPA | $0.7787 \pm 0.2453$ | $0.6572 \pm 0.3112$ | $-0.2568 \pm 0.1866$ | $0.1822 \pm 0.2573$ |
| Triangle | LeWorldModel (ego) | $0.2197 \pm 0.1024$ | $0.1885 \pm 0.0832$ | $0.0001 \pm 0.0000$ | $0.5392 \pm 0.3036$ |
| Triangle | AI-JEPA (ego) | $0.9999 \pm 0.0000$ | $0.9998 \pm 0.0000$ | $0.9998 \pm 0.0001$ | $0.0000 \pm 0.0000$ |
| L-Room | LeJEPA (SIGReg) | $0.1455 \pm 0.0854$ | $0.0971 \pm 0.0506$ | $0.0000 \pm 0.0000$ | $0.4241 \pm 0.1689$ |
| L-Room | Whiten JEPA | $0.4626 \pm 0.3823$ | $0.4321 \pm 0.3742$ | $0.0944 \pm 0.1321$ | $0.3475 \pm 0.3140$ |
| L-Room | LeWorldModel (ego) | $0.2188 \pm 0.1823$ | $0.1220 \pm 0.0891$ | $0.0001 \pm 0.0001$ | $0.4286 \pm 0.3405$ |
| L-Room | AI-JEPA (ego) | $0.9998 \pm 0.0001$ | $0.9998 \pm 0.0001$ | $0.9997 \pm 0.0002$ | $0.0000 \pm 0.0000$ |

### 3.3 Part B Extensions (`extensions_results.json` & `second_order.json`, 3 seeds, 1500 steps)

- **Part B.1 ($SO(3)$ Contact Simplex $\Omega_{\Delta,3}$):** `aijepa_so3_expm` and `aijepa_so3_cayley` both reach `Scaled Orth R^2 = 0.9987 ± 0.0002` (`Unit Orth = 0.9987`, `Nuis = 0.0000`) vs. `lewm` (`0.6698 ± 0.1290`), `lejepa` (`0.8725`), and `whiten` (`0.7141`).
- **Part B.2 (Stiefel $B(h) \in \mathrm{St}(2, d_{\mathrm{lat}})$ for $d_{\mathrm{lat}} \in \{4, 8\}$):** On Triangle & L-Room, `aijepa_stiefel_d4` and `aijepa_stiefel_d8` attain `Scaled Orth R^2 = 0.9992–0.9995` and `Extra-Dim Frac ≤ 0.0003` (vs. `LeWorldModel` `0.8284–0.9079` and `Extra-Dim Frac = 0.4301–0.5558`).
- **Part B.3 & Second-Order Velocity Lifting:** On $\Omega_\triangle$ Double-Integrator (`second_order.json`), `aijepa_2frame` gets `Pos ScOrth = 0.9777`, `Vel ScOrth = 0.9245` (`LeWM 2-frame`: `Vel ScOrth = 0.0111`). On $\Omega_{\mathrm{L}}$ Push-Box (`extensions_results.json`), `aijepa_1frame` is velocity-blind (`Vel ScOrth = 0.0024`) while `aijepa_2frame` achieves `Pos ScOrth = 0.9827`, `Vel ScOrth = 0.9410`.

### 3.4 Two-Room Closed-Loop CEM Planning Gate (`tworoom_planning.json`, 5 seeds, Gate = `FAIL`)

| Regime | Method | Scaled Orth $R^2$ | Unit Orth $R^2$ | Nuis. Frac. | Cross Succ. | Cross Final Dist | All Succ. |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| State (Allo) | LeWorldModel | $0.9696 \pm 0.0121$ | $-0.6359 \pm 0.0521$ | $0.0000$ | $0.760 \pm 0.080$ | $0.170 \pm 0.059$ | $0.880 \pm 0.040$ |
| State (Allo) | AI-JEPA | $0.9997 \pm 0.0000$ | $0.9995 \pm 0.0000$ | $0.0000$ | $0.740 \pm 0.080$ | $0.184 \pm 0.075$ | $0.870 \pm 0.040$ |
| State (Ego) | LeWorldModel | $0.9788 \pm 0.0050$ | $-0.6726 \pm 0.0094$ | $0.0000$ | $0.780 \pm 0.098$ | $0.153 \pm 0.062$ | $0.890 \pm 0.049$ |
| State (Ego) | AI-JEPA | $0.9994 \pm 0.0003$ | $0.9991 \pm 0.0004$ | $0.0000$ | $0.780 \pm 0.040$ | $0.152 \pm 0.033$ | $0.890 \pm 0.020$ |
| Pixel (Ego) | LeWorldModel | $0.0801 \pm 0.0637$ | $0.0000 \pm 0.0000$ | $0.7196$ | $0.000 \pm 0.000$ | $0.982 \pm 0.233$ | $0.020 \pm 0.024$ |
| Pixel (Ego) | AI-JEPA | $0.9999 \pm 0.0000$ | $0.9996 \pm 0.0000$ | $0.0000$ | $0.740 \pm 0.049$ | $0.181 \pm 0.059$ | $0.870 \pm 0.024$ |

---

## 4. Lean 4 Audit (`ContactJEPA`: 5 Modules, 33 Theorems, `0` `sorry`s, `0` Custom Axioms)

`lake build` passes cleanly (`0` errors, `0` warnings, `0` `sorry`s, `0` custom axioms). The previously unsound unconstrained global axiom `neumann_bc_violation_forces_higher_modes` in `NeumannWall.lean` was removed and replaced with a sound scoped `NeumannSpectralProblem` structure; `HelmholtzCurl.lean` gained formal `HasDerivAt` links, signed-$\varepsilon$ descent (`helmholtz_curl_strict_descent_nonzero`), and `two_mode_dirichlet_pos`; `KoszulRigidity.lean` and `StabilityFJM.lean` gained Parts A.1 and A.2; and `Extensions.lean` formalized Part A.3 (`second_order_affine_lifting`), Part B.1 (`skew_cayley_orthogonal_of_isUnit`), and Part B.2 (`stiefel_pullback`). All 33 theorems depend only on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).
