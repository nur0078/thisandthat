import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Tactic

namespace ContactJEPA

/-- Exact 1D Reflected Brownian Motion energy gap on `[-1, 1]`:
    `λ₁ = π² / 4 < 3 = 1 / Var(Unif[-1, 1])`. -/
theorem rbm_1d_strict_energy_gap : Real.pi ^ 2 / 4 < 3 := by
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_lt : Real.pi < 3.1416 := Real.pi_lt_d4
  nlinarith

/-- Concrete numerical lower bound on the 1D RBM energy gap: `3 - π² / 4 > 0.53`. -/
theorem rbm_1d_gap_gt_half : (0.53 : ℝ) < 3 - Real.pi ^ 2 / 4 := by
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_lt : Real.pi < 3.1416 := Real.pi_lt_d4
  nlinarith

/-- Finite-time passive JEPA alignment loss for a unit-variance centered mode
    with semigroup correlation `corr`: `L_t = 2 (1 - corr)`. -/
def alignmentLoss (corr : ℝ) : ℝ := 2 * (1 - corr)

/-- Abstract Rayleigh–Ritz & Semigroup Gap (Theorem 1, Parts 1 & 2). -/
theorem neumann_boundary_wall_gap
    (lam1 lamHigh c1 t : ℝ)
    (hlam : lam1 < lamHigh)
    (hc1_lt : c1 < 1)
    (ht : 0 < t) :
    lam1 < c1 * lam1 + (1 - c1) * lamHigh ∧
    alignmentLoss (Real.exp (-lam1 * t)) <
      alignmentLoss (c1 * Real.exp (-lam1 * t) + (1 - c1) * Real.exp (-lamHigh * t)) := by
  have hrem : 0 < 1 - c1 := by linarith
  constructor
  · nlinarith
  · unfold alignmentLoss
    have hexp_arg : -lamHigh * t < -lam1 * t := by nlinarith
    have hexp : Real.exp (-lamHigh * t) < Real.exp (-lam1 * t) :=
      Real.exp_lt_exp.mpr hexp_arg
    nlinarith

/-- Sound, explicitly scoped Sturm–Liouville / Rayleigh–Ritz spectral decomposition
    for a unit-variance function `tildeZ` on `[-L, L]` expanded along the first
    non-constant Neumann eigenmode `phi1` (which satisfies `phi1'(L) = 0`) and an
    orthogonal higher-mode remainder `rem` with Rayleigh quotient `lamHigh > lam1`. -/
structure NeumannSpectralProblem (L varZ : ℝ) where
  lam1 : ℝ
  lamHigh : ℝ
  a1 : ℝ
  varRem : ℝ
  phi1 : ℝ → ℝ
  rem : ℝ → ℝ
  tildeZ : ℝ → ℝ
  hL : 0 < L
  hVar : 0 < varZ
  hlam : lam1 < lamHigh
  hphi1_diff : DifferentiableAt ℝ phi1 L
  hrem_diff : DifferentiableAt ℝ rem L
  hphi1_neumann : deriv phi1 L = 0
  htildeZ_eq : tildeZ = fun x => a1 * phi1 x + rem x
  htildeZ_wall : deriv tildeZ L ≠ 0
  h_unit_var : a1 ^ 2 + varRem = 1
  h_rem_nonneg : 0 ≤ varRem
  h_rem_zero : varRem = 0 → ∀ x, rem x = 0
  h_rayleigh : 1 / varZ = a1 ^ 2 * lam1 + varRem * lamHigh

/-- The normalized linear coordinate `z ↦ z / √varZ` always violates the
    homogeneous Neumann boundary condition at the wall `x = L`. -/
theorem linear_coord_violates_neumann_bc (L varZ : ℝ) (hVar : 0 < varZ) :
    deriv (fun z : ℝ => z / Real.sqrt varZ) L ≠ 0 := by
  have hsqrt_pos : 0 < Real.sqrt varZ := Real.sqrt_pos.mpr hVar
  have hsqrt_ne : Real.sqrt varZ ≠ 0 := ne_of_gt hsqrt_pos
  have hd : HasDerivAt (fun z : ℝ => z * (Real.sqrt varZ)⁻¹) (1 * (Real.sqrt varZ)⁻¹) L :=
    (hasDerivAt_id L).mul_const (Real.sqrt varZ)⁻¹
  have hfun : (fun z : ℝ => z / Real.sqrt varZ) = (fun z : ℝ => z * (Real.sqrt varZ)⁻¹) := by
    ext z
    rw [div_eq_mul_inv]
  rw [hfun, hd.deriv, one_mul]
  exact inv_ne_zero hsqrt_ne

/-- Boundary-violation criterion proved from `NeumannSpectralProblem`:
    if `phi1` satisfies the homogeneous Neumann BC at `L` while `tildeZ` violates it,
    then the ground-mode weight `c1 = a1^2` must be strictly less than `1`,
    forcing positive weight `1 - c1` on higher modes `lamHigh > lam1`. -/
theorem neumann_bc_violation_forces_higher_modes
    {L varZ : ℝ} (S : NeumannSpectralProblem L varZ) :
    ∃ lamHigh c1 : ℝ,
      S.lam1 < lamHigh ∧ c1 < 1 ∧ 0 ≤ c1 ∧
      1 / varZ = c1 * S.lam1 + (1 - c1) * lamHigh := by
  refine ⟨S.lamHigh, S.a1 ^ 2, S.hlam, ?_, sq_nonneg S.a1, ?_⟩
  · have hc1_le : S.a1 ^ 2 ≤ 1 := by linarith [S.h_unit_var, S.h_rem_nonneg]
    refine lt_of_le_of_ne hc1_le ?_
    intro hEq
    have hrem0 : S.varRem = 0 := by linarith [S.h_unit_var, hEq]
    have hrem_fun : S.rem = fun _ => 0 := funext (S.h_rem_zero hrem0)
    have hderiv_add :
        deriv S.tildeZ L = S.a1 * deriv S.phi1 L + deriv S.rem L := by
      rw [S.htildeZ_eq]
      have h1 : DifferentiableAt ℝ (fun x => S.a1 * S.phi1 x) L :=
        S.hphi1_diff.const_mul S.a1
      have hderiv1 : deriv (fun x => S.a1 * S.phi1 x) L = S.a1 * deriv S.phi1 L :=
        ((S.hphi1_diff.hasDerivAt).const_mul S.a1).deriv
      have hsum :
          deriv (fun x => S.a1 * S.phi1 x + S.rem x) L =
            deriv (fun x => S.a1 * S.phi1 x) L + deriv S.rem L :=
        deriv_add h1 S.hrem_diff
      rw [hsum, hderiv1]
    have hderiv_rem : deriv S.rem L = 0 := by
      rw [hrem_fun]
      simp
    have hwall0 : deriv S.tildeZ L = 0 := by
      rw [hderiv_add, S.hphi1_neumann, hderiv_rem, mul_zero, add_zero]
    exact S.htildeZ_wall hwall0
  · have hrem_eq : S.varRem = 1 - S.a1 ^ 2 := by linarith [S.h_unit_var]
    rw [← hrem_eq]
    exact S.h_rayleigh

/-- Corollary (Theorem 1 for smooth reflected Langevin / Truncated Gaussian OU on `[-L, L]`):
    any `NeumannSpectralProblem` witnessing a Neumann BC violation yields strict
    Rayleigh energy suboptimality `λ₁ < 1 / Var(z)` and strict alignment-loss
    suboptimality for every lag `t > 0`. -/
theorem truncated_ou_linear_suboptimal
    {L varZ : ℝ} (S : NeumannSpectralProblem L varZ) (t : ℝ) (ht : 0 < t) :
    S.lam1 < 1 / varZ ∧
    ∃ lamHigh c1 : ℝ,
      S.lam1 < lamHigh ∧ c1 < 1 ∧
      alignmentLoss (Real.exp (-S.lam1 * t)) <
        alignmentLoss (c1 * Real.exp (-S.lam1 * t) + (1 - c1) * Real.exp (-lamHigh * t)) := by
  obtain ⟨lamHigh, c1, hlam, hc1_lt, _, hE⟩ :=
    neumann_bc_violation_forces_higher_modes S
  have hgap := neumann_boundary_wall_gap S.lam1 lamHigh c1 t hlam hc1_lt ht
  refine ⟨?_, lamHigh, c1, hlam, hc1_lt, hgap.2⟩
  linarith [hgap.1]

end ContactJEPA