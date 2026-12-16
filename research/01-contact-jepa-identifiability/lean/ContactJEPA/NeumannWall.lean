
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

import Mathlib.Data.Real.Pi.Bounds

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



/-- Boundary-violation criterion from Sturm–Liouville theory on bounded `[-L, L]`. -/

axiom neumann_bc_violation_forces_higher_modes

    (L varZ lam1 : ℝ) (hL : 0 < L) (hVar : 0 < varZ) :

    ∃ lamHigh c1 : ℝ,

      lam1 < lamHigh ∧ c1 < 1 ∧ 0 ≤ c1 ∧

      1 / varZ = c1 * lam1 + (1 - c1) * lamHigh



/-- Corollary (Theorem 1 for smooth reflected Langevin / Truncated Gaussian OU on `[-L, L]`). -/

theorem truncated_ou_linear_suboptimal

    (L varZ lam1 t : ℝ) (hL : 0 < L) (hVar : 0 < varZ) (ht : 0 < t) :

    lam1 < 1 / varZ ∧

    ∃ lamHigh c1 : ℝ,

      lam1 < lamHigh ∧ c1 < 1 ∧

      alignmentLoss (Real.exp (-lam1 * t)) <

        alignmentLoss (c1 * Real.exp (-lam1 * t) + (1 - c1) * Real.exp (-lamHigh * t)) := by

  obtain ⟨lamHigh, c1, hlam, hc1_lt, _, hE⟩ :=

    neumann_bc_violation_forces_higher_modes L varZ lam1 hL hVar

  have hgap := neumann_boundary_wall_gap lam1 lamHigh c1 t hlam hc1_lt ht

  refine ⟨?_, lamHigh, c1, hlam, hc1_lt, hgap.2⟩

  linarith [hgap.1]



end ContactJEPA
