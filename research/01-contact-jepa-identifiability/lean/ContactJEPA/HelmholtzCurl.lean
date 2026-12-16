import Mathlib.Data.Real.Basic
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

namespace ContactJEPA

/-- Explicit polynomial stream function on the 2-particle contact triangle
    `Ω_△ = {(z₁, z₂) : -1 ≤ z₁ ≤ z₂ ≤ 1}`. -/
def psiTri (z1 z2 : ℝ) : ℝ :=
  (z1 + z2) * (z1 + 1) ^ 2 * (1 - z2) ^ 2 * (z2 - z1) ^ 2

def dpsi_dz1 (z1 z2 : ℝ) : ℝ :=
  let A := z1 + 1
  let B := 1 - z2
  let C := z2 - z1
  let S := z1 + z2
  A ^ 2 * B ^ 2 * C ^ 2 + S * (2 * A * B ^ 2 * C ^ 2 - 2 * A ^ 2 * B ^ 2 * C)

def dpsi_dz2 (z1 z2 : ℝ) : ℝ :=
  let A := z1 + 1
  let B := 1 - z2
  let C := z2 - z1
  let S := z1 + z2
  A ^ 2 * B ^ 2 * C ^ 2 + S * (-2 * A ^ 2 * B * C ^ 2 + 2 * A ^ 2 * B ^ 2 * C)

def v1Tri (z1 z2 : ℝ) : ℝ := dpsi_dz2 z1 z2
def v2Tri (z1 z2 : ℝ) : ℝ := -dpsi_dz1 z1 z2

def dv1_dz1 (z1 z2 : ℝ) : ℝ :=
  let A := z1 + 1
  let B := 1 - z2
  let C := z2 - z1
  let S := z1 + z2
  (2 * A * B ^ 2 * C ^ 2 - 2 * A ^ 2 * B ^ 2 * C) +
  (-2 * A ^ 2 * B * C ^ 2 + 2 * A ^ 2 * B ^ 2 * C) +
  S * (-4 * A * B * C ^ 2 + 4 * A ^ 2 * B * C + 4 * A * B ^ 2 * C - 2 * A ^ 2 * B ^ 2)

def dv2_dz2 (z1 z2 : ℝ) : ℝ :=
  let A := z1 + 1
  let B := 1 - z2
  let C := z2 - z1
  let S := z1 + z2
  (-1 : ℝ) * (((-2 * A ^ 2 * B * C ^ 2 + 2 * A ^ 2 * B ^ 2 * C) +
     (2 * A * B ^ 2 * C ^ 2 - 2 * A ^ 2 * B ^ 2 * C) +
     S * (-4 * A * B * C ^ 2 + 4 * A ^ 2 * B * C + 4 * A * B ^ 2 * C - 2 * A ^ 2 * B ^ 2)))

/-- Formal calculus derivative link: `∂₁ psiTri = dpsi_dz1`. -/
theorem psiTri_hasDerivAt_z1 (z1 z2 : ℝ) :
    HasDerivAt (fun x => psiTri x z2) (dpsi_dz1 z1 z2) z1 := by
  unfold psiTri dpsi_dz1
  have hS : HasDerivAt (fun x : ℝ => x + z2) 1 z1 :=
    (hasDerivAt_id z1).add_const z2
  have hA : HasDerivAt (fun x : ℝ => (x + 1) ^ 2) (2 * (z1 + 1) ^ (2 - 1) * 1) z1 :=
    ((hasDerivAt_id z1).add_const 1).pow 2
  have hB : HasDerivAt (fun _ : ℝ => (1 - z2) ^ 2) 0 z1 :=
    hasDerivAt_const z1 ((1 - z2) ^ 2)
  have hC : HasDerivAt (fun x : ℝ => (z2 - x) ^ 2) (2 * (z2 - z1) ^ (2 - 1) * (-1)) z1 := by
    have hsub : HasDerivAt (fun x : ℝ => z2 - x) (0 - 1) z1 :=
      (hasDerivAt_const z1 z2).sub (hasDerivAt_id z1)
    convert hsub.pow 2 using 1
    ring
  have h12 := hS.mul hA
  have h123 := h12.mul hB
  have h1234 := h123.mul hC
  convert h1234 using 1
  simp only [Pi.mul_apply]
  ring

/-- Formal calculus derivative link: `∂₂ psiTri = dpsi_dz2`. -/
theorem psiTri_hasDerivAt_z2 (z1 z2 : ℝ) :
    HasDerivAt (fun y => psiTri z1 y) (dpsi_dz2 z1 z2) z2 := by
  unfold psiTri dpsi_dz2
  have hS : HasDerivAt (fun y : ℝ => z1 + y) 1 z2 := by
    convert (hasDerivAt_const z2 z1).add (hasDerivAt_id z2) using 1
    ring
  have hA : HasDerivAt (fun _ : ℝ => (z1 + 1) ^ 2) 0 z2 :=
    hasDerivAt_const z2 ((z1 + 1) ^ 2)
  have hB : HasDerivAt (fun y : ℝ => (1 - y) ^ 2) (2 * (1 - z2) ^ (2 - 1) * (-1)) z2 := by
    have hsub : HasDerivAt (fun y : ℝ => 1 - y) (0 - 1) z2 :=
      (hasDerivAt_const z2 1).sub (hasDerivAt_id z2)
    convert hsub.pow 2 using 1
    ring
  have hC : HasDerivAt (fun y : ℝ => (y - z1) ^ 2) (2 * (z2 - z1) ^ (2 - 1) * 1) z2 :=
    ((hasDerivAt_id z2).sub_const z1).pow 2
  have h12 := hS.mul hA
  have h123 := h12.mul hB
  have h1234 := h123.mul hC
  convert h1234 using 1
  simp only [Pi.mul_apply]
  ring

/-- Formal calculus derivative link: `∂₁ v1Tri = dv1_dz1`. -/
theorem v1Tri_hasDerivAt_z1 (z1 z2 : ℝ) :
    HasDerivAt (fun x => v1Tri x z2) (dv1_dz1 z1 z2) z1 := by
  unfold v1Tri dpsi_dz2 dv1_dz1
  have hA1 : HasDerivAt (fun x : ℝ => x + 1) 1 z1 :=
    (hasDerivAt_id z1).add_const 1
  have hA2 : HasDerivAt (fun x : ℝ => (x + 1) ^ 2) (2 * (z1 + 1)) z1 := by
    convert hA1.pow 2 using 1
    ring
  have hB1 : HasDerivAt (fun _ : ℝ => (1 - z2)) 0 z1 := hasDerivAt_const z1 (1 - z2)
  have hB2 : HasDerivAt (fun _ : ℝ => (1 - z2) ^ 2) 0 z1 := hasDerivAt_const z1 ((1 - z2) ^ 2)
  have hC1 : HasDerivAt (fun x : ℝ => z2 - x) (-1) z1 := by
    convert (hasDerivAt_const z1 z2).sub (hasDerivAt_id z1) using 1
    ring
  have hC2 : HasDerivAt (fun x : ℝ => (z2 - x) ^ 2) (-2 * (z2 - z1)) z1 := by
    convert hC1.pow 2 using 1
    ring
  have hS : HasDerivAt (fun x : ℝ => x + z2) 1 z1 := (hasDerivAt_id z1).add_const z2
  have hterm1 := (hA2.mul hB2).mul hC2
  have hinner1 := ((hA2.const_mul (-2)).mul hB1).mul hC2
  have hinner2 := ((hA2.const_mul 2).mul hB2).mul hC1
  have hterm2 := hS.mul (hinner1.add hinner2)
  convert hterm1.add hterm2 using 1
  simp only [Pi.mul_apply, Pi.add_apply]
  ring

/-- Formal calculus derivative link: `∂₂ v2Tri = dv2_dz2`. -/
theorem v2Tri_hasDerivAt_z2 (z1 z2 : ℝ) :
    HasDerivAt (fun y => v2Tri z1 y) (dv2_dz2 z1 z2) z2 := by
  unfold v2Tri dpsi_dz1 dv2_dz2
  have hA1 : HasDerivAt (fun _ : ℝ => z1 + 1) 0 z2 := hasDerivAt_const z2 (z1 + 1)
  have hA2 : HasDerivAt (fun _ : ℝ => (z1 + 1) ^ 2) 0 z2 := hasDerivAt_const z2 ((z1 + 1) ^ 2)
  have hB1 : HasDerivAt (fun y : ℝ => 1 - y) (-1) z2 := by
    convert (hasDerivAt_const z2 1).sub (hasDerivAt_id z2) using 1
    ring
  have hB2 : HasDerivAt (fun y : ℝ => (1 - y) ^ 2) (-2 * (1 - z2)) z2 := by
    convert hB1.pow 2 using 1
    ring
  have hC1 : HasDerivAt (fun y : ℝ => y - z1) 1 z2 := (hasDerivAt_id z2).sub_const z1
  have hC2 : HasDerivAt (fun y : ℝ => (y - z1) ^ 2) (2 * (z2 - z1)) z2 := by
    convert hC1.pow 2 using 1
    ring
  have hS : HasDerivAt (fun y : ℝ => z1 + y) 1 z2 := by
    convert (hasDerivAt_const z2 z1).add (hasDerivAt_id z2) using 1
    ring
  have hterm1 := (hA2.mul hB2).mul hC2
  have hinner1 := ((hA1.const_mul 2).mul hB2).mul hC2
  have hinner2 := ((hA2.const_mul 2).mul hB2).mul hC1
  have hterm2 := hS.mul (hinner1.sub hinner2)
  convert (hterm1.add hterm2).neg using 1
  simp only [Pi.mul_apply, Pi.sub_apply]
  ring

/-- Exact divergence-free identity: `∇ · v = ∂₁ v₁ + ∂₂ v₂ = 0` identically on `ℝ²`. -/
theorem vTri_div_free (z1 z2 : ℝ) : dv1_dz1 z1 z2 + dv2_dz2 z1 z2 = 0 := by
  unfold dv1_dz1 dv2_dz2
  ring

/-- Genuine calculus divergence-free theorem linking `v1Tri` and `v2Tri` via `HasDerivAt`. -/
theorem vTri_div_free_hasDerivAt (z1 z2 : ℝ) :
    ∃ dv1 dv2 : ℝ,
      HasDerivAt (fun x => v1Tri x z2) dv1 z1 ∧
      HasDerivAt (fun y => v2Tri z1 y) dv2 z2 ∧
      dv1 + dv2 = 0 :=
  ⟨dv1_dz1 z1 z2, dv2_dz2 z1 z2, v1Tri_hasDerivAt_z1 z1 z2, v2Tri_hasDerivAt_z2 z1 z2,
    vTri_div_free z1 z2⟩

theorem vTri_zero_left_wall (z2 : ℝ) : v1Tri (-1) z2 = 0 ∧ v2Tri (-1) z2 = 0 := by
  unfold v1Tri v2Tri dpsi_dz1 dpsi_dz2
  constructor <;> ring

theorem vTri_zero_right_wall (z1 : ℝ) : v1Tri z1 1 = 0 ∧ v2Tri z1 1 = 0 := by
  unfold v1Tri v2Tri dpsi_dz1 dpsi_dz2
  constructor <;> ring

theorem vTri_zero_contact_wall (z : ℝ) : v1Tri z z = 0 ∧ v2Tri z z = 0 := by
  unfold v1Tri v2Tri dpsi_dz1 dpsi_dz2
  constructor <;> ring

/-- First-Variation Strict Descent Lemma (Theorem 2, Part 1, positive first variation). -/
theorem helmholtz_curl_strict_descent
    (J0 norm2 I M : ℝ) (hI : 0 < I) (hM : 0 ≤ M)
    (J : ℝ → ℝ)
    (hTaylor : ∀ eps : ℝ, |J eps - (J0 + eps * I)| ≤ M * eps ^ 2) :
    ∃ eps : ℝ, 0 < eps ∧
      2 * (norm2 - J eps) < 2 * (norm2 - J0) := by
  let eps := I / (2 * (M + 1))
  have hden : 0 < 2 * (M + 1) := by linarith
  have heps : 0 < eps := div_pos hI hden
  refine ⟨eps, heps, ?_⟩
  have hbound := hTaylor eps
  have hlow : J0 + eps * I - M * eps ^ 2 ≤ J eps := by
    have := (abs_le.mp hbound).1
    linarith
  have hMeps : M * eps < I / 2 := by
    dsimp only [eps]
    have hM1 : M + 1 ≠ 0 := by linarith
    have h1 : M * (I / (2 * (M + 1))) = (M / (M + 1)) * (I / 2) := by
      field_simp [hM1]
    rw [h1]
    have hfrac : M / (M + 1) < 1 := (div_lt_one (by linarith)).mpr (by linarith)
    nlinarith
  have hquad : M * eps ^ 2 < eps * I := by
    have : M * eps ^ 2 = eps * (M * eps) := by ring
    rw [this]
    nlinarith
  linarith

/-- Generalized First-Variation Strict Descent Lemma for arbitrary nonzero first variation
    `I ≠ 0`, choosing the perturbation sign `sgn(ε) = sgn(I)`. -/
theorem helmholtz_curl_strict_descent_nonzero
    (J0 norm2 I M : ℝ) (hI : I ≠ 0) (hM : 0 ≤ M)
    (J : ℝ → ℝ)
    (hTaylor : ∀ eps : ℝ, |J eps - (J0 + eps * I)| ≤ M * eps ^ 2) :
    ∃ eps : ℝ, eps ≠ 0 ∧
      2 * (norm2 - J eps) < 2 * (norm2 - J0) := by
  let sgn : ℝ := if 0 < I then 1 else -1
  let eps : ℝ := sgn * |I| / (2 * (M + 1))
  have hI_abs : 0 < |I| := abs_pos.mpr hI
  have hsgn_mul : sgn * I = |I| := by
    by_cases hpos : 0 < I
    · simp [sgn, hpos, abs_of_pos hpos]
    · have hneg : I < 0 := lt_of_le_of_ne (le_of_not_gt hpos) hI
      simp [sgn, hpos, abs_of_neg hneg]
  have hsgn_sq : sgn ^ 2 = 1 := by
    by_cases hpos : 0 < I <;> simp [sgn, hpos]
  have hden : 0 < 2 * (M + 1) := by linarith
  have heps_ne : eps ≠ 0 := by
    dsimp only [eps]
    apply div_ne_zero
    · apply mul_ne_zero
      · by_cases hpos : 0 < I <;> simp [sgn, hpos]
      · exact ne_of_gt hI_abs
    · exact ne_of_gt hden
  refine ⟨eps, heps_ne, ?_⟩
  have hbound := hTaylor eps
  have hlow : J0 + eps * I - M * eps ^ 2 ≤ J eps := by
    have := (abs_le.mp hbound).1
    linarith
  have hepsI : eps * I = |I| ^ 2 / (2 * (M + 1)) := by
    dsimp only [eps]
    calc
      sgn * |I| / (2 * (M + 1)) * I = (|I| * (sgn * I)) / (2 * (M + 1)) := by ring
      _ = |I| ^ 2 / (2 * (M + 1)) := by rw [hsgn_mul]; ring
  have hepsSq : eps ^ 2 = |I| ^ 2 / (2 * (M + 1)) ^ 2 := by
    dsimp only [eps]
    rw [div_pow, mul_pow, hsgn_sq, one_mul]
  have hquad : M * eps ^ 2 < eps * I := by
    rw [hepsSq, hepsI]
    have hM1_pos : 0 < M + 1 := by linarith
    have hnum_pos : 0 < |I| ^ 2 := sq_pos_of_pos hI_abs
    have hlt_den : M / (2 * (M + 1)) < 1 := by
      rw [div_lt_one hden]
      linarith
    calc
      M * (|I| ^ 2 / (2 * (M + 1)) ^ 2)
          = (M / (2 * (M + 1))) * (|I| ^ 2 / (2 * (M + 1))) := by
            field_simp [ne_of_gt hM1_pos]
      _ < 1 * (|I| ^ 2 / (2 * (M + 1))) := by
          apply mul_lt_mul_of_pos_right hlt_den
          exact div_pos hnum_pos hden
      _ = |I| ^ 2 / (2 * (M + 1)) := by ring
  linarith

/-- Non-cancellation of the exact two-term Dirichlet series for the `k = 2` Neumann mode
    of the left-wall curl `C(-1, ·)` for every lag `t > 0`. -/
theorem two_mode_dirichlet_pos :
    ∀ t : ℝ, 0 < t →
      0 < (Real.sqrt 2 / Real.pi ^ 2) * Real.exp (-Real.pi ^ 2 * t) *
        (1 - Real.exp (-Real.pi ^ 2 * t)) := by
  intro t ht
  have hpi_sq : 0 < Real.pi ^ 2 := sq_pos_of_pos Real.pi_pos
  have hcoeff : 0 < Real.sqrt 2 / Real.pi ^ 2 :=
    div_pos (Real.sqrt_pos.mpr (by norm_num)) hpi_sq
  have hexp_pos : 0 < Real.exp (-Real.pi ^ 2 * t) :=
    Real.exp_pos (-Real.pi ^ 2 * t)
  have harg_neg : -Real.pi ^ 2 * t < 0 := by nlinarith
  have hexp_lt_one : Real.exp (-Real.pi ^ 2 * t) < 1 :=
    Real.exp_lt_one_iff.mpr harg_neg
  have hrem_pos : 0 < 1 - Real.exp (-Real.pi ^ 2 * t) := by linarith
  exact mul_pos (mul_pos hcoeff hexp_pos) hrem_pos

end ContactJEPA