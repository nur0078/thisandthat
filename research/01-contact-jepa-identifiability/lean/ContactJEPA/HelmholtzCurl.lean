
import Mathlib.Data.Real.Basic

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

  -(((-2 * A ^ 2 * B * C ^ 2 + 2 * A ^ 2 * B ^ 2 * C) +

     (2 * A * B ^ 2 * C ^ 2 - 2 * A ^ 2 * B ^ 2 * C) +

     S * (-4 * A * B * C ^ 2 + 4 * A ^ 2 * B * C + 4 * A * B ^ 2 * C - 2 * A ^ 2 * B ^ 2)))



/-- Exact divergence-free identity: `∇ · v = ∂₁ v₁ + ∂₂ v₂ = 0` identically on `ℝ²`. -/

theorem vTri_div_free (z1 z2 : ℝ) : dv1_dz1 z1 z2 + dv2_dz2 z1 z2 = 0 := by

  unfold dv1_dz1 dv2_dz2

  ring



theorem vTri_zero_left_wall (z2 : ℝ) : v1Tri (-1) z2 = 0 ∧ v2Tri (-1) z2 = 0 := by

  unfold v1Tri v2Tri dpsi_dz1 dpsi_dz2

  constructor <;> ring



theorem vTri_zero_right_wall (z1 : ℝ) : v1Tri z1 1 = 0 ∧ v2Tri z1 1 = 0 := by

  unfold v1Tri v2Tri dpsi_dz1 dpsi_dz2

  constructor <;> ring



theorem vTri_zero_contact_wall (z : ℝ) : v1Tri z z = 0 ∧ v2Tri z z = 0 := by

  unfold v1Tri v2Tri dpsi_dz1 dpsi_dz2

  constructor <;> ring



/-- First-Variation Strict Descent Lemma (Theorem 2, Part 1). -/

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

    have h1 : M * (I / (2 * (M + 1))) = (M / (M + 1)) * (I / 2) := by ring

    rw [h1]

    have hfrac : M / (M + 1) < 1 := (div_lt_one (by linarith)).mpr (by linarith)

    nlinarith

  have hquad : M * eps ^ 2 < eps * I := by

    have : M * eps ^ 2 = eps * (M * eps) := by ring

    rw [this]

    nlinarith

  linarith



end ContactJEPA
