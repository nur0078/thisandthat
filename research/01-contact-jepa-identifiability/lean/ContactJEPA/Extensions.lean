import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic

namespace ContactJEPA

/-- Part A.3: Second-order affine velocity and acceleration lifting.
    For an affine encoder `h q = Q q + b`, both the first-difference velocity
    `(q1 - q0) / δ` and second-difference acceleration `(q2 - 2 q1 + q0) / δ²`
    transform cleanly by `Q` with zero Hessian / quadratic-curvature term. -/
theorem second_order_affine_lifting
    {V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]
    (Q : V →ₗ[ℝ] W) (b : W) (h : V → W)
    (hh : ∀ q, h q = Q q + b)
    (q0 q1 q2 : V) (δ : ℝ) :
    δ⁻¹ • (h q1 - h q0) = Q (δ⁻¹ • (q1 - q0)) ∧
    (δ ^ 2)⁻¹ • (h q2 - (2 : ℝ) • h q1 + h q0) =
      Q ((δ ^ 2)⁻¹ • (q2 - (2 : ℝ) • q1 + q0)) := by
  constructor
  · have hdiff1 : h q1 - h q0 = Q (q1 - q0) := by
      rw [hh q1, hh q0, map_sub]
      abel
    rw [hdiff1, map_smul]
  · have hdiff2 : h q2 - (2 : ℝ) • h q1 + h q0 = Q (q2 - (2 : ℝ) • q1 + q0) := by
      rw [hh q2, hh q1, hh q0, map_add, map_sub, map_smul, smul_add, two_smul, two_smul]
      abel
    rw [hdiff2, map_smul]

/-- Part B.1: Skew-symmetric Cayley transform produces an exact orthogonal matrix.
    If `Sᵀ = -S` and `(1 + S) * inv = 1`, then `B = (1 - S) * inv` satisfies `Bᵀ * B = 1`. -/
theorem skew_cayley_orthogonal {d : ℕ}
    (S inv : Matrix (Fin d) (Fin d) ℝ)
    (hS : S.transpose = -S)
    (hInv : (1 + S) * inv = 1) :
    let B := (1 - S) * inv
    B.transpose * B = 1 := by
  intro B
  have h1mS_T : (1 - S).transpose = 1 + S := by
    rw [Matrix.transpose_sub, Matrix.transpose_one, hS, sub_neg_eq_add]
  have h1pS_T : (1 + S).transpose = 1 - S := by
    rw [Matrix.transpose_add, Matrix.transpose_one, hS, ← sub_eq_add_neg]
  have hcomm : (1 + S) * (1 - S) = (1 - S) * (1 + S) := by
    calc
      (1 + S) * (1 - S) = 1 - S * S := by noncomm_ring
      _ = (1 - S) * (1 + S) := by noncomm_ring
  calc
    B.transpose * B
      = ((1 - S) * inv).transpose * ((1 - S) * inv) := rfl
    _ = inv.transpose * (1 - S).transpose * (1 - S) * inv := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = inv.transpose * ((1 + S) * (1 - S)) * inv := by
          rw [h1mS_T]
          simp only [Matrix.mul_assoc]
    _ = inv.transpose * ((1 - S) * (1 + S)) * inv := by
          rw [hcomm]
    _ = inv.transpose * ((1 + S).transpose * (1 + S)) * inv := by
          rw [h1pS_T]
    _ = ((1 + S) * inv).transpose * ((1 + S) * inv) := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = (1 : Matrix (Fin d) (Fin d) ℝ).transpose * 1 := by
          rw [hInv]
    _ = 1 := by simp

/-- Corollary of `skew_cayley_orthogonal` expressed via `IsUnit (1 + S)`. -/
theorem skew_cayley_orthogonal_of_isUnit {d : ℕ}
    (S : Matrix (Fin d) (Fin d) ℝ)
    (hS : S.transpose = -S)
    (hUnit : IsUnit (1 + S)) :
    let inv : Matrix (Fin d) (Fin d) ℝ := ↑(hUnit.unit⁻¹)
    let B := (1 - S) * inv
    B.transpose * B = 1 :=
  skew_cayley_orthogonal S (↑(hUnit.unit⁻¹)) hS hUnit.mul_val_inv

/-- Part B.2: Semi-orthogonal Stiefel pullback (`d_lat ≥ d_state`).
    For rectangular `B J : Matrix (Fin dLat) (Fin d) ℝ` with `Bᵀ * B = 1`,
    `J * R = B`, and `R * Rᵀ = 1`, the Jacobian pullback metric is still `Jᵀ * J = 1`. -/
theorem stiefel_pullback {dLat d : ℕ}
    (J B : Matrix (Fin dLat) (Fin d) ℝ)
    (R : Matrix (Fin d) (Fin d) ℝ)
    (hJR : J * R = B)
    (hB_stiefel : B.transpose * B = 1)
    (hR_orth : R * R.transpose = 1) :
    J.transpose * J = 1 := by
  calc
    J.transpose * J
      = 1 * (J.transpose * J) * 1 := by simp
    _ = (R * R.transpose) * (J.transpose * J) * (R * R.transpose) := by
        rw [hR_orth]
    _ = R * ((J * R).transpose * (J * R)) * R.transpose := by
        simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = R * (B.transpose * B) * R.transpose := by
        rw [hJR]
    _ = R * 1 * R.transpose := by
        rw [hB_stiefel]
    _ = R * R.transpose := by simp
    _ = 1 := hR_orth

end ContactJEPA
