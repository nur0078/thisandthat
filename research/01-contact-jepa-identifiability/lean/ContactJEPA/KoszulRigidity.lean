import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic

namespace ContactJEPA

/-- Step 1: Deterministic next-step equality kills dependence on independent nuisance `u'`. -/
theorem nuisance_invariance {Z U Y : Type*}
    (h : Z → U → Y) (rhs : Z → Y)
    (h_det : ∀ z u', h z u' = rhs z) :
    ∀ z u₁ u₂, h z u₁ = h z u₂ := by
  intro z u₁ u₂
  rw [h_det z u₁, h_det z u₂]

/-- Step 2: Pointwise orthogonal pullback identity (`J * R = B`, `R, B ∈ O(d)` ⇒ `Jᵀ J = I`). -/
theorem pullback_metric_isometry {d : ℕ}
    (J R B : Matrix (Fin d) (Fin d) ℝ)
    (hJR : J * R = B)
    (hB_orth : B.transpose * B = 1)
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
        rw [hB_orth]
    _ = R * R.transpose := by simp
    _ = 1 := hR_orth

/-- Step 3A: Algebraic 6-step Koszul vanishing identity. -/
theorem koszul_vanish {ι : Type*} (A : ι → ι → ι → ℝ)
    (h_sym : ∀ i j k, A i j k = A j i k)
    (h_anti : ∀ i j k, A i j k + A i k j = 0) :
    ∀ i j k, A i j k = 0 := by
  intro i j k
  have h1 := h_anti i j k
  have h2 := h_anti k i j
  have h3 := h_anti j k i
  have s1 := h_sym i j k
  have s2 := h_sym j k i
  have s3 := h_sym k i j
  linarith

/-- Step 3B: Pointwise Hessian vanishing for any local isometry. -/
theorem hessian_zero_of_local_isometry {d : ℕ}
    (e : OrthonormalBasis (Fin d) ℝ (EuclideanSpace ℝ (Fin d)))
    (h2 : Fin d → Fin d → EuclideanSpace ℝ (Fin d))
    (h_schwarz : ∀ i j, h2 i j = h2 j i)
    (h_metric : ∀ i j k,
      @inner ℝ _ _ (h2 i j) (e k) + @inner ℝ _ _ (h2 i k) (e j) = 0) :
    ∀ i j, h2 i j = 0 := by
  let A : Fin d → Fin d → Fin d → ℝ := fun i j k => @inner ℝ _ _ (h2 i j) (e k)
  have hA : ∀ i j k, A i j k = 0 :=
    koszul_vanish A
      (fun i j k => by simp [A, h_schwarz i j])
      (fun i j k => h_metric i j k)
  intro i j
  rw [← e.sum_repr' (h2 i j)]
  apply Finset.sum_eq_zero
  intro k _
  have hk : @inner ℝ _ _ (e k) (h2 i j) = 0 := by
    rw [real_inner_comm]
    exact hA i j k
  simp [hk]

/-- Classical connectedness lift on connected open `U ⊆ ℝᵈ`:
    a differentiable local isometry with vanishing Hessian on an open preconnected
    set `U` is the restriction of a global rigid isometry `z ↦ Q z + b`. -/
theorem connected_zero_hessian_affine {d : ℕ}
    (U : Set (EuclideanSpace ℝ (Fin d))) (hU_open : IsOpen U) (hU_conn : IsPreconnected U)
    (h : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (h_diff : DifferentiableOn ℝ h U)
    (h_df_diff : DifferentiableOn ℝ (fderiv ℝ h) U)
    (h_zero_hess : ∀ z ∈ U, fderiv ℝ (fderiv ℝ h) z = 0)
    (h_iso : ∀ z ∈ U,
      let J := Matrix.toEuclideanLin.symm (fderiv ℝ h z).toLinearMap
      J.transpose * J = 1) :
    ∃ (Q : Matrix (Fin d) (Fin d) ℝ) (b : EuclideanSpace ℝ (Fin d)),
      Q.transpose * Q = 1 ∧ ∀ z ∈ U, h z = Matrix.toEuclideanLin Q z + b := by
  by_cases hU_ne : U.Nonempty
  · obtain ⟨z₀, hz₀⟩ := hU_ne
    obtain ⟨L, hL⟩ :=
      hU_open.exists_is_const_of_fderiv_eq_zero hU_conn h_df_diff h_zero_hess
    let Q : Matrix (Fin d) (Fin d) ℝ := Matrix.toEuclideanLin.symm L.toLinearMap
    have hQ_orth : Q.transpose * Q = 1 := by
      have h0 := h_iso z₀ hz₀
      dsimp only at h0
      rw [hL z₀ hz₀] at h0
      exact h0
    have hL_eq : Set.EqOn (fderiv ℝ h) (fderiv ℝ (fun x => L x)) U := by
      intro z hz
      rw [hL z hz, L.fderiv]
    obtain ⟨b, hb⟩ :=
      hU_open.exists_eq_add_of_fderiv_eq hU_conn h_diff
        L.differentiable.differentiableOn hL_eq
    refine ⟨Q, b, hQ_orth, ?_⟩
    intro z hz
    have hLin : Matrix.toEuclideanLin Q = L.toLinearMap :=
      Matrix.toEuclideanLin.apply_symm_apply L.toLinearMap
    have hLz : Matrix.toEuclideanLin Q z = L z := by
      rw [hLin]
      rfl
    rw [hLz]
    exact hb hz
  · rw [Set.not_nonempty_iff_eq_empty] at hU_ne
    refine ⟨1, 0, by simp, ?_⟩
    intro z hz
    rw [hU_ne] at hz
    exact False.elim hz

end ContactJEPA