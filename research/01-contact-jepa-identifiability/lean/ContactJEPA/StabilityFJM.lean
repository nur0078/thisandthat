import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

namespace ContactJEPA

/-- Exact centered-excitation decoupling identity in any real inner product space. -/
theorem centered_excitation_decoupling
    {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (s : Finset ι) (p : ι → ℝ) (u : E) (v : ι → E)
    (hp_sum : ∑ i ∈ s, p i = 1)
    (hv_zero : ∑ i ∈ s, p i • v i = 0) :
    ∑ i ∈ s, p i * ‖u + v i‖ ^ 2 = ‖u‖ ^ 2 + ∑ i ∈ s, p i * ‖v i‖ ^ 2 := by
  have hexpand : ∀ i ∈ s,
      p i * ‖u + v i‖ ^ 2 =
        p i * ‖u‖ ^ 2 + 2 * @inner ℝ E _ u (p i • v i) + p i * ‖v i‖ ^ 2 := by
    intro i _
    rw [norm_add_sq_real, real_inner_smul_right]
    ring
  rw [Finset.sum_congr rfl hexpand, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have h1 : ∑ i ∈ s, p i * ‖u‖ ^ 2 = ‖u‖ ^ 2 := by
    rw [← Finset.sum_mul, hp_sum, one_mul]
  have hcross : ∑ i ∈ s, (2 : ℝ) * @inner ℝ E _ u (p i • v i) = 0 := by
    rw [← Finset.mul_sum, ← inner_sum, hv_zero, inner_zero_right, mul_zero]
  rw [h1, hcross, add_zero]

/-- Corollary: Drift error cannot mask action-sensitivity error. -/
theorem action_error_le_total_pred_error
    {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (s : Finset ι) (p : ι → ℝ) (u : E) (v : ι → E)
    (hp_sum : ∑ i ∈ s, p i = 1)
    (hv_zero : ∑ i ∈ s, p i • v i = 0) :
    ∑ i ∈ s, p i * ‖v i‖ ^ 2 ≤ ∑ i ∈ s, p i * ‖u + v i‖ ^ 2 := by
  rw [centered_excitation_decoupling s p u v hp_sum hv_zero]
  linarith [sq_nonneg ‖u‖]

/-- Part A.2: Nonzero-mean action excitation decoupling.
    With arbitrary conditional mean `mu` absorbed into `u + Δ mu` and centered
    excitation `a i - mu`, orthogonal decoupling holds verbatim. -/
theorem nonzero_mean_excitation_decoupling
    {F E ι : Type*} [AddCommGroup F] [Module ℝ F]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (s : Finset ι) (p : ι → ℝ) (u : E) (Δ : F →ₗ[ℝ] E) (a : ι → F) (mu : F)
    (hp_sum : ∑ i ∈ s, p i = 1)
    (ha_mean : ∑ i ∈ s, p i • (a i - mu) = 0) :
    (∑ i ∈ s, p i * ‖u + Δ (a i)‖ ^ 2 =
      ‖u + Δ mu‖ ^ 2 + ∑ i ∈ s, p i * ‖Δ (a i - mu)‖ ^ 2) ∧
    (∑ i ∈ s, p i * ‖Δ (a i - mu)‖ ^ 2 ≤
      ∑ i ∈ s, p i * ‖u + Δ (a i)‖ ^ 2) := by
  have hv_zero : ∑ i ∈ s, p i • Δ (a i - mu) = 0 := by
    calc
      ∑ i ∈ s, p i • Δ (a i - mu)
        = ∑ i ∈ s, Δ (p i • (a i - mu)) := by
            refine Finset.sum_congr rfl ?_
            intro i _
            rw [map_smul]
      _ = Δ (∑ i ∈ s, p i • (a i - mu)) := (map_sum Δ _ s).symm
      _ = Δ 0 := by rw [ha_mean]
      _ = 0 := map_zero Δ
  have hrewrite :
      ∀ i ∈ s, p i * ‖u + Δ (a i)‖ ^ 2 = p i * ‖(u + Δ mu) + Δ (a i - mu)‖ ^ 2 := by
    intro i _
    have hvec : u + Δ (a i) = (u + Δ mu) + Δ (a i - mu) := by
      rw [map_sub]
      abel
    rw [hvec]
  have hsum_eq :
      ∑ i ∈ s, p i * ‖u + Δ (a i)‖ ^ 2 =
        ∑ i ∈ s, p i * ‖(u + Δ mu) + Δ (a i - mu)‖ ^ 2 :=
    Finset.sum_congr rfl hrewrite
  rw [hsum_eq]
  have hdec := centered_excitation_decoupling s p (u + Δ mu) (fun i => Δ (a i - mu)) hp_sum hv_zero
  refine ⟨hdec, ?_⟩
  rw [hdec]
  linarith [sq_nonneg ‖u + Δ mu‖]

/-- Theorem 4: Full Finite-δ Geometric Rigidity Stability Chain. -/
theorem finite_step_fjm_stability
    (sigmaMin epsIsoSq predErr tayErr gradErr mapErr C_FJM C_PW : ℝ)
    (hSig : 0 < sigmaMin)
    (hFJM : 0 < C_FJM)
    (hPW : 0 < C_PW)
    (hExcite : (1 / 2) * sigmaMin ^ 2 * epsIsoSq - tayErr ≤ predErr)
    (hRigidity : gradErr ≤ C_FJM * epsIsoSq)
    (hPoincare : mapErr ≤ C_PW * gradErr) :
    mapErr ≤ (2 * C_PW * C_FJM / sigmaMin ^ 2) * (predErr + tayErr) := by
  have hSigSq : 0 < sigmaMin ^ 2 := sq_pos_of_pos hSig
  have hIso : epsIsoSq ≤ (2 / sigmaMin ^ 2) * (predErr + tayErr) := by
    have h1 : sigmaMin ^ 2 * epsIsoSq ≤ 2 * (predErr + tayErr) := by linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (le_of_lt (inv_pos.mpr hSigSq))
    have hlhs : (sigmaMin ^ 2)⁻¹ * (sigmaMin ^ 2 * epsIsoSq) = epsIsoSq := by
      field_simp [ne_of_gt hSigSq]
    have hrhs : (sigmaMin ^ 2)⁻¹ * (2 * (predErr + tayErr)) =
        (2 / sigmaMin ^ 2) * (predErr + tayErr) := by
      field_simp [ne_of_gt hSigSq]
    linarith
  have hGrad : gradErr ≤ (2 * C_FJM / sigmaMin ^ 2) * (predErr + tayErr) := by
    have h1 := mul_le_mul_of_nonneg_left hIso (le_of_lt hFJM)
    have hrhs : C_FJM * ((2 / sigmaMin ^ 2) * (predErr + tayErr)) =
        (2 * C_FJM / sigmaMin ^ 2) * (predErr + tayErr) := by ring
    linarith
  have hMap : mapErr ≤ C_PW * ((2 * C_FJM / sigmaMin ^ 2) * (predErr + tayErr)) :=
    le_trans hPoincare (mul_le_mul_of_nonneg_left hGrad (le_of_lt hPW))
  have hrhs2 : C_PW * ((2 * C_FJM / sigmaMin ^ 2) * (predErr + tayErr)) =
      (2 * C_PW * C_FJM / sigmaMin ^ 2) * (predErr + tayErr) := by ring
  linarith

end ContactJEPA