module

public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Tactic

@[expose] public section

namespace SphericalCapBeamforming

open scoped BigOperators ComplexConjugate

/-!
# Geometry-Independent Spherical-Cap Acoustic Beamforming Ceilings (Core Theory)

Proves unconditionally in Lean 4.36.0 + Mathlib (standard axioms only):
1. `dual_kernel_df_ceiling`: Universal geometry-independent Directivity Factor upper bound
   over all finite `N`-sensor placements on any aperture `K` under a White-Noise Gain floor.
2. `matrix3_schur_bound`: Exact 3×3 Hermitian/symmetric Schur-complement lemma.
3. `ldlt_quadratic_nonneg`: Nonnegativity of `LDL^T` quadratic forms for `D ≥ 0`.
4. `matrix_lukacs_sound`: Soundness of 1D Matrix-Lukács `LDL^T` SOS certificates on `z ∈ [c0, 1]`.
5. `matrix_putinar_cap_sound`: Soundness of 2D Matrix-Putinar `LDL^T` SOS certificates on `S^2(θ_0)`.
6. `rayleigh_term_ratio_le`: Exact 5-line elementary rigid-sphere Rayleigh Hankel ratio bound.
-/

lemma norm_sum_mul_le_sqrt_mul_sqrt {ι : Type*} (s : Finset ι) (a b : ι → ℂ) :
    ‖∑ j ∈ s, a j * b j‖ ≤ Real.sqrt (∑ j ∈ s, ‖a j‖ ^ 2) * Real.sqrt (∑ j ∈ s, ‖b j‖ ^ 2) := by
  have h1 : ‖∑ j ∈ s, a j * b j‖ ≤ ∑ j ∈ s, ‖a j‖ * ‖b j‖ := by
    calc ‖∑ j ∈ s, a j * b j‖ ≤ ∑ j ∈ s, ‖a j * b j‖ := norm_sum_le s _
      _ = ∑ j ∈ s, ‖a j‖ * ‖b j‖ := by simp
  have h2 : (∑ j ∈ s, ‖a j‖ * ‖b j‖) ^ 2 ≤ (∑ j ∈ s, ‖a j‖ ^ 2) * (∑ j ∈ s, ‖b j‖ ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq s (fun j => ‖a j‖) (fun j => ‖b j‖)
  have h3 : ∑ j ∈ s, ‖a j‖ * ‖b j‖ ≤
      Real.sqrt (∑ j ∈ s, ‖a j‖ ^ 2) * Real.sqrt (∑ j ∈ s, ‖b j‖ ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg (fun j _ => sq_nonneg _))]
    exact Real.le_sqrt_of_sq_le h2
  exact le_trans h1 h3

/-- **Theorem 1 (Universal Dual-Kernel Geometry-Independent Beamforming Ceiling).** -/
theorem dual_kernel_df_ceiling
    {α : Type*} {N M : ℕ}
    (r : Fin N → α) (w d : Fin N → ℂ)
    (U : Fin M → α → ℝ) (ν : Fin M → ℝ) (b c : Fin M → ℂ)
    (γ₀ s_ub R P_diff : ℝ)
    (hγ₀ : 0 < γ₀)
    (hs_nn : 0 ≤ s_ub)
    (hs_ub : (N : ℝ) / γ₀ ≤ s_ub ^ 2)
    (hR_nn : 0 ≤ R)
    (hν_pos : ∀ a : Fin M, 0 < ν a)
    (h_dist : ∑ j : Fin N, conj (w j) * d j = 1)
    (h_wng : ∑ j : Fin N, ‖w j‖ ^ 2 ≤ 1 / γ₀)
    (h_res : ∀ j : Fin N,
      ‖d j - ∑ a : Fin M, (b a * c a / (ν a : ℂ)) * (U a (r j) : ℂ)‖ ≤ R)
    (h_parseval :
      ∑ a : Fin M, ν a * ‖b a‖ ^ 2 * ‖∑ j : Fin N, conj (w j) * ((U a (r j) / ν a : ℝ) : ℂ)‖ ^ 2 ≤ P_diff)
    (h_Q_pos : 0 < ∑ a : Fin M, ‖c a‖ ^ 2 / ν a)
    (h_bracket : 0 < 1 - s_ub * R) :
    (1 - s_ub * R) ^ 2 / (∑ a : Fin M, ‖c a‖ ^ 2 / ν a) ≤ P_diff ∧
    1 / P_diff ≤ (∑ a : Fin M, ‖c a‖ ^ 2 / ν a) / (1 - s_ub * R) ^ 2 := by
  set Q := ∑ a : Fin M, ‖c a‖ ^ 2 / ν a
  set hq : Fin N → ℂ := fun j => ∑ a : Fin M, (b a * c a / (ν a : ℂ)) * (U a (r j) : ℂ)
  have hsplit : (1 : ℂ) =
      (∑ j : Fin N, conj (w j) * (d j - hq j)) + (∑ j : Fin N, conj (w j) * hq j) := by
    rw [← Finset.sum_add_distrib]
    have : ∀ j : Fin N, conj (w j) * (d j - hq j) + conj (w j) * hq j = conj (w j) * d j := by
      intro j; ring
    simp_rw [this]
    exact h_dist.symm
  have h_term1 : ‖∑ j : Fin N, conj (w j) * (d j - hq j)‖ ≤ s_ub * R := by
    have hcs := norm_sum_mul_le_sqrt_mul_sqrt Finset.univ (fun j => conj (w j)) (fun j => d j - hq j)
    have hw_sq : ∑ j : Fin N, ‖conj (w j)‖ ^ 2 ≤ 1 / γ₀ := by simpa using h_wng
    have hr_sq : ∑ j : Fin N, ‖d j - hq j‖ ^ 2 ≤ (N : ℝ) * R ^ 2 := by
      calc ∑ j : Fin N, ‖d j - hq j‖ ^ 2
          ≤ ∑ _j : Fin N, R ^ 2 := Finset.sum_le_sum (fun j _ =>
              pow_le_pow_left₀ (norm_nonneg _) (h_res j) 2)
        _ = (N : ℝ) * R ^ 2 := by simp
    have hprod_le :
        (∑ j : Fin N, ‖conj (w j)‖ ^ 2) * (∑ j : Fin N, ‖d j - hq j‖ ^ 2) ≤ (s_ub * R) ^ 2 := by
      calc (∑ j : Fin N, ‖conj (w j)‖ ^ 2) * (∑ j : Fin N, ‖d j - hq j‖ ^ 2)
          ≤ (1 / γ₀) * ((N : ℝ) * R ^ 2) :=
            mul_le_mul hw_sq hr_sq
              (Finset.sum_nonneg (fun j _ => sq_nonneg _))
              (div_nonneg zero_le_one (le_of_lt hγ₀))
        _ = ((N : ℝ) / γ₀) * R ^ 2 := by ring
        _ ≤ s_ub ^ 2 * R ^ 2 := mul_le_mul_of_nonneg_right hs_ub (sq_nonneg R)
        _ = (s_ub * R) ^ 2 := by ring
    have hsqrt_le :
        Real.sqrt (∑ j : Fin N, ‖conj (w j)‖ ^ 2) * Real.sqrt (∑ j : Fin N, ‖d j - hq j‖ ^ 2) ≤
        s_ub * R := by
      rw [← Real.sqrt_mul (Finset.sum_nonneg (fun j _ => sq_nonneg _))]
      rw [← Real.sqrt_sq (mul_nonneg hs_nn hR_nn)]
      exact Real.sqrt_le_sqrt hprod_le
    exact le_trans hcs hsqrt_le
  have h_swap :
      ∑ j : Fin N, conj (w j) * hq j =
      ∑ a : Fin M,
        ((c a / (Real.sqrt (ν a) : ℂ)) *
          ((Real.sqrt (ν a) : ℂ) * b a * ∑ j : Fin N, conj (w j) * ((U a (r j) / ν a : ℝ) : ℂ))) := by
    simp only [hq, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    have hνne : (ν a : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt (hν_pos a))
    have hsqne : (Real.sqrt (ν a) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.mpr (hν_pos a)))
    refine Finset.sum_congr rfl (fun j _ => ?_)
    push_cast
    field_simp [hνne, hsqne]
  have h_term2 : ‖∑ j : Fin N, conj (w j) * hq j‖ ≤ Real.sqrt Q * Real.sqrt P_diff := by
    rw [h_swap]
    have hcs := norm_sum_mul_le_sqrt_mul_sqrt Finset.univ
      (fun a : Fin M => c a / (Real.sqrt (ν a) : ℂ))
      (fun a : Fin M => (Real.sqrt (ν a) : ℂ) * b a * ∑ j : Fin N, conj (w j) * ((U a (r j) / ν a : ℝ) : ℂ))
    have hA : ∑ a : Fin M, ‖c a / (Real.sqrt (ν a) : ℂ)‖ ^ 2 = Q := by
      refine Finset.sum_congr rfl (fun a _ => ?_)
      rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), div_pow,
          Real.sq_sqrt (le_of_lt (hν_pos a))]
    have hB : ∑ a : Fin M,
        ‖(Real.sqrt (ν a) : ℂ) * b a * ∑ j : Fin N, conj (w j) * ((U a (r j) / ν a : ℝ) : ℂ)‖ ^ 2 ≤ P_diff := by
      have heq : ∀ a : Fin M,
          ‖(Real.sqrt (ν a) : ℂ) * b a * ∑ j : Fin N, conj (w j) * ((U a (r j) / ν a : ℝ) : ℂ)‖ ^ 2 =
          ν a * ‖b a‖ ^ 2 * ‖∑ j : Fin N, conj (w j) * ((U a (r j) / ν a : ℝ) : ℂ)‖ ^ 2 := by
        intro a
        rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _),
            mul_pow, mul_pow, Real.sq_sqrt (le_of_lt (hν_pos a))]
      simp_rw [heq]
      exact h_parseval
    rw [hA] at hcs
    exact le_trans hcs (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hB) (Real.sqrt_nonneg _))
  have h_tri : (1 : ℝ) ≤ s_ub * R + Real.sqrt Q * Real.sqrt P_diff := by
    have h1 : (1 : ℝ) = ‖(1 : ℂ)‖ := by simp
    rw [h1, hsplit]
    exact le_trans (norm_add_le _ _) (add_le_add h_term1 h_term2)
  have h_sub : 1 - s_ub * R ≤ Real.sqrt Q * Real.sqrt P_diff := by linarith
  have h_Pdiff_nn : 0 ≤ P_diff := by
    refine le_trans ?_ h_parseval
    exact Finset.sum_nonneg (fun a _ => mul_nonneg (mul_nonneg (le_of_lt (hν_pos a)) (sq_nonneg _)) (sq_nonneg _))
  have h_sq : (1 - s_ub * R) ^ 2 ≤ Q * P_diff := by
    calc (1 - s_ub * R) ^ 2
        ≤ (Real.sqrt Q * Real.sqrt P_diff) ^ 2 :=
          pow_le_pow_left₀ (le_of_lt h_bracket) h_sub 2
      _ = (Real.sqrt Q) ^ 2 * (Real.sqrt P_diff) ^ 2 := by ring
      _ = Q * P_diff := by rw [Real.sq_sqrt (le_of_lt h_Q_pos), Real.sq_sqrt h_Pdiff_nn]
  have h_main : (1 - s_ub * R) ^ 2 / Q ≤ P_diff := by
    rw [div_le_iff₀ h_Q_pos]
    linarith
  have h_Pdiff_pos : 0 < P_diff :=
    lt_of_lt_of_le (div_pos (pow_pos h_bracket 2) h_Q_pos) h_main
  refine ⟨h_main, ?_⟩
  rw [one_div, le_div_iff₀ (pow_pos h_bracket 2), inv_mul_le_iff₀ h_Pdiff_pos]
  linarith

/-- **Lemma 2 (Exact 3×3 Matrix-Schur Soundness).** -/
theorem matrix3_schur_bound (r eR eI : ℝ) (hr : 0 < r)
    (hpsd : ∀ v0 v1 v2 : ℝ, 0 ≤ r * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) + 2 * v0 * (eR * v1 + eI * v2)) :
    eR ^ 2 + eI ^ 2 ≤ r ^ 2 := by
  have h := hpsd r (-eR) (-eI)
  have hid : r * (r ^ 2 + (-eR) ^ 2 + (-eI) ^ 2) + 2 * r * (eR * (-eR) + eI * (-eI)) =
      r * (r ^ 2 - (eR ^ 2 + eI ^ 2)) := by ring
  rw [hid] at h
  have hsub : 0 ≤ r ^ 2 - (eR ^ 2 + eI ^ 2) := nonneg_of_mul_nonneg_right h hr
  linarith

/-- **Lemma 3 (LDL^T Quadratic Form Nonnegativity).** -/
theorem ldlt_quadratic_nonneg {n : ℕ} (L : Fin n → Fin n → ℝ) (D u : Fin n → ℝ)
    (hD : ∀ k, 0 ≤ D k) :
    0 ≤ ∑ i : Fin n, ∑ j : Fin n, u i * (∑ k : Fin n, L i k * D k * L j k) * u j := by
  have hid :
      (∑ i : Fin n, ∑ j : Fin n, u i * (∑ k : Fin n, L i k * D k * L j k) * u j) =
      ∑ k : Fin n, D k * (∑ i : Fin n, L i k * u i) ^ 2 := by
    calc (∑ i : Fin n, ∑ j : Fin n, u i * (∑ k : Fin n, L i k * D k * L j k) * u j)
        = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, u i * (L i k * D k * L j k) * u j := by
            refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
            rw [Finset.mul_sum, Finset.sum_mul]
      _ = ∑ i : Fin n, ∑ k : Fin n, ∑ j : Fin n, u i * (L i k * D k * L j k) * u j := by
            refine Finset.sum_congr rfl (fun i _ => Finset.sum_comm)
      _ = ∑ k : Fin n, ∑ i : Fin n, ∑ j : Fin n, u i * (L i k * D k * L j k) * u j :=
            Finset.sum_comm
      _ = ∑ k : Fin n, D k * (∑ i : Fin n, L i k * u i) ^ 2 := by
            refine Finset.sum_congr rfl (fun k _ => ?_)
            rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl (fun i _ => ?_)
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun j _ => by ring)
  rw [hid]
  exact Finset.sum_nonneg (fun k _ => mul_nonneg (hD k) (sq_nonneg _))

/-- **Theorem 2 (1D Matrix-Lukács Soundness on `z ∈ [c0, 1]`).** -/
theorem matrix_lukacs_sound {n0 n1 : ℕ}
    (c0 z r eR eI : ℝ) (hc0 : c0 < 1) (hz_lo : c0 ≤ z) (hz_hi : z ≤ 1) (hr : 0 < r)
    (L0 : Fin n0 → Fin n0 → ℝ) (D0 : Fin n0 → ℝ) (hD0 : ∀ k, 0 ≤ D0 k)
    (L1 : Fin n1 → Fin n1 → ℝ) (D1 : Fin n1 → ℝ) (hD1 : ∀ k, 0 ≤ D1 k)
    (Φ0 : ℝ → ℝ → ℝ → Fin n0 → ℝ) (Φ1 : ℝ → ℝ → ℝ → Fin n1 → ℝ)
    (h_ident : ∀ v0 v1 v2 : ℝ,
      let ξ := (2 * z - (1 + c0)) / (1 - c0)
      r * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) + 2 * v0 * (eR * v1 + eI * v2) =
      (∑ i : Fin n0, ∑ j : Fin n0,
        Φ0 v0 v1 v2 i * (∑ k : Fin n0, L0 i k * D0 k * L0 j k) * Φ0 v0 v1 v2 j) +
      (1 - ξ ^ 2) *
      (∑ i : Fin n1, ∑ j : Fin n1,
        Φ1 v0 v1 v2 i * (∑ k : Fin n1, L1 i k * D1 k * L1 j k) * Φ1 v0 v1 v2 j)) :
    eR ^ 2 + eI ^ 2 ≤ r ^ 2 := by
  have h1m : 0 < 1 - c0 := by linarith
  have hξ_nonneg : 0 ≤ 1 - ((2 * z - (1 + c0)) / (1 - c0)) ^ 2 := by
    have hfac : 1 - ((2 * z - (1 + c0)) / (1 - c0)) ^ 2 =
        4 * (z - c0) * (1 - z) / (1 - c0) ^ 2 := by
      field_simp [ne_of_gt h1m]
      ring
    rw [hfac]
    exact div_nonneg (mul_nonneg (mul_nonneg (by norm_num) (by linarith)) (by linarith)) (sq_nonneg _)
  refine matrix3_schur_bound r eR eI hr (fun v0 v1 v2 => ?_)
  rw [h_ident v0 v1 v2]
  exact add_nonneg
    (ldlt_quadratic_nonneg L0 D0 (Φ0 v0 v1 v2) hD0)
    (mul_nonneg hξ_nonneg (ldlt_quadratic_nonneg L1 D1 (Φ1 v0 v1 v2) hD1))

/-- **Theorem 3 (2D Spherical-Cap Matrix-Putinar Soundness on `S^2(θ_0)`).** -/
theorem matrix_putinar_cap_sound {n0 n1 n2 n3 : ℕ}
    (c0 x y z r eR eI : ℝ)
    (hsph : x ^ 2 + y ^ 2 + z ^ 2 = 1) (hcap : c0 ≤ z) (hr : 0 < r)
    (L0 : Fin n0 → Fin n0 → ℝ) (D0 : Fin n0 → ℝ) (hD0 : ∀ k, 0 ≤ D0 k)
    (L1 : Fin n1 → Fin n1 → ℝ) (D1 : Fin n1 → ℝ) (hD1 : ∀ k, 0 ≤ D1 k)
    (L2 : Fin n2 → Fin n2 → ℝ) (D2 : Fin n2 → ℝ) (hD2 : ∀ k, 0 ≤ D2 k)
    (L3 : Fin n3 → Fin n3 → ℝ) (D3 : Fin n3 → ℝ) (hD3 : ∀ k, 0 ≤ D3 k)
    (Φ0 : ℝ → ℝ → ℝ → Fin n0 → ℝ) (Φ1 : ℝ → ℝ → ℝ → Fin n1 → ℝ)
    (Φ2 : ℝ → ℝ → ℝ → Fin n2 → ℝ) (Φ3 : ℝ → ℝ → ℝ → Fin n3 → ℝ)
    (h_ident : ∀ v0 v1 v2 : ℝ,
      r * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) + 2 * v0 * (eR * v1 + eI * v2) =
      (∑ i : Fin n0, ∑ j : Fin n0, Φ0 v0 v1 v2 i * (∑ k, L0 i k * D0 k * L0 j k) * Φ0 v0 v1 v2 j) +
      (1 - x ^ 2 - z ^ 2) *
        (∑ i : Fin n1, ∑ j : Fin n1, Φ1 v0 v1 v2 i * (∑ k, L1 i k * D1 k * L1 j k) * Φ1 v0 v1 v2 j) +
      (z - c0) *
        (∑ i : Fin n2, ∑ j : Fin n2, Φ2 v0 v1 v2 i * (∑ k, L2 i k * D2 k * L2 j k) * Φ2 v0 v1 v2 j) +
      ((z - c0) * (1 - x ^ 2 - z ^ 2)) *
        (∑ i : Fin n3, ∑ j : Fin n3, Φ3 v0 v1 v2 i * (∑ k, L3 i k * D3 k * L3 j k) * Φ3 v0 v1 v2 j)) :
    eR ^ 2 + eI ^ 2 ≤ r ^ 2 := by
  have hy2 : 0 ≤ 1 - x ^ 2 - z ^ 2 := by
    have : 1 - x ^ 2 - z ^ 2 = y ^ 2 := by linarith
    rw [this]; exact sq_nonneg y
  have hzc : 0 ≤ z - c0 := by linarith
  refine matrix3_schur_bound r eR eI hr (fun v0 v1 v2 => ?_)
  rw [h_ident v0 v1 v2]
  exact add_nonneg
    (add_nonneg
      (add_nonneg
        (ldlt_quadratic_nonneg L0 D0 (Φ0 v0 v1 v2) hD0)
        (mul_nonneg hy2 (ldlt_quadratic_nonneg L1 D1 (Φ1 v0 v1 v2) hD1)))
      (mul_nonneg hzc (ldlt_quadratic_nonneg L2 D2 (Φ2 v0 v1 v2) hD2)))
    (mul_nonneg (mul_nonneg hzc hy2) (ldlt_quadratic_nonneg L3 D3 (Φ3 v0 v1 v2) hD3))

/-- **Theorem 4 (Elementary 5-Line Rigid-Sphere Rayleigh Termwise Ratio Bound).** -/
theorem rayleigh_term_ratio_le (x : ℝ) (l k : ℕ) (hl : 1 ≤ l) (hk : k ≤ l - 1) :
    2 * x ^ 2 * ((l - k : ℕ) : ℝ) /
      (((2 * l - k : ℕ) : ℝ) * ((2 * l - 1 - k : ℕ) : ℝ) * ((2 * l - 2 * k - 1 : ℕ) : ℝ))
    ≤ 2 * x ^ 2 / ((l : ℝ) * ((l + 1 : ℕ) : ℝ)) := by
  have hk_lt : k < l := by omega
  have h1 : (l + 1 : ℕ) ≤ 2 * l - k := by omega
  have h2 : l ≤ 2 * l - 1 - k := by omega
  have h3 : l - k ≤ 2 * l - 2 * k - 1 := by omega
  have hpos_l : (0 : ℝ) < (l : ℝ) := by exact_mod_cast (by omega : 0 < l)
  have hpos_l1 : (0 : ℝ) < ((l + 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < l + 1)
  have hpos_lk : (0 : ℝ) < ((l - k : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < l - k)
  have hpos_a : (0 : ℝ) < ((2 * l - k : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < 2 * l - k)
  have hpos_b : (0 : ℝ) < ((2 * l - 1 - k : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < 2 * l - 1 - k)
  have hpos_c : (0 : ℝ) < ((2 * l - 2 * k - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < 2 * l - 2 * k - 1)
  have hden_pos : 0 < ((2 * l - k : ℕ) : ℝ) * ((2 * l - 1 - k : ℕ) : ℝ) * ((2 * l - 2 * k - 1 : ℕ) : ℝ) :=
    mul_pos (mul_pos hpos_a hpos_b) hpos_c
  rw [div_le_div_iff₀ hden_pos (mul_pos hpos_l hpos_l1)]
  have h1r : ((l + 1 : ℕ) : ℝ) ≤ ((2 * l - k : ℕ) : ℝ) := by exact_mod_cast h1
  have h2r : (l : ℝ) ≤ ((2 * l - 1 - k : ℕ) : ℝ) := by exact_mod_cast h2
  have h3r : ((l - k : ℕ) : ℝ) ≤ ((2 * l - 2 * k - 1 : ℕ) : ℝ) := by exact_mod_cast h3
  have hprod : ((l : ℝ) * ((l + 1 : ℕ) : ℝ)) * ((l - k : ℕ) : ℝ) ≤
      ((2 * l - k : ℕ) : ℝ) * ((2 * l - 1 - k : ℕ) : ℝ) * ((2 * l - 2 * k - 1 : ℕ) : ℝ) := by
    have hab : (l : ℝ) * ((l + 1 : ℕ) : ℝ) ≤ ((2 * l - k : ℕ) : ℝ) * ((2 * l - 1 - k : ℕ) : ℝ) := by
      calc (l : ℝ) * ((l + 1 : ℕ) : ℝ)
          = ((l + 1 : ℕ) : ℝ) * (l : ℝ) := by ring
        _ ≤ ((2 * l - k : ℕ) : ℝ) * ((2 * l - 1 - k : ℕ) : ℝ) :=
            mul_le_mul h1r h2r (le_of_lt hpos_l) (le_of_lt hpos_a)
    exact mul_le_mul hab h3r (le_of_lt hpos_lk) (le_of_lt (mul_pos hpos_a hpos_b))
  have hx2 : 0 ≤ 2 * x ^ 2 := by positivity
  calc 2 * x ^ 2 * ((l - k : ℕ) : ℝ) * ((l : ℝ) * ((l + 1 : ℕ) : ℝ))
      = (2 * x ^ 2) * (((l : ℝ) * ((l + 1 : ℕ) : ℝ)) * ((l - k : ℕ) : ℝ)) := by ring
    _ ≤ (2 * x ^ 2) * (((2 * l - k : ℕ) : ℝ) * ((2 * l - 1 - k : ℕ) : ℝ) * ((2 * l - 2 * k - 1 : ℕ) : ℝ)) :=
        mul_le_mul_of_nonneg_left hprod hx2


/-- **Corollary (Finite-Sum Rigid-Sphere Rayleigh Ratio Bound).**
Summing `rayleigh_term_ratio_le` over any finite family of nonnegative Hankel terms
`A k ≥ 0` (`k = 0, ..., l - 1`) gives the total perturbation-to-leading-term ratio
`∑ k, r_k * A k ≤ (2 x^2 / (l (l + 1))) * ∑ k, A k` used in Theorem 3.2. -/
theorem rayleigh_sum_ratio_le (x : ℝ) (l : ℕ) (hl : 1 ≤ l) (A : Fin l → ℝ)
    (hA : ∀ k : Fin l, 0 ≤ A k) :
    ∑ k : Fin l,
      (2 * x ^ 2 * ((l - (k : ℕ) : ℕ) : ℝ) /
        (((2 * l - (k : ℕ) : ℕ) : ℝ) * ((2 * l - 1 - (k : ℕ) : ℕ) : ℝ) *
          ((2 * l - 2 * (k : ℕ) - 1 : ℕ) : ℝ))) * A k
    ≤ (2 * x ^ 2 / ((l : ℝ) * ((l + 1 : ℕ) : ℝ))) * ∑ k : Fin l, A k := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum (fun k _ => ?_)
  exact mul_le_mul_of_nonneg_right
    (rayleigh_term_ratio_le x l (k : ℕ) hl (by omega)) (hA k)

end SphericalCapBeamforming

end
