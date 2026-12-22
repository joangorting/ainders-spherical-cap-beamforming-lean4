module

public import SphericalCapBeamforming.Core
public import Mathlib.Data.Rat.Cast.Order

@[expose] public section

namespace SphericalCapBeamforming

open scoped BigOperators

/-!
# Pure-Kernel Matrix-SOS Verifier with Gershgorin Residual Absorption

Provides zero-`native_decide`, standard-axiom-only kernel verification for concrete
1D Matrix-Lukács and 2D Spherical-Cap Matrix-Putinar certificates.
-/

/-- Elementary 3×3 symmetric Gershgorin lower bound:
    if `|d00| + |d01| + |d02| ≤ ρ`, `|d01| + |d11| + |d12| ≤ ρ`, and
    `|d02| + |d12| + |d22| ≤ ρ`, then `ρ*(v0^2+v1^2+v2^2) + v^T Δ v ≥ 0`. -/
theorem gershgorin3_nonneg (ρ d00 d11 d22 d01 d02 d12 v0 v1 v2 : ℝ)
    (h0 : |d00| + |d01| + |d02| ≤ ρ)
    (h1 : |d01| + |d11| + |d12| ≤ ρ)
    (h2 : |d02| + |d12| + |d22| ≤ ρ) :
    0 ≤ ρ * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) +
      (d00 * v0 ^ 2 + d11 * v1 ^ 2 + d22 * v2 ^ 2 +
       2 * d01 * v0 * v1 + 2 * d02 * v0 * v2 + 2 * d12 * v1 * v2) := by
  have h00 : -(|d00| * v0 ^ 2) ≤ d00 * v0 ^ 2 := by
    have := neg_abs_le d00; nlinarith [sq_nonneg v0]
  have h11 : -(|d11| * v1 ^ 2) ≤ d11 * v1 ^ 2 := by
    have := neg_abs_le d11; nlinarith [sq_nonneg v1]
  have h22 : -(|d22| * v2 ^ 2) ≤ d22 * v2 ^ 2 := by
    have := neg_abs_le d22; nlinarith [sq_nonneg v2]
  have h01 : -(|d01| * (v0 ^ 2 + v1 ^ 2)) ≤ 2 * d01 * v0 * v1 := by
    have hsq : 2 * |v0 * v1| ≤ v0 ^ 2 + v1 ^ 2 := by
      have : 0 ≤ (|v0| - |v1|) ^ 2 := sq_nonneg _
      have ha : |v0 * v1| = |v0| * |v1| := abs_mul v0 v1
      rw [ha]; nlinarith [sq_abs v0, sq_abs v1]
    have hneg : -(2 * |d01| * |v0 * v1|) ≤ 2 * d01 * v0 * v1 := by
      have := neg_abs_le (2 * d01 * v0 * v1)
      have hmul : |2 * d01 * v0 * v1| = 2 * |d01| * |v0 * v1| := by
        rw [show 2 * d01 * v0 * v1 = (2 * d01) * (v0 * v1) by ring, abs_mul, abs_mul,
            abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      linarith
    have habs : 0 ≤ |d01| := abs_nonneg d01
    nlinarith
  have h02 : -(|d02| * (v0 ^ 2 + v2 ^ 2)) ≤ 2 * d02 * v0 * v2 := by
    have hsq : 2 * |v0 * v2| ≤ v0 ^ 2 + v2 ^ 2 := by
      have : 0 ≤ (|v0| - |v2|) ^ 2 := sq_nonneg _
      have ha : |v0 * v2| = |v0| * |v2| := abs_mul v0 v2
      rw [ha]; nlinarith [sq_abs v0, sq_abs v2]
    have hneg : -(2 * |d02| * |v0 * v2|) ≤ 2 * d02 * v0 * v2 := by
      have := neg_abs_le (2 * d02 * v0 * v2)
      have hmul : |2 * d02 * v0 * v2| = 2 * |d02| * |v0 * v2| := by
        rw [show 2 * d02 * v0 * v2 = (2 * d02) * (v0 * v2) by ring, abs_mul, abs_mul,
            abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      linarith
    have habs : 0 ≤ |d02| := abs_nonneg d02
    nlinarith
  have h12 : -(|d12| * (v1 ^ 2 + v2 ^ 2)) ≤ 2 * d12 * v1 * v2 := by
    have hsq : 2 * |v1 * v2| ≤ v1 ^ 2 + v2 ^ 2 := by
      have : 0 ≤ (|v1| - |v2|) ^ 2 := sq_nonneg _
      have ha : |v1 * v2| = |v1| * |v2| := abs_mul v1 v2
      rw [ha]; nlinarith [sq_abs v1, sq_abs v2]
    have hneg : -(2 * |d12| * |v1 * v2|) ≤ 2 * d12 * v1 * v2 := by
      have := neg_abs_le (2 * d12 * v1 * v2)
      have hmul : |2 * d12 * v1 * v2| = 2 * |d12| * |v1 * v2| := by
        rw [show 2 * d12 * v1 * v2 = (2 * d12) * (v1 * v2) by ring, abs_mul, abs_mul,
            abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      linarith
    have habs : 0 ≤ |d12| := abs_nonneg d12
    nlinarith
  nlinarith [sq_nonneg v0, sq_nonneg v1, sq_nonneg v2]

/-- Polynomial `ℓ₁`-norm bound on `[-1, 1]`: `|∑ k, a k * ξ^k| ≤ ∑ k, |a k|` for `|ξ| ≤ 1`. -/
theorem abs_poly_le_l1 {n : ℕ} (a : Fin n → ℝ) (ξ : ℝ) (hξ : |ξ| ≤ 1) :
    |∑ k : Fin n, a k * ξ ^ (k : ℕ)| ≤ ∑ k : Fin n, |a k| := by
  calc |∑ k : Fin n, a k * ξ ^ (k : ℕ)|
      ≤ ∑ k : Fin n, |a k * ξ ^ (k : ℕ)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k : Fin n, |a k| := by
        refine Finset.sum_le_sum (fun k _ => ?_)
        rw [abs_mul, abs_pow]
        have hp : |ξ| ^ (k : ℕ) ≤ 1 := pow_le_one₀ (abs_nonneg ξ) hξ
        calc |a k| * |ξ| ^ (k : ℕ) ≤ |a k| * 1 := mul_le_mul_of_nonneg_left hp (abs_nonneg _)
          _ = |a k| := mul_one _

/-- Bivariate polynomial `ℓ₁`-norm bound on `[-1, 1]^2`:
    `|∑ idx, a idx * tx^(ex1 idx) * xi^(ex2 idx)| ≤ ∑ idx, |a idx|`. -/
theorem abs_poly2_le_l1 {n : ℕ} (a : Fin n → ℝ) (ex1 ex2 : Fin n → ℕ)
    (tx xi : ℝ) (htx : |tx| ≤ 1) (hxi : |xi| ≤ 1) :
    |∑ k : Fin n, a k * tx ^ (ex1 k) * xi ^ (ex2 k)| ≤ ∑ k : Fin n, |a k| := by
  calc |∑ k : Fin n, a k * tx ^ (ex1 k) * xi ^ (ex2 k)|
      ≤ ∑ k : Fin n, |a k * tx ^ (ex1 k) * xi ^ (ex2 k)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k : Fin n, |a k| := by
        refine Finset.sum_le_sum (fun k _ => ?_)
        rw [abs_mul, abs_mul, abs_pow, abs_pow]
        have hp1 : |tx| ^ (ex1 k) ≤ 1 := pow_le_one₀ (abs_nonneg tx) htx
        have hp2 : |xi| ^ (ex2 k) ≤ 1 := pow_le_one₀ (abs_nonneg xi) hxi
        have hp12 : |tx| ^ (ex1 k) * |xi| ^ (ex2 k) ≤ 1 := by
          calc |tx| ^ (ex1 k) * |xi| ^ (ex2 k) ≤ 1 * 1 :=
                mul_le_mul hp1 hp2 (pow_nonneg (abs_nonneg _) _) zero_le_one
            _ = 1 := one_mul 1
        calc |a k| * |tx| ^ (ex1 k) * |xi| ^ (ex2 k)
            = |a k| * (|tx| ^ (ex1 k) * |xi| ^ (ex2 k)) := by ring
          _ ≤ |a k| * 1 := mul_le_mul_of_nonneg_left hp12 (abs_nonneg _)
          _ = |a k| := mul_one _

/-- **Combined 1D Matrix-Lukács + Gershgorin Soundness Theorem.**
Given any exact `LDL^T` SOS form `S(ξ) = S_0(ξ) + (1 - ξ^2) S_1(ξ)` (nonnegative for `ξ ∈ [-1, 1]`)
and residual polynomials `Δ_{pq}(ξ) = M_{pq}(ξ) - S_{pq}(ξ)` with `ℓ₁`-norms bounded so that
each Gershgorin row sum is at most `ρ`, proves `eR^2 + eI^2 ≤ (r0 + ρ)^2` for all `z ∈ [c0, 1]`. -/
theorem matrix_lukacs_gershgorin_sound {n0 n1 : ℕ}
    (c0 z r0 ρ eR eI : ℝ)
    (hc0 : c0 < 1) (hz_lo : c0 ≤ z) (hz_hi : z ≤ 1) (hr : 0 < r0 + ρ)
    (L0 : Fin n0 → Fin n0 → ℝ) (D0 : Fin n0 → ℝ) (hD0 : ∀ k, 0 ≤ D0 k)
    (L1 : Fin n1 → Fin n1 → ℝ) (D1 : Fin n1 → ℝ) (hD1 : ∀ k, 0 ≤ D1 k)
    (Φ0 : ℝ → ℝ → ℝ → Fin n0 → ℝ) (Φ1 : ℝ → ℝ → ℝ → Fin n1 → ℝ)
    (d00 d11 d22 d01 d02 d12 : ℝ)
    (hg0 : |d00| + |d01| + |d02| ≤ ρ)
    (hg1 : |d01| + |d11| + |d12| ≤ ρ)
    (hg2 : |d02| + |d12| + |d22| ≤ ρ)
    (h_ident : ∀ v0 v1 v2 : ℝ,
      let ξ := (2 * z - (1 + c0)) / (1 - c0)
      (r0 + ρ) * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) + 2 * v0 * (eR * v1 + eI * v2) =
      ((∑ i : Fin n0, ∑ j : Fin n0,
          Φ0 v0 v1 v2 i * (∑ k, L0 i k * D0 k * L0 j k) * Φ0 v0 v1 v2 j) +
       (1 - ξ ^ 2) *
        (∑ i : Fin n1, ∑ j : Fin n1,
          Φ1 v0 v1 v2 i * (∑ k, L1 i k * D1 k * L1 j k) * Φ1 v0 v1 v2 j)) +
      (ρ * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) +
       (d00 * v0 ^ 2 + d11 * v1 ^ 2 + d22 * v2 ^ 2 +
        2 * d01 * v0 * v1 + 2 * d02 * v0 * v2 + 2 * d12 * v1 * v2))) :
    eR ^ 2 + eI ^ 2 ≤ (r0 + ρ) ^ 2 := by
  have h1m : 0 < 1 - c0 := by linarith
  have hξ_nonneg : 0 ≤ 1 - ((2 * z - (1 + c0)) / (1 - c0)) ^ 2 := by
    have hfac : 1 - ((2 * z - (1 + c0)) / (1 - c0)) ^ 2 =
        4 * (z - c0) * (1 - z) / (1 - c0) ^ 2 := by
      field_simp [ne_of_gt h1m]; ring
    rw [hfac]
    exact div_nonneg (mul_nonneg (mul_nonneg (by norm_num) (by linarith)) (by linarith)) (sq_nonneg _)
  refine matrix3_schur_bound (r0 + ρ) eR eI hr (fun v0 v1 v2 => ?_)
  rw [h_ident v0 v1 v2]
  exact add_nonneg
    (add_nonneg (ldlt_quadratic_nonneg L0 D0 (Φ0 v0 v1 v2) hD0)
      (mul_nonneg hξ_nonneg (ldlt_quadratic_nonneg L1 D1 (Φ1 v0 v1 v2) hD1)))
    (gershgorin3_nonneg ρ d00 d11 d22 d01 d02 d12 v0 v1 v2 hg0 hg1 hg2)

/-- **Combined 2D Spherical-Cap Matrix-Putinar + Gershgorin Soundness Theorem.**
For `(x, y, z)` on `S^2(θ_0)` (`x^2 + y^2 + z^2 = 1`, `c0 ≤ z`), given 4-weight `LDL^T` SOS blocks
and Gershgorin-bounded residual `Δ`, proves `eR^2 + eI^2 ≤ (r0 + ρ)^2`. -/
theorem matrix_putinar_cap_gershgorin_sound {n0 n1 n2 n3 : ℕ}
    (c0 x y z r0 ρ eR eI : ℝ)
    (hc0 : c0 < 1) (hsph : x ^ 2 + y ^ 2 + z ^ 2 = 1) (hcap : c0 ≤ z) (hr : 0 < r0 + ρ)
    (L0 : Fin n0 → Fin n0 → ℝ) (D0 : Fin n0 → ℝ) (hD0 : ∀ k, 0 ≤ D0 k)
    (L1 : Fin n1 → Fin n1 → ℝ) (D1 : Fin n1 → ℝ) (hD1 : ∀ k, 0 ≤ D1 k)
    (L2 : Fin n2 → Fin n2 → ℝ) (D2 : Fin n2 → ℝ) (hD2 : ∀ k, 0 ≤ D2 k)
    (L3 : Fin n3 → Fin n3 → ℝ) (D3 : Fin n3 → ℝ) (hD3 : ∀ k, 0 ≤ D3 k)
    (Φ0 : ℝ → ℝ → ℝ → Fin n0 → ℝ) (Φ1 : ℝ → ℝ → ℝ → Fin n1 → ℝ)
    (Φ2 : ℝ → ℝ → ℝ → Fin n2 → ℝ) (Φ3 : ℝ → ℝ → ℝ → Fin n3 → ℝ)
    (d00 d11 d22 d01 d02 d12 : ℝ)
    (hg0 : |d00| + |d01| + |d02| ≤ ρ)
    (hg1 : |d01| + |d11| + |d12| ≤ ρ)
    (hg2 : |d02| + |d12| + |d22| ≤ ρ)
    (h_ident : ∀ v0 v1 v2 : ℝ,
      let ξ := (2 * z - (1 + c0)) / (1 - c0)
      (r0 + ρ) * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) + 2 * v0 * (eR * v1 + eI * v2) =
      ((∑ i : Fin n0, ∑ j : Fin n0, Φ0 v0 v1 v2 i * (∑ k, L0 i k * D0 k * L0 j k) * Φ0 v0 v1 v2 j) +
       (1 - x ^ 2 - z ^ 2) *
        (∑ i : Fin n1, ∑ j : Fin n1, Φ1 v0 v1 v2 i * (∑ k, L1 i k * D1 k * L1 j k) * Φ1 v0 v1 v2 j) +
       (1 + ξ) *
        (∑ i : Fin n2, ∑ j : Fin n2, Φ2 v0 v1 v2 i * (∑ k, L2 i k * D2 k * L2 j k) * Φ2 v0 v1 v2 j) +
       ((1 + ξ) * (1 - x ^ 2 - z ^ 2)) *
        (∑ i : Fin n3, ∑ j : Fin n3, Φ3 v0 v1 v2 i * (∑ k, L3 i k * D3 k * L3 j k) * Φ3 v0 v1 v2 j)) +
      (ρ * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) +
       (d00 * v0 ^ 2 + d11 * v1 ^ 2 + d22 * v2 ^ 2 +
        2 * d01 * v0 * v1 + 2 * d02 * v0 * v2 + 2 * d12 * v1 * v2))) :
    eR ^ 2 + eI ^ 2 ≤ (r0 + ρ) ^ 2 := by
  have h1m : 0 < 1 - c0 := by linarith
  have hy2 : 0 ≤ 1 - x ^ 2 - z ^ 2 := by
    have : 1 - x ^ 2 - z ^ 2 = y ^ 2 := by linarith
    rw [this]; exact sq_nonneg y
  have h1p : 0 ≤ 1 + (2 * z - (1 + c0)) / (1 - c0) := by
    have hfac : 1 + (2 * z - (1 + c0)) / (1 - c0) = 2 * (z - c0) / (1 - c0) := by
      field_simp [ne_of_gt h1m]; ring
    rw [hfac]
    exact div_nonneg (mul_nonneg (by norm_num) (by linarith)) (le_of_lt h1m)
  refine matrix3_schur_bound (r0 + ρ) eR eI hr (fun v0 v1 v2 => ?_)
  rw [h_ident v0 v1 v2]
  exact add_nonneg
    (add_nonneg
      (add_nonneg
        (add_nonneg (ldlt_quadratic_nonneg L0 D0 (Φ0 v0 v1 v2) hD0)
          (mul_nonneg hy2 (ldlt_quadratic_nonneg L1 D1 (Φ1 v0 v1 v2) hD1)))
        (mul_nonneg h1p (ldlt_quadratic_nonneg L2 D2 (Φ2 v0 v1 v2) hD2)))
      (mul_nonneg (mul_nonneg h1p hy2) (ldlt_quadratic_nonneg L3 D3 (Φ3 v0 v1 v2) hD3)))
    (gershgorin3_nonneg ρ d00 d11 d22 d01 d02 d12 v0 v1 v2 hg0 hg1 hg2)

/-- Helper: On `S^2(θ_0)` with `c0 ≤ z ≤ 1` and `c0 < 1`, `|(2z - (1+c0))/(1-c0)| ≤ 1`. -/
lemma abs_xi_le_one (c0 z : ℝ) (hc0 : c0 < 1) (hz_lo : c0 ≤ z) (hz_hi : z ≤ 1) :
    |(2 * z - (1 + c0)) / (1 - c0)| ≤ 1 := by
  have h1m : 0 < 1 - c0 := by linarith
  rw [abs_div, abs_of_pos h1m, div_le_one h1m, abs_le]
  constructor <;> linarith

/-- Helper: On `S^2(θ_0)` with `x^2 + y^2 + z^2 = 1`, `0 ≤ c0 ≤ z`, and `1 - c0^2 ≤ sx^2` (`sx > 0`),
    we have `|x / sx| ≤ 1`. -/
lemma abs_tx_le_one (c0 sx x y z : ℝ) (hc0 : 0 ≤ c0) (hsx : 0 < sx)
    (hsph : x ^ 2 + y ^ 2 + z ^ 2 = 1) (hcap : c0 ≤ z) (hbd : 1 - c0 ^ 2 ≤ sx ^ 2) :
    |x / sx| ≤ 1 := by
  rw [abs_div, abs_of_pos hsx, div_le_one hsx]
  have hx2 : x ^ 2 ≤ sx ^ 2 := by nlinarith [sq_nonneg y, sq_nonneg (z - c0)]
  exact abs_le_of_sq_le_sq hx2 (le_of_lt hsx)

end SphericalCapBeamforming

end
