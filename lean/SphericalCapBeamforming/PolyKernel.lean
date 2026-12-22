module

public import SphericalCapBeamforming.KernelVerifier

@[expose] public section

namespace SphericalCapBeamforming

open scoped BigOperators

/-!
# Pure-Kernel Polynomial SOS Reflection Verifier (Zero `native_decide`)

Certifies 1D Matrix-Lukács (`z ∈ [c0, 1]`) and 2D Spherical-Cap Matrix-Putinar (`(x,y,z) ∈ S^2(θ_0)`)
bounds directly inside Lean 4's kernel using compact integer sum-of-squares factors
`(D_k, p0_k, p1_k, p2_k)` with `D_k ≥ 0` and exact Gershgorin `ℓ₁` residual absorption.
-/

/-! ## Section 1: 1D Exact Integer Polynomials & Pure-Kernel Soundness -/

/-- Evaluate an integer polynomial `a_0 + a_1 ξ + ...` at `ξ : ℝ`. -/
def evalPoly1 (p : List ℤ) (ξ : ℝ) : ℝ :=
  match p with
  | [] => 0
  | a :: ps => (a : ℝ) + ξ * evalPoly1 ps ξ

def poly1Add : List ℤ → List ℤ → List ℤ
  | [], q => q
  | p, [] => p
  | a :: ps, b :: qs => (a + b) :: poly1Add ps qs

def poly1Sub (p q : List ℤ) : List ℤ :=
  poly1Add p (q.map (- ·))

def poly1Scale (c : ℤ) (p : List ℤ) : List ℤ :=
  p.map (c * ·)

def poly1Mul : List ℤ → List ℤ → List ℤ
  | [], _ => []
  | a :: ps, q => poly1Add (poly1Scale a q) (0 :: poly1Mul ps q)

def poly1L1 (p : List ℤ) : ℤ :=
  p.foldl (fun acc a => acc + |a|) 0

lemma evalPoly1_add (p q : List ℤ) (ξ : ℝ) :
    evalPoly1 (poly1Add p q) ξ = evalPoly1 p ξ + evalPoly1 q ξ := by
  induction p generalizing q with
  | nil => simp [poly1Add, evalPoly1]
  | cons a ps ih =>
    cases q with
    | nil => simp [poly1Add, evalPoly1]
    | cons b qs =>
      simp only [poly1Add, evalPoly1, Int.cast_add, ih qs]
      ring

lemma evalPoly1_scale (c : ℤ) (p : List ℤ) (ξ : ℝ) :
    evalPoly1 (poly1Scale c p) ξ = (c : ℝ) * evalPoly1 p ξ := by
  induction p with
  | nil => simp [poly1Scale, evalPoly1]
  | cons a ps ih =>
    simp only [poly1Scale] at ih
    simp only [poly1Scale, List.map_cons, evalPoly1, Int.cast_mul, ih]
    ring

lemma evalPoly1_sub (p q : List ℤ) (ξ : ℝ) :
    evalPoly1 (poly1Sub p q) ξ = evalPoly1 p ξ - evalPoly1 q ξ := by
  have hneg : ∀ l : List ℤ, evalPoly1 (l.map (- ·)) ξ = -evalPoly1 l ξ := by
    intro l
    induction l with
    | nil => simp [evalPoly1]
    | cons a ls ih =>
      simp only [List.map_cons, evalPoly1, Int.cast_neg, ih]
      ring
  rw [poly1Sub, evalPoly1_add, hneg]
  ring

lemma evalPoly1_mul (p q : List ℤ) (ξ : ℝ) :
    evalPoly1 (poly1Mul p q) ξ = evalPoly1 p ξ * evalPoly1 q ξ := by
  induction p with
  | nil => simp [poly1Mul, evalPoly1]
  | cons a ps ih =>
    simp only [poly1Mul, evalPoly1_add, evalPoly1_scale, evalPoly1, ih]
    ring

lemma poly1L1_fold (p : List ℤ) (acc : ℤ) :
    p.foldl (fun s a => s + |a|) acc = acc + p.foldl (fun s a => s + |a|) 0 := by
  induction p generalizing acc with
  | nil => simp
  | cons a ps ih =>
    simp only [List.foldl_cons, zero_add]
    rw [ih (acc + |a|), ih |a|]
    ring

lemma abs_evalPoly1_le_l1 (p : List ℤ) (ξ : ℝ) (hξ : |ξ| ≤ 1) :
    |evalPoly1 p ξ| ≤ (poly1L1 p : ℝ) := by
  induction p with
  | nil => simp [evalPoly1, poly1L1]
  | cons a ps ih =>
    have hl1 : poly1L1 (a :: ps) = |a| + poly1L1 ps := by
      simp only [poly1L1, List.foldl_cons, zero_add]
      exact poly1L1_fold ps |a|
    rw [evalPoly1, hl1]
    push_cast
    calc |(a : ℝ) + ξ * evalPoly1 ps ξ|
        ≤ |(a : ℝ)| + |ξ * evalPoly1 ps ξ| := abs_add_le _ _
      _ = |(a : ℝ)| + |ξ| * |evalPoly1 ps ξ| := by rw [abs_mul]
      _ ≤ |(a : ℝ)| + 1 * (poly1L1 ps : ℝ) := by
          have h1 : |ξ| * |evalPoly1 ps ξ| ≤ 1 * (poly1L1 ps : ℝ) :=
            mul_le_mul hξ ih (abs_nonneg _) zero_le_one
          linarith
      _ = |(a : ℝ)| + (poly1L1 ps : ℝ) := by ring

/-- One 3-component SOS factor `(D, p0, p1, p2)` representing `D * (v0*p0 + v1*p1 + v2*p2)^2`. -/
structure Factor1D where
  D : ℤ
  p0 : List ℤ
  p1 : List ℤ
  p2 : List ℤ
deriving Repr

/-- Accumulate the 6 symmetric polynomial entries `(s00, s11, s22, s01, s02, s12)` of a list of 1D factors. -/
def sumFactors1D (fs : List Factor1D) :
    List ℤ × List ℤ × List ℤ × List ℤ × List ℤ × List ℤ :=
  fs.foldl (fun (s00, s11, s22, s01, s02, s12) f =>
    (poly1Add s00 (poly1Scale f.D (poly1Mul f.p0 f.p0)),
     poly1Add s11 (poly1Scale f.D (poly1Mul f.p1 f.p1)),
     poly1Add s22 (poly1Scale f.D (poly1Mul f.p2 f.p2)),
     poly1Add s01 (poly1Scale f.D (poly1Mul f.p0 f.p1)),
     poly1Add s02 (poly1Scale f.D (poly1Mul f.p0 f.p2)),
     poly1Add s12 (poly1Scale f.D (poly1Mul f.p1 f.p2))))
    ([], [], [], [], [], [])

def quadFactors1D (fs : List Factor1D) (ξ v0 v1 v2 : ℝ) : ℝ :=
  match fs with
  | [] => 0
  | f :: rest =>
      (f.D : ℝ) * (v0 * evalPoly1 f.p0 ξ + v1 * evalPoly1 f.p1 ξ + v2 * evalPoly1 f.p2 ξ) ^ 2 +
      quadFactors1D rest ξ v0 v1 v2

lemma quadFactors1D_nonneg (fs : List Factor1D) (hD : fs.all (fun f => decide (0 ≤ f.D)) = true)
    (ξ v0 v1 v2 : ℝ) :
    0 ≤ quadFactors1D fs ξ v0 v1 v2 := by
  induction fs with
  | nil => simp [quadFactors1D]
  | cons f rest ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hD
    simp only [quadFactors1D]
    have hf : (0 : ℝ) ≤ (f.D : ℝ) := by exact_mod_cast hD.1
    exact add_nonneg (mul_nonneg hf (sq_nonneg _)) (ih hD.2)

lemma sumFactors1D_quad_aux (fs : List Factor1D)
    (a00 a11 a22 a01 a02 a12 : List ℤ) (ξ v0 v1 v2 : ℝ) :
    let res := fs.foldl (fun (s00, s11, s22, s01, s02, s12) f =>
      (poly1Add s00 (poly1Scale f.D (poly1Mul f.p0 f.p0)),
       poly1Add s11 (poly1Scale f.D (poly1Mul f.p1 f.p1)),
       poly1Add s22 (poly1Scale f.D (poly1Mul f.p2 f.p2)),
       poly1Add s01 (poly1Scale f.D (poly1Mul f.p0 f.p1)),
       poly1Add s02 (poly1Scale f.D (poly1Mul f.p0 f.p2)),
       poly1Add s12 (poly1Scale f.D (poly1Mul f.p1 f.p2))))
      (a00, a11, a22, a01, a02, a12)
    evalPoly1 res.1 ξ * v0 ^ 2 + evalPoly1 res.2.1 ξ * v1 ^ 2 + evalPoly1 res.2.2.1 ξ * v2 ^ 2 +
      2 * evalPoly1 res.2.2.2.1 ξ * v0 * v1 + 2 * evalPoly1 res.2.2.2.2.1 ξ * v0 * v2 +
      2 * evalPoly1 res.2.2.2.2.2 ξ * v1 * v2 =
    (evalPoly1 a00 ξ * v0 ^ 2 + evalPoly1 a11 ξ * v1 ^ 2 + evalPoly1 a22 ξ * v2 ^ 2 +
      2 * evalPoly1 a01 ξ * v0 * v1 + 2 * evalPoly1 a02 ξ * v0 * v2 +
      2 * evalPoly1 a12 ξ * v1 * v2) +
    quadFactors1D fs ξ v0 v1 v2 := by
  induction fs generalizing a00 a11 a22 a01 a02 a12 with
  | nil =>
    simp [quadFactors1D]
  | cons f rest ih =>
    simp only [List.foldl_cons, quadFactors1D]
    rw [ih]
    simp only [evalPoly1_add, evalPoly1_scale, evalPoly1_mul]
    ring

lemma sumFactors1D_quad (fs : List Factor1D) (ξ v0 v1 v2 : ℝ) :
    let res := sumFactors1D fs
    evalPoly1 res.1 ξ * v0 ^ 2 + evalPoly1 res.2.1 ξ * v1 ^ 2 + evalPoly1 res.2.2.1 ξ * v2 ^ 2 +
      2 * evalPoly1 res.2.2.2.1 ξ * v0 * v1 + 2 * evalPoly1 res.2.2.2.2.1 ξ * v0 * v2 +
      2 * evalPoly1 res.2.2.2.2.2 ξ * v1 * v2 =
    quadFactors1D fs ξ v0 v1 v2 := by
  have h := sumFactors1D_quad_aux fs [] [] [] [] [] [] ξ v0 v1 v2
  simpa [sumFactors1D, evalPoly1] using h

/-- Pure-kernel 1D Matrix-Lukács certificate structure (all entries integer-scaled by `scale > 0`). -/
structure LukacsCert1D where
  scale : ℤ           -- common positive scale `S` so true value = int_val / S
  r0_int : ℤ          -- target diagonal radius `r0 * S`
  rho_int : ℤ         -- Gershgorin absorption margin `ρ * S`
  eR_int : List ℤ     -- `eR(ξ) * S` in monomial basis of `ξ`
  eI_int : List ℤ     -- `eI(ξ) * S` in monomial basis of `ξ`
  fs0 : List Factor1D -- S0(ξ) * S (factors already include integer scaling)
  fs1 : List Factor1D -- S1(ξ) * S (multiplied by `1 - ξ^2`)
deriving Repr

/-- Pure-kernel Boolean verifier for `LukacsCert1D`. -/
def checkLukacsCert1D (c : LukacsCert1D) : Bool :=
  let w1 : List ℤ := [1, 0, -1]
  let (a00, a11, a22, a01, a02, a12) := sumFactors1D c.fs0
  let (b00, b11, b22, b01, b02, b12) := sumFactors1D c.fs1
  let s00 := poly1Add a00 (poly1Mul w1 b00)
  let s11 := poly1Add a11 (poly1Mul w1 b11)
  let s22 := poly1Add a22 (poly1Mul w1 b22)
  let s01 := poly1Add a01 (poly1Mul w1 b01)
  let s02 := poly1Add a02 (poly1Mul w1 b02)
  let s12 := poly1Add a12 (poly1Mul w1 b12)
  let d00 := poly1Sub [c.r0_int] s00
  let d11 := poly1Sub [c.r0_int] s11
  let d22 := poly1Sub [c.r0_int] s22
  let d01 := poly1Sub c.eR_int s01
  let d02 := poly1Sub c.eI_int s02
  let d12 := poly1Sub [] s12
  let l00 := poly1L1 d00
  let l11 := poly1L1 d11
  let l22 := poly1L1 d22
  let l01 := poly1L1 d01
  let l02 := poly1L1 d02
  let l12 := poly1L1 d12
  decide (0 < c.scale) &&
  decide (0 < c.r0_int + c.rho_int) &&
  c.fs0.all (fun f => decide (0 ≤ f.D)) &&
  c.fs1.all (fun f => decide (0 ≤ f.D)) &&
  decide (l00 + l01 + l02 ≤ c.rho_int) &&
  decide (l01 + l11 + l12 ≤ c.rho_int) &&
  decide (l02 + l12 + l22 ≤ c.rho_int)

/-- **Soundness of Pure-Kernel 1D Matrix-Lukács Certificate Checker.** -/
theorem checkLukacsCert1D_sound (c : LukacsCert1D) (hok : checkLukacsCert1D c = true)
    (ξ : ℝ) (hξ : |ξ| ≤ 1) :
    (evalPoly1 c.eR_int ξ / (c.scale : ℝ)) ^ 2 + (evalPoly1 c.eI_int ξ / (c.scale : ℝ)) ^ 2
    ≤ (((c.r0_int + c.rho_int : ℤ) : ℝ) / (c.scale : ℝ)) ^ 2 := by
  unfold checkLukacsCert1D at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨hS_pos, hr_pos⟩, hD0⟩, hD1⟩, hg0⟩, hg1⟩, hg2⟩
  have hS : (0 : ℝ) < (c.scale : ℝ) := by exact_mod_cast hS_pos
  have hrR : (0 : ℝ) < ((c.r0_int + c.rho_int : ℤ) : ℝ) := by exact_mod_cast hr_pos
  -- First prove the unscaled integer inequality: eR(ξ)^2 + eI(ξ)^2 ≤ (r0 + rho)^2
  suffices hunscaled :
      evalPoly1 c.eR_int ξ ^ 2 + evalPoly1 c.eI_int ξ ^ 2 ≤ ((c.r0_int + c.rho_int : ℤ) : ℝ) ^ 2 by
    rw [div_pow, div_pow, div_pow, ← add_div]
    exact div_le_div_of_nonneg_right hunscaled (sq_nonneg _)
  -- Set up polynomials
  set w1 : List ℤ := [1, 0, -1]
  have hw1 : evalPoly1 w1 ξ = 1 - ξ ^ 2 := by
    simp [w1, evalPoly1]; ring
  have hw1_nn : 0 ≤ 1 - ξ ^ 2 := by
    have hsq : ξ ^ 2 ≤ 1 := by
      have := sq_le_one_iff_abs_le_one ξ |>.mpr hξ; exact this
    linarith
  set A := sumFactors1D c.fs0
  set B := sumFactors1D c.fs1
  set s00 := poly1Add A.1 (poly1Mul w1 B.1)
  set s11 := poly1Add A.2.1 (poly1Mul w1 B.2.1)
  set s22 := poly1Add A.2.2.1 (poly1Mul w1 B.2.2.1)
  set s01 := poly1Add A.2.2.2.1 (poly1Mul w1 B.2.2.2.1)
  set s02 := poly1Add A.2.2.2.2.1 (poly1Mul w1 B.2.2.2.2.1)
  set s12 := poly1Add A.2.2.2.2.2 (poly1Mul w1 B.2.2.2.2.2)
  set d00 := poly1Sub [c.r0_int] s00
  set d11 := poly1Sub [c.r0_int] s11
  set d22 := poly1Sub [c.r0_int] s22
  set d01 := poly1Sub c.eR_int s01
  set d02 := poly1Sub c.eI_int s02
  set d12 := poly1Sub [] s12
  refine matrix3_schur_bound ((c.r0_int + c.rho_int : ℤ) : ℝ) (evalPoly1 c.eR_int ξ) (evalPoly1 c.eI_int ξ) hrR (fun v0 v1 v2 => ?_)
  have hQ0 := sumFactors1D_quad c.fs0 ξ v0 v1 v2
  have hQ1 := sumFactors1D_quad c.fs1 ξ v0 v1 v2
  have hident :
      ((c.r0_int + c.rho_int : ℤ) : ℝ) * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) +
        2 * v0 * (evalPoly1 c.eR_int ξ * v1 + evalPoly1 c.eI_int ξ * v2) =
      (quadFactors1D c.fs0 ξ v0 v1 v2 + (1 - ξ ^ 2) * quadFactors1D c.fs1 ξ v0 v1 v2) +
      ((c.rho_int : ℝ) * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) +
        (evalPoly1 d00 ξ * v0 ^ 2 + evalPoly1 d11 ξ * v1 ^ 2 + evalPoly1 d22 ξ * v2 ^ 2 +
         2 * evalPoly1 d01 ξ * v0 * v1 + 2 * evalPoly1 d02 ξ * v0 * v2 +
         2 * evalPoly1 d12 ξ * v1 * v2)) := by
    rw [← hQ0, ← hQ1]
    simp only [d00, d11, d22, d01, d02, d12, s00, s11, s22, s01, s02, s12,
               evalPoly1_sub, evalPoly1_add, evalPoly1_mul, hw1, evalPoly1, Int.cast_add]
    ring
  rw [hident]
  have hger := gershgorin3_nonneg (c.rho_int : ℝ)
    (evalPoly1 d00 ξ) (evalPoly1 d11 ξ) (evalPoly1 d22 ξ)
    (evalPoly1 d01 ξ) (evalPoly1 d02 ξ) (evalPoly1 d12 ξ) v0 v1 v2
    (by
      have h00 := abs_evalPoly1_le_l1 d00 ξ hξ
      have h01 := abs_evalPoly1_le_l1 d01 ξ hξ
      have h02 := abs_evalPoly1_le_l1 d02 ξ hξ
      have hg0R : (poly1L1 d00 : ℝ) + (poly1L1 d01 : ℝ) + (poly1L1 d02 : ℝ) ≤ (c.rho_int : ℝ) := by
        exact_mod_cast hg0
      linarith)
    (by
      have h01 := abs_evalPoly1_le_l1 d01 ξ hξ
      have h11 := abs_evalPoly1_le_l1 d11 ξ hξ
      have h12 := abs_evalPoly1_le_l1 d12 ξ hξ
      have hg1R : (poly1L1 d01 : ℝ) + (poly1L1 d11 : ℝ) + (poly1L1 d12 : ℝ) ≤ (c.rho_int : ℝ) := by
        exact_mod_cast hg1
      linarith)
    (by
      have h02 := abs_evalPoly1_le_l1 d02 ξ hξ
      have h12 := abs_evalPoly1_le_l1 d12 ξ hξ
      have h22 := abs_evalPoly1_le_l1 d22 ξ hξ
      have hg2R : (poly1L1 d02 : ℝ) + (poly1L1 d12 : ℝ) + (poly1L1 d22 : ℝ) ≤ (c.rho_int : ℝ) := by
        exact_mod_cast hg2
      linarith)
  exact add_nonneg
    (add_nonneg (quadFactors1D_nonneg c.fs0 hD0 ξ v0 v1 v2)
      (mul_nonneg hw1_nn (quadFactors1D_nonneg c.fs1 hD1 ξ v0 v1 v2)))
    hger

/-! ## Section 2: 2D Bivariate Exact Integer Polynomials `(tx, xi)` & Pure-Kernel Soundness -/

/-- A bivariate integer polynomial in `(tx, xi)` represented as a list of univariate polynomials in `xi`,
    where index `a` holds the coefficient polynomial of `tx^a`: `∑_a (evalPoly1 (p[a]) xi) * tx^a`. -/
abbrev Poly2D := List (List ℤ)

def evalPoly2 (p : Poly2D) (tx xi : ℝ) : ℝ :=
  match p with
  | [] => 0
  | c :: ps => evalPoly1 c xi + tx * evalPoly2 ps tx xi

def poly2Add : Poly2D → Poly2D → Poly2D
  | [], q => q
  | p, [] => p
  | a :: ps, b :: qs => poly1Add a b :: poly2Add ps qs

def poly2Sub (p q : Poly2D) : Poly2D :=
  poly2Add p (q.map (fun l => l.map (- ·)))

def poly2Scale (c : ℤ) (p : Poly2D) : Poly2D :=
  p.map (poly1Scale c)

def poly2Mul1 (q : List ℤ) (p : Poly2D) : Poly2D :=
  p.map (poly1Mul q)

def poly2Mul : Poly2D → Poly2D → Poly2D
  | [], _ => []
  | a :: ps, q => poly2Add (poly2Mul1 a q) ([] :: poly2Mul ps q)

def poly2L1 (p : Poly2D) : ℤ :=
  p.foldl (fun acc row => acc + poly1L1 row) 0

lemma evalPoly2_add (p q : Poly2D) (tx xi : ℝ) :
    evalPoly2 (poly2Add p q) tx xi = evalPoly2 p tx xi + evalPoly2 q tx xi := by
  induction p generalizing q with
  | nil => simp [poly2Add, evalPoly2]
  | cons a ps ih =>
    cases q with
    | nil => simp [poly2Add, evalPoly2]
    | cons b qs =>
      simp only [poly2Add, evalPoly2, evalPoly1_add, ih qs]; ring

lemma evalPoly2_scale (c : ℤ) (p : Poly2D) (tx xi : ℝ) :
    evalPoly2 (poly2Scale c p) tx xi = (c : ℝ) * evalPoly2 p tx xi := by
  induction p with
  | nil => simp [poly2Scale, evalPoly2]
  | cons a ps ih =>
    simp only [poly2Scale] at ih
    simp only [poly2Scale, List.map_cons, evalPoly2, evalPoly1_scale, ih]; ring

lemma evalPoly2_sub (p q : Poly2D) (tx xi : ℝ) :
    evalPoly2 (poly2Sub p q) tx xi = evalPoly2 p tx xi - evalPoly2 q tx xi := by
  have hneg1 : ∀ l : List ℤ, evalPoly1 (l.map (- ·)) xi = -evalPoly1 l xi := by
    intro l; induction l with
    | nil => simp [evalPoly1]
    | cons a ls ih => simp only [List.map_cons, evalPoly1, Int.cast_neg, ih]; ring
  have hneg2 : ∀ r : Poly2D, evalPoly2 (r.map (fun l => l.map (- ·))) tx xi = -evalPoly2 r tx xi := by
    intro r; induction r with
    | nil => simp [evalPoly2]
    | cons a rs ih => simp only [List.map_cons, evalPoly2, hneg1, ih]; ring
  rw [poly2Sub, evalPoly2_add, hneg2]; ring

lemma evalPoly2_mul1 (q : List ℤ) (p : Poly2D) (tx xi : ℝ) :
    evalPoly2 (poly2Mul1 q p) tx xi = evalPoly1 q xi * evalPoly2 p tx xi := by
  induction p with
  | nil => simp [poly2Mul1, evalPoly2]
  | cons a ps ih =>
    simp only [poly2Mul1] at ih
    simp only [poly2Mul1, List.map_cons, evalPoly2, evalPoly1_mul, ih]; ring

lemma evalPoly2_mul (p q : Poly2D) (tx xi : ℝ) :
    evalPoly2 (poly2Mul p q) tx xi = evalPoly2 p tx xi * evalPoly2 q tx xi := by
  induction p with
  | nil => simp [poly2Mul, evalPoly2]
  | cons a ps ih =>
    simp only [poly2Mul, evalPoly2_add, evalPoly2_mul1, evalPoly2, evalPoly1, ih]; ring

lemma poly2L1_fold (p : Poly2D) (acc : ℤ) :
    p.foldl (fun s r => s + poly1L1 r) acc = acc + p.foldl (fun s r => s + poly1L1 r) 0 := by
  induction p generalizing acc with
  | nil => simp
  | cons r ps ih =>
    simp only [List.foldl_cons, zero_add]
    rw [ih (acc + poly1L1 r), ih (poly1L1 r)]; ring

lemma abs_evalPoly2_le_l1 (p : Poly2D) (tx xi : ℝ) (htx : |tx| ≤ 1) (hxi : |xi| ≤ 1) :
    |evalPoly2 p tx xi| ≤ (poly2L1 p : ℝ) := by
  induction p with
  | nil => simp [evalPoly2, poly2L1]
  | cons r ps ih =>
    have hl1 : poly2L1 (r :: ps) = poly1L1 r + poly2L1 ps := by
      simp only [poly2L1, List.foldl_cons, zero_add]
      exact poly2L1_fold ps (poly1L1 r)
    rw [evalPoly2, hl1]
    push_cast
    have hr := abs_evalPoly1_le_l1 r xi hxi
    calc |evalPoly1 r xi + tx * evalPoly2 ps tx xi|
        ≤ |evalPoly1 r xi| + |tx * evalPoly2 ps tx xi| := abs_add_le _ _
      _ = |evalPoly1 r xi| + |tx| * |evalPoly2 ps tx xi| := by rw [abs_mul]
      _ ≤ (poly1L1 r : ℝ) + 1 * (poly2L1 ps : ℝ) := by
          have h1 : |tx| * |evalPoly2 ps tx xi| ≤ 1 * (poly2L1 ps : ℝ) :=
            mul_le_mul htx ih (abs_nonneg _) zero_le_one
          linarith
      _ = (poly1L1 r : ℝ) + (poly2L1 ps : ℝ) := by ring

structure Factor2D where
  D : ℤ
  p0 : Poly2D
  p1 : Poly2D
  p2 : Poly2D
deriving Repr

def sumFactors2D (fs : List Factor2D) :
    Poly2D × Poly2D × Poly2D × Poly2D × Poly2D × Poly2D :=
  fs.foldl (fun (s00, s11, s22, s01, s02, s12) f =>
    (poly2Add s00 (poly2Scale f.D (poly2Mul f.p0 f.p0)),
     poly2Add s11 (poly2Scale f.D (poly2Mul f.p1 f.p1)),
     poly2Add s22 (poly2Scale f.D (poly2Mul f.p2 f.p2)),
     poly2Add s01 (poly2Scale f.D (poly2Mul f.p0 f.p1)),
     poly2Add s02 (poly2Scale f.D (poly2Mul f.p0 f.p2)),
     poly2Add s12 (poly2Scale f.D (poly2Mul f.p1 f.p2))))
    ([], [], [], [], [], [])

def quadFactors2D (fs : List Factor2D) (tx xi v0 v1 v2 : ℝ) : ℝ :=
  match fs with
  | [] => 0
  | f :: rest =>
      (f.D : ℝ) * (v0 * evalPoly2 f.p0 tx xi + v1 * evalPoly2 f.p1 tx xi + v2 * evalPoly2 f.p2 tx xi) ^ 2 +
      quadFactors2D rest tx xi v0 v1 v2

lemma quadFactors2D_nonneg (fs : List Factor2D) (hD : fs.all (fun f => decide (0 ≤ f.D)) = true)
    (tx xi v0 v1 v2 : ℝ) :
    0 ≤ quadFactors2D fs tx xi v0 v1 v2 := by
  induction fs with
  | nil => simp [quadFactors2D]
  | cons f rest ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hD
    simp only [quadFactors2D]
    have hf : (0 : ℝ) ≤ (f.D : ℝ) := by exact_mod_cast hD.1
    exact add_nonneg (mul_nonneg hf (sq_nonneg _)) (ih hD.2)

lemma sumFactors2D_quad_aux (fs : List Factor2D)
    (a00 a11 a22 a01 a02 a12 : Poly2D) (tx xi v0 v1 v2 : ℝ) :
    let res := fs.foldl (fun (s00, s11, s22, s01, s02, s12) f =>
      (poly2Add s00 (poly2Scale f.D (poly2Mul f.p0 f.p0)),
       poly2Add s11 (poly2Scale f.D (poly2Mul f.p1 f.p1)),
       poly2Add s22 (poly2Scale f.D (poly2Mul f.p2 f.p2)),
       poly2Add s01 (poly2Scale f.D (poly2Mul f.p0 f.p1)),
       poly2Add s02 (poly2Scale f.D (poly2Mul f.p0 f.p2)),
       poly2Add s12 (poly2Scale f.D (poly2Mul f.p1 f.p2))))
      (a00, a11, a22, a01, a02, a12)
    evalPoly2 res.1 tx xi * v0 ^ 2 + evalPoly2 res.2.1 tx xi * v1 ^ 2 + evalPoly2 res.2.2.1 tx xi * v2 ^ 2 +
      2 * evalPoly2 res.2.2.2.1 tx xi * v0 * v1 + 2 * evalPoly2 res.2.2.2.2.1 tx xi * v0 * v2 +
      2 * evalPoly2 res.2.2.2.2.2 tx xi * v1 * v2 =
    (evalPoly2 a00 tx xi * v0 ^ 2 + evalPoly2 a11 tx xi * v1 ^ 2 + evalPoly2 a22 tx xi * v2 ^ 2 +
      2 * evalPoly2 a01 tx xi * v0 * v1 + 2 * evalPoly2 a02 tx xi * v0 * v2 +
      2 * evalPoly2 a12 tx xi * v1 * v2) +
    quadFactors2D fs tx xi v0 v1 v2 := by
  induction fs generalizing a00 a11 a22 a01 a02 a12 with
  | nil => simp [quadFactors2D]
  | cons f rest ih =>
    simp only [List.foldl_cons, quadFactors2D]
    rw [ih]
    simp only [evalPoly2_add, evalPoly2_scale, evalPoly2_mul]
    ring

lemma sumFactors2D_quad (fs : List Factor2D) (tx xi v0 v1 v2 : ℝ) :
    let res := sumFactors2D fs
    evalPoly2 res.1 tx xi * v0 ^ 2 + evalPoly2 res.2.1 tx xi * v1 ^ 2 + evalPoly2 res.2.2.1 tx xi * v2 ^ 2 +
      2 * evalPoly2 res.2.2.2.1 tx xi * v0 * v1 + 2 * evalPoly2 res.2.2.2.2.1 tx xi * v0 * v2 +
      2 * evalPoly2 res.2.2.2.2.2 tx xi * v1 * v2 =
    quadFactors2D fs tx xi v0 v1 v2 := by
  have h := sumFactors2D_quad_aux fs [] [] [] [] [] [] tx xi v0 v1 v2
  simpa [sumFactors2D, evalPoly2] using h

/-- Pure-kernel 2D Spherical-Cap Matrix-Putinar certificate structure.
    Weights `w1_poly` (representing `W1_scale * (1 - x^2 - z^2) ≥ 0`) and `w2_poly = [[1, 1]]` (`1 + xi ≥ 0`). -/
structure PutinarCert2D where
  scale : ℤ
  r0_int : ℤ
  rho_int : ℤ
  w1_poly : Poly2D    -- integer polynomial equal to `W1_mult * (1 - (sx*tx)^2 - (mid + half*xi)^2)`
  eR_int : Poly2D
  eI_int : Poly2D
  fs0 : List Factor2D
  fs1 : List Factor2D
  fs2 : List Factor2D
  fs3 : List Factor2D
deriving Repr

def checkPutinarCert2D (c : PutinarCert2D) : Bool :=
  let w2 : Poly2D := [[1, 1]]
  let w3 : Poly2D := poly2Mul w2 c.w1_poly
  let A := sumFactors2D c.fs0
  let B := sumFactors2D c.fs1
  let C := sumFactors2D c.fs2
  let D := sumFactors2D c.fs3
  let comb := fun (a b cc d : Poly2D) =>
    poly2Add (poly2Add (poly2Add a (poly2Mul c.w1_poly b)) (poly2Mul w2 cc)) (poly2Mul w3 d)
  let s00 := comb A.1 B.1 C.1 D.1
  let s11 := comb A.2.1 B.2.1 C.2.1 D.2.1
  let s22 := comb A.2.2.1 B.2.2.1 C.2.2.1 D.2.2.1
  let s01 := comb A.2.2.2.1 B.2.2.2.1 C.2.2.2.1 D.2.2.2.1
  let s02 := comb A.2.2.2.2.1 B.2.2.2.2.1 C.2.2.2.2.1 D.2.2.2.2.1
  let s12 := comb A.2.2.2.2.2 B.2.2.2.2.2 C.2.2.2.2.2 D.2.2.2.2.2
  let d00 := poly2Sub [[c.r0_int]] s00
  let d11 := poly2Sub [[c.r0_int]] s11
  let d22 := poly2Sub [[c.r0_int]] s22
  let d01 := poly2Sub c.eR_int s01
  let d02 := poly2Sub c.eI_int s02
  let d12 := poly2Sub [] s12
  let l00 := poly2L1 d00
  let l11 := poly2L1 d11
  let l22 := poly2L1 d22
  let l01 := poly2L1 d01
  let l02 := poly2L1 d02
  let l12 := poly2L1 d12
  decide (0 < c.scale) &&
  decide (0 < c.r0_int + c.rho_int) &&
  c.fs0.all (fun f => decide (0 ≤ f.D)) &&
  c.fs1.all (fun f => decide (0 ≤ f.D)) &&
  c.fs2.all (fun f => decide (0 ≤ f.D)) &&
  c.fs3.all (fun f => decide (0 ≤ f.D)) &&
  decide (l00 + l01 + l02 ≤ c.rho_int) &&
  decide (l01 + l11 + l12 ≤ c.rho_int) &&
  decide (l02 + l12 + l22 ≤ c.rho_int)

/-- **Soundness of Pure-Kernel 2D Spherical-Cap Matrix-Putinar Checker.** -/
theorem checkPutinarCert2D_sound (c : PutinarCert2D) (hok : checkPutinarCert2D c = true)
    (tx xi : ℝ) (htx : |tx| ≤ 1) (hxi : |xi| ≤ 1)
    (hw1_nn : 0 ≤ evalPoly2 c.w1_poly tx xi) :
    (evalPoly2 c.eR_int tx xi / (c.scale : ℝ)) ^ 2 + (evalPoly2 c.eI_int tx xi / (c.scale : ℝ)) ^ 2
    ≤ (((c.r0_int + c.rho_int : ℤ) : ℝ) / (c.scale : ℝ)) ^ 2 := by
  unfold checkPutinarCert2D at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨⟨hS_pos, hr_pos⟩, hD0⟩, hD1⟩, hD2⟩, hD3⟩, hg0⟩, hg1⟩, hg2⟩
  have hrR : (0 : ℝ) < ((c.r0_int + c.rho_int : ℤ) : ℝ) := by exact_mod_cast hr_pos
  suffices hunscaled :
      evalPoly2 c.eR_int tx xi ^ 2 + evalPoly2 c.eI_int tx xi ^ 2 ≤ ((c.r0_int + c.rho_int : ℤ) : ℝ) ^ 2 by
    rw [div_pow, div_pow, div_pow, ← add_div]
    exact div_le_div_of_nonneg_right hunscaled (sq_nonneg _)
  set w2 : Poly2D := [[1, 1]]
  set w3 : Poly2D := poly2Mul w2 c.w1_poly
  have hw2 : evalPoly2 w2 tx xi = 1 + xi := by simp [w2, evalPoly2, evalPoly1]
  have hw2_nn : 0 ≤ 1 + xi := by linarith [(abs_le.mp hxi).1]
  have hw3 : evalPoly2 w3 tx xi = (1 + xi) * evalPoly2 c.w1_poly tx xi := by
    rw [evalPoly2_mul, hw2]
  have hw3_nn : 0 ≤ evalPoly2 w3 tx xi := by rw [hw3]; exact mul_nonneg hw2_nn hw1_nn
  set A := sumFactors2D c.fs0
  set B := sumFactors2D c.fs1
  set C := sumFactors2D c.fs2
  set D := sumFactors2D c.fs3
  let comb := fun (a b cc d : Poly2D) =>
    poly2Add (poly2Add (poly2Add a (poly2Mul c.w1_poly b)) (poly2Mul w2 cc)) (poly2Mul w3 d)
  set d00 := poly2Sub [[c.r0_int]] (comb A.1 B.1 C.1 D.1)
  set d11 := poly2Sub [[c.r0_int]] (comb A.2.1 B.2.1 C.2.1 D.2.1)
  set d22 := poly2Sub [[c.r0_int]] (comb A.2.2.1 B.2.2.1 C.2.2.1 D.2.2.1)
  set d01 := poly2Sub c.eR_int (comb A.2.2.2.1 B.2.2.2.1 C.2.2.2.1 D.2.2.2.1)
  set d02 := poly2Sub c.eI_int (comb A.2.2.2.2.1 B.2.2.2.2.1 C.2.2.2.2.1 D.2.2.2.2.1)
  set d12 := poly2Sub [] (comb A.2.2.2.2.2 B.2.2.2.2.2 C.2.2.2.2.2 D.2.2.2.2.2)
  refine matrix3_schur_bound ((c.r0_int + c.rho_int : ℤ) : ℝ)
    (evalPoly2 c.eR_int tx xi) (evalPoly2 c.eI_int tx xi) hrR (fun v0 v1 v2 => ?_)
  have hQ0 := sumFactors2D_quad c.fs0 tx xi v0 v1 v2
  have hQ1 := sumFactors2D_quad c.fs1 tx xi v0 v1 v2
  have hQ2 := sumFactors2D_quad c.fs2 tx xi v0 v1 v2
  have hQ3 := sumFactors2D_quad c.fs3 tx xi v0 v1 v2
  have hident :
      ((c.r0_int + c.rho_int : ℤ) : ℝ) * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) +
        2 * v0 * (evalPoly2 c.eR_int tx xi * v1 + evalPoly2 c.eI_int tx xi * v2) =
      (quadFactors2D c.fs0 tx xi v0 v1 v2 +
       evalPoly2 c.w1_poly tx xi * quadFactors2D c.fs1 tx xi v0 v1 v2 +
       (1 + xi) * quadFactors2D c.fs2 tx xi v0 v1 v2 +
       evalPoly2 w3 tx xi * quadFactors2D c.fs3 tx xi v0 v1 v2) +
      ((c.rho_int : ℝ) * (v0 ^ 2 + v1 ^ 2 + v2 ^ 2) +
        (evalPoly2 d00 tx xi * v0 ^ 2 + evalPoly2 d11 tx xi * v1 ^ 2 + evalPoly2 d22 tx xi * v2 ^ 2 +
         2 * evalPoly2 d01 tx xi * v0 * v1 + 2 * evalPoly2 d02 tx xi * v0 * v2 +
         2 * evalPoly2 d12 tx xi * v1 * v2)) := by
    rw [← hQ0, ← hQ1, ← hQ2, ← hQ3]
    simp only [d00, d11, d22, d01, d02, d12, comb,
               evalPoly2_sub, evalPoly2_add, evalPoly2_mul, hw2, evalPoly2, evalPoly1, Int.cast_add]
    ring
  rw [hident]
  have hger := gershgorin3_nonneg (c.rho_int : ℝ)
    (evalPoly2 d00 tx xi) (evalPoly2 d11 tx xi) (evalPoly2 d22 tx xi)
    (evalPoly2 d01 tx xi) (evalPoly2 d02 tx xi) (evalPoly2 d12 tx xi) v0 v1 v2
    (by
      have h00 := abs_evalPoly2_le_l1 d00 tx xi htx hxi
      have h01 := abs_evalPoly2_le_l1 d01 tx xi htx hxi
      have h02 := abs_evalPoly2_le_l1 d02 tx xi htx hxi
      have hg0R : (poly2L1 d00 : ℝ) + (poly2L1 d01 : ℝ) + (poly2L1 d02 : ℝ) ≤ (c.rho_int : ℝ) := by
        exact_mod_cast hg0
      linarith)
    (by
      have h01 := abs_evalPoly2_le_l1 d01 tx xi htx hxi
      have h11 := abs_evalPoly2_le_l1 d11 tx xi htx hxi
      have h12 := abs_evalPoly2_le_l1 d12 tx xi htx hxi
      have hg1R : (poly2L1 d01 : ℝ) + (poly2L1 d11 : ℝ) + (poly2L1 d12 : ℝ) ≤ (c.rho_int : ℝ) := by
        exact_mod_cast hg1
      linarith)
    (by
      have h02 := abs_evalPoly2_le_l1 d02 tx xi htx hxi
      have h12 := abs_evalPoly2_le_l1 d12 tx xi htx hxi
      have h22 := abs_evalPoly2_le_l1 d22 tx xi htx hxi
      have hg2R : (poly2L1 d02 : ℝ) + (poly2L1 d12 : ℝ) + (poly2L1 d22 : ℝ) ≤ (c.rho_int : ℝ) := by
        exact_mod_cast hg2
      linarith)
  exact add_nonneg
    (add_nonneg
      (add_nonneg
        (add_nonneg (quadFactors2D_nonneg c.fs0 hD0 tx xi v0 v1 v2)
          (mul_nonneg hw1_nn (quadFactors2D_nonneg c.fs1 hD1 tx xi v0 v1 v2)))
        (mul_nonneg hw2_nn (quadFactors2D_nonneg c.fs2 hD2 tx xi v0 v1 v2)))
      (mul_nonneg hw3_nn (quadFactors2D_nonneg c.fs3 hD3 tx xi v0 v1 v2)))
    hger

end SphericalCapBeamforming

end
