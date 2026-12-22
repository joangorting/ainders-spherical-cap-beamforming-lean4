module

public import SphericalCapBeamforming.PolyKernel
public import SphericalCapBeamforming.QInt

@[expose] public section

namespace SphericalCapBeamforming

open scoped BigOperators ComplexConjugate

/-!
# End-to-End Bridge from Exact Harmonics & Modal Enclosures to `dual_kernel_df_ceiling`

Connects explicit exact-rational (`QInt`) dual-kernel coefficients `(c_R, c_I)`, outward-rounded
modal enclosures `(b_R, b_I, b_err)`, exact Legendre polynomials `P_l(z)`, exact rational
`y`-even harmonics `U_{l,m}(x, z)` (with kernel-verified addition identity), and pure-kernel
polynomial SOS certificates directly into `Core.dual_kernel_df_ceiling`.
-/

/-- Exact Legendre polynomial `P_l(z)` defined by the standard three-term recurrence. -/
noncomputable def legendreP : ℕ → ℝ → ℝ
  | 0, _ => 1
  | 1, z => z
  | l + 2, z =>
      ((2 * (l + 1) + 1 : ℝ) / ((l + 1) + 1 : ℝ)) * z * legendreP (l + 1) z -
      (((l + 1 : ℕ) : ℝ) / ((l + 1) + 1 : ℝ)) * legendreP l z

/-- Safe list lookup returning `QInt.zero` out of bounds. -/
def getQ (xs : List QInt) (i : ℕ) : QInt := xs.getD i QInt.zero

/-- Multiply `(r + i * I)` by `I ^ k` in exact `QInt × QInt`. -/
def mulIpow (k : ℕ) (r i : QInt) : QInt × QInt :=
  match k % 4 with
  | 0 => (r, i)
  | 1 => (i.neg, r)
  | 2 => (r.neg, i.neg)
  | _ => (i, r.neg)

lemma mulIpow_spec (k : ℕ) (r i : QInt) :
    Complex.I ^ k * ((r.toReal : ℂ) + (i.toReal : ℂ) * Complex.I) =
      (((mulIpow k r i).1.toReal : ℂ) + ((mulIpow k r i).2.toReal : ℂ) * Complex.I) := by
  have hdiv : k = 4 * (k / 4) + k % 4 := (Nat.div_add_mod k 4).symm
  have hpow : Complex.I ^ k = Complex.I ^ (k % 4) := by
    conv_lhs => rw [hdiv, pow_add, pow_mul]
    have hi4 : Complex.I ^ 4 = 1 := by
      have : Complex.I ^ 4 = (Complex.I ^ 2) ^ 2 := by ring
      rw [this, Complex.I_sq]; norm_num
    rw [hi4, one_pow, one_mul]
  rw [hpow]
  have hlt : k % 4 < 4 := Nat.mod_lt k (by omega)
  unfold mulIpow
  set m := k % 4
  interval_cases m
  · simp
  · simp only [pow_one, QInt.toReal_neg, Complex.ofReal_neg]
    ring_nf; rw [Complex.I_sq]; ring
  · simp only [Complex.I_sq, QInt.toReal_neg, Complex.ofReal_neg]; ring
  · have hi3 : Complex.I ^ 3 = -Complex.I := by
      calc Complex.I ^ 3 = Complex.I ^ 2 * Complex.I := by ring
        _ = -Complex.I := by rw [Complex.I_sq]; ring
    simp only [hi3, QInt.toReal_neg, Complex.ofReal_neg]
    ring_nf; rw [Complex.I_sq]; ring

lemma norm_sq_real_add_imag (a b : ℝ) :
    ‖(a : ℂ) + (b : ℂ) * Complex.I‖ ^ 2 = a ^ 2 + b ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply]; simp [sq]

lemma norm_real_add_imag_le (a b : ℝ) :
    ‖(a : ℂ) + (b : ℂ) * Complex.I‖ ≤ |a| + |b| := by
  calc ‖(a : ℂ) + (b : ℂ) * Complex.I‖
      ≤ ‖(a : ℂ)‖ + ‖(b : ℂ) * Complex.I‖ := norm_add_le _ _
    _ = |a| + |b| := by simp [Complex.norm_real, Real.norm_eq_abs]

lemma checkLukacsCert1D_scale_pos (c : LukacsCert1D) (h : checkLukacsCert1D c = true) :
    0 < c.scale ∧ 0 < c.r0_int + c.rho_int := by
  unfold checkLukacsCert1D at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1.1, h.1.1.1.1.1.2⟩

lemma checkPutinarCert2D_scale_pos (c : PutinarCert2D) (h : checkPutinarCert2D c = true) :
    0 < c.scale ∧ 0 < c.r0_int + c.rho_int := by
  unfold checkPutinarCert2D at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1.1.1.1, h.1.1.1.1.1.1.1.2⟩

/-! ## Exact 1D `QInt` Polynomial Operations -/

noncomputable def evalPolyQ : List QInt → ℝ → ℝ
  | [], _ => 0
  | a :: rest, x => a.toReal + x * evalPolyQ rest x

def polyQAdd : List QInt → List QInt → List QInt
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => x.add y :: polyQAdd xs ys

def polyQScale (c : QInt) : List QInt → List QInt
  | [] => []
  | a :: rest => c.mul a :: polyQScale c rest

def polyQMul : List QInt → List QInt → List QInt
  | [], _ => []
  | a :: rest, q => polyQAdd (polyQScale a q) (QInt.zero :: polyQMul rest q)

def polyQL1 : List QInt → QInt
  | [] => QInt.zero
  | a :: rest => a.abs.add (polyQL1 rest)

/-- Substitute `z = mid + half * ξ` into `p(z)` in exact `QInt[ξ]`. -/
def polyQSubLin : List QInt → QInt → QInt → List QInt
  | [], _, _ => []
  | a :: rest, mid, half =>
      polyQAdd [a] (polyQMul [mid, half] (polyQSubLin rest mid half))

/-- Exact rational Legendre polynomial `P_l(z)` in monomial basis `1, z, z^2, ...`. -/
def legendrePolyQ : ℕ → List QInt
  | 0 => [QInt.one]
  | 1 => [QInt.zero, QInt.one]
  | l + 2 =>
      let c1 := QInt.mkQ (2 * (l + 1) + 1 : ℤ) ((l + 1) + 1)
      let c2 := QInt.mkQ (-(l + 1 : ℤ)) ((l + 1) + 1)
      polyQAdd (polyQScale c1 (QInt.zero :: legendrePolyQ (l + 1))) (polyQScale c2 (legendrePolyQ l))

lemma evalPolyQ_add (p q : List QInt) (x : ℝ) :
    evalPolyQ (polyQAdd p q) x = evalPolyQ p x + evalPolyQ q x := by
  induction p generalizing q with
  | nil => simp [polyQAdd, evalPolyQ]
  | cons a ps ih =>
    cases q with
    | nil => simp [polyQAdd, evalPolyQ]
    | cons b qs =>
      simp only [polyQAdd, evalPolyQ, QInt.toReal_add, ih qs]; ring

lemma evalPolyQ_scale (c : QInt) (p : List QInt) (x : ℝ) :
    evalPolyQ (polyQScale c p) x = c.toReal * evalPolyQ p x := by
  induction p with
  | nil => simp [polyQScale, evalPolyQ]
  | cons a ps ih =>
    simp only [polyQScale, evalPolyQ, QInt.toReal_mul, ih]; ring

lemma evalPolyQ_mul (p q : List QInt) (x : ℝ) :
    evalPolyQ (polyQMul p q) x = evalPolyQ p x * evalPolyQ q x := by
  induction p with
  | nil => simp [polyQMul, evalPolyQ]
  | cons a ps ih =>
    simp only [polyQMul, evalPolyQ_add, evalPolyQ_scale, evalPolyQ, QInt.toReal_zero, ih]; ring

lemma evalPolyQ_subLin (p : List QInt) (mid half : QInt) (ξ : ℝ) :
    evalPolyQ (polyQSubLin p mid half) ξ = evalPolyQ p (mid.toReal + half.toReal * ξ) := by
  induction p with
  | nil => simp [polyQSubLin, evalPolyQ]
  | cons a ps ih =>
    simp only [polyQSubLin, evalPolyQ_add, evalPolyQ_mul, evalPolyQ, ih]; ring

lemma evalPolyQ_legendrePolyQ (l : ℕ) (z : ℝ) :
    evalPolyQ (legendrePolyQ l) z = legendreP l z := by
  induction l using Nat.strong_induction_on with
  | ind n ih =>
    match n with
    | 0 => simp [legendrePolyQ, evalPolyQ, QInt.toReal_one, legendreP]
    | 1 => simp [legendrePolyQ, evalPolyQ, QInt.toReal_zero, QInt.toReal_one, legendreP]
    | k + 2 =>
      simp only [legendrePolyQ, evalPolyQ_add, evalPolyQ_scale, evalPolyQ, QInt.toReal_zero,
                 legendreP]
      rw [QInt.toReal_mkQ _ _ (by omega), QInt.toReal_mkQ _ _ (by omega)]
      rw [ih (k + 1) (by omega), ih k (by omega)]
      push_cast; ring

lemma polyQL1_nonneg (p : List QInt) : 0 ≤ (polyQL1 p).toReal := by
  induction p with
  | nil => simp [polyQL1, QInt.toReal_zero]
  | cons a ps ih =>
    simp only [polyQL1, QInt.toReal_add, QInt.toReal_abs]
    exact add_nonneg (abs_nonneg _) ih

lemma evalPolyQ_eq_zero_of_l1_zero (p : List QInt) (h : (polyQL1 p).toReal = 0) (x : ℝ) :
    evalPolyQ p x = 0 := by
  induction p with
  | nil => simp [evalPolyQ]
  | cons a ps ih =>
    simp only [polyQL1, QInt.toReal_add, QInt.toReal_abs] at h
    have ha : |a.toReal| = 0 := by linarith [abs_nonneg a.toReal, polyQL1_nonneg ps]
    have hps : (polyQL1 ps).toReal = 0 := by linarith [abs_nonneg a.toReal, polyQL1_nonneg ps]
    have ha0 : a.toReal = 0 := abs_eq_zero.mp ha
    simp only [evalPolyQ, ha0, ih hps]; ring

lemma abs_evalPolyQ_le_l1 (p : List QInt) (x : ℝ) (hx : |x| ≤ 1) :
    |evalPolyQ p x| ≤ (polyQL1 p).toReal := by
  induction p with
  | nil => simp [evalPolyQ, polyQL1, QInt.toReal_zero]
  | cons a ps ih =>
    simp only [evalPolyQ, polyQL1, QInt.toReal_add, QInt.toReal_abs]
    have h1 : |a.toReal + x * evalPolyQ ps x| ≤ |a.toReal| + |x| * |evalPolyQ ps x| := by
      calc |a.toReal + x * evalPolyQ ps x|
          ≤ |a.toReal| + |x * evalPolyQ ps x| := abs_add_le _ _
        _ = |a.toReal| + |x| * |evalPolyQ ps x| := by rw [abs_mul]
    have h2 : |x| * |evalPolyQ ps x| ≤ 1 * (polyQL1 ps).toReal :=
      mul_le_mul hx ih (abs_nonneg _) zero_le_one
    linarith

lemma evalPolyQ_intDiv (p : List ℤ) (S : ℤ) (hS : 0 < S) (ξ : ℝ) :
    evalPolyQ (p.map (fun (x : ℤ) => QInt.mkQ x S.natAbs)) ξ = evalPoly1 p ξ / (S : ℝ) := by
  have hS_nat : 0 < S.natAbs := Int.natAbs_pos.mpr (ne_of_gt hS)
  have hS_eq : (S.natAbs : ℝ) = (S : ℝ) := by
    have h1 : ((S.natAbs : ℤ) : ℝ) = (S : ℝ) := by rw [Int.natAbs_of_nonneg (le_of_lt hS)]
    simpa using h1
  have hS_ne : (S : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hS
  induction p with
  | nil => simp [evalPolyQ, evalPoly1]
  | cons a ps ih =>
    simp only [List.map_cons, evalPolyQ, evalPoly1, QInt.toReal_mkQ _ _ hS_nat, hS_eq]
    rw [ih]; field_simp [hS_ne]

lemma evalPolyQ_neg (p : List QInt) (ξ : ℝ) :
    evalPolyQ (p.map QInt.neg) ξ = -evalPolyQ p ξ := by
  induction p with
  | nil => simp [evalPolyQ]
  | cons a ps ih =>
    simp only [List.map_cons, evalPolyQ, QInt.toReal_neg, ih]; ring

/-! ## 1D End-to-End Broadside Checker & Theorem -/

def buildResidual1DStep (bR bI cR cI : List QInt)
    (acc : List QInt × List QInt) (l : ℕ) : List QInt × List QInt :=
  let (wr0, wi0) := mulIpow l (getQ bR l) (getQ bI l)
  let fac := QInt.ofNat (2 * l + 1)
  let wr := fac.mul wr0
  let wi := fac.mul wi0
  let dr := QInt.one.sub (getQ cR l)
  let di := (getQ cI l).neg
  let ar := (wr.mul dr).sub (wi.mul di)
  let ai := (wr.mul di).add (wi.mul dr)
  let P_l := legendrePolyQ l
  (polyQAdd acc.1 (polyQScale ar P_l), polyQAdd acc.2 (polyQScale ai P_l))

def buildResidual1DQ (L : ℕ) (c0 : QInt) (bR bI cR cI : List QInt) : List QInt × List QInt :=
  let two := QInt.ofNat 2
  let mid := (QInt.one.add c0).div two
  let half := (QInt.one.sub c0).div two
  let (eRz, eIz) := (List.range (L + 1)).foldl (buildResidual1DStep bR bI cR cI) ([], [])
  (polyQSubLin eRz mid half, polyQSubLin eIz mid half)

lemma eval_buildResidual1DQ (L : ℕ) (c0 : QInt) (hc0 : c0.toReal < 1)
    (bR bI cR cI : List QInt) (z : ℝ) :
    let res := buildResidual1DQ L c0 bR bI cR cI
    let ξ := (2 * z - (1 + c0.toReal)) / (1 - c0.toReal)
    (evalPolyQ res.1 ξ : ℂ) + (evalPolyQ res.2 ξ : ℂ) * Complex.I =
      ∑ l : Fin (L + 1),
        ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I) *
        (1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)) *
        (legendreP (l : ℕ) z : ℂ) := by
  intro res ξ
  have h1m : (1 : ℝ) - c0.toReal ≠ 0 := by linarith
  have h2ne : (QInt.ofNat 2).toReal ≠ 0 := by simp [QInt.toReal_ofNat]
  have hz_eq : ((QInt.one.add c0).div (QInt.ofNat 2)).toReal +
               ((QInt.one.sub c0).div (QInt.ofNat 2)).toReal * ξ = z := by
    rw [QInt.toReal_div _ _ h2ne, QInt.toReal_div _ _ h2ne,
        QInt.toReal_add, QInt.toReal_sub, QInt.toReal_one, QInt.toReal_ofNat]
    simp only [ξ]; push_cast; field_simp [h1m]; ring
  have hfold : ∀ (ls : List ℕ) (aR aI : List QInt),
      let p := ls.foldl (buildResidual1DStep bR bI cR cI) (aR, aI)
      (evalPolyQ p.1 z : ℂ) + (evalPolyQ p.2 z : ℂ) * Complex.I =
        ((evalPolyQ aR z : ℂ) + (evalPolyQ aI z : ℂ) * Complex.I) +
        (ls.map (fun (l : ℕ) =>
          ((2 * l + 1 : ℝ) : ℂ) * Complex.I ^ l *
          (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I) *
          (1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)) *
          (legendreP l z : ℂ))).sum := by
    intro ls
    induction ls with
    | nil => intro aR aI; simp
    | cons l rest ih =>
      intro aR aI
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      rw [ih]
      simp only [buildResidual1DStep, evalPolyQ_add, evalPolyQ_scale, evalPolyQ_legendrePolyQ]
      have hI := mulIpow_spec l (getQ bR l) (getQ bI l)
      set w0 := mulIpow l (getQ bR l) (getQ bI l)
      have hterm :
          (((QInt.ofNat (2 * l + 1)).mul w0.1).mul (QInt.one.sub (getQ cR l)) |>.sub
            (((QInt.ofNat (2 * l + 1)).mul w0.2).mul (getQ cI l).neg)).toReal * legendreP l z +
          ((((QInt.ofNat (2 * l + 1)).mul w0.1).mul (getQ cI l).neg |>.add
            (((QInt.ofNat (2 * l + 1)).mul w0.2).mul (QInt.one.sub (getQ cR l)))).toReal * legendreP l z : ℝ) * Complex.I =
          ((2 * l + 1 : ℝ) : ℂ) * Complex.I ^ l *
            (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I) *
            (1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)) *
            (legendreP l z : ℂ) := by
        rw [mul_assoc ((2 * l + 1 : ℝ) : ℂ), hI]
        simp only [QInt.toReal_sub, QInt.toReal_add, QInt.toReal_mul, QInt.toReal_neg,
                   QInt.toReal_one, QInt.toReal_ofNat]
        push_cast; ring_nf; rw [Complex.I_sq]; ring
      push_cast at hterm ⊢
      calc _ = ((evalPolyQ aR z : ℂ) + (evalPolyQ aI z : ℂ) * Complex.I) +
               ((((QInt.ofNat (2 * l + 1)).mul w0.1).mul (QInt.one.sub (getQ cR l)) |>.sub
                  (((QInt.ofNat (2 * l + 1)).mul w0.2).mul (getQ cI l).neg)).toReal * (legendreP l z : ℂ) +
                ((((QInt.ofNat (2 * l + 1)).mul w0.1).mul (getQ cI l).neg |>.add
                  (((QInt.ofNat (2 * l + 1)).mul w0.2).mul (QInt.one.sub (getQ cR l)))).toReal * (legendreP l z : ℂ)) * Complex.I) +
               (List.map _ rest).sum := by ring
        _ = _ := by rw [hterm]; ring
  have h1 := hfold (List.range (L + 1)) [] []
  simp only [res, buildResidual1DQ, evalPolyQ_subLin, hz_eq]
  rw [h1]
  simp only [evalPolyQ, Complex.ofReal_zero, zero_mul, add_zero, zero_add]
  have hrange : List.range (L + 1) = (List.finRange (L + 1)).map (fun (l : Fin (L + 1)) => (l : ℕ)) := by
    apply List.ext_getElem <;> simp
  rw [hrange, List.map_map, ← Fin.sum_univ_def]
  rfl

def checkEndToEnd1D (L N : ℕ) (c0 γ₀ s_ub epsL err_round DF_UB : QInt)
    (bR bI bErr cR cI : List QInt) (cert : LukacsCert1D) : Bool :=
  let two := QInt.ofNat 2
  let mid := (QInt.one.add c0).div two
  let half := (QInt.one.sub c0).div two
  let res := buildResidual1DQ L c0 bR bI cR cI
  let eR_q : List QInt := cert.eR_int.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs)
  let eI_q : List QInt := cert.eI_int.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs)
  let diffR := polyQAdd res.1 (eR_q.map QInt.neg)
  let diffI := polyQAdd res.2 (eI_q.map QInt.neg)
  let round_ok : Bool := QInt.leB ((polyQL1 diffR).add (polyQL1 diffI)) err_round
  let d_coeff : QInt := (List.range (L + 1)).foldl (fun (acc : QInt) (l : ℕ) =>
    let M_l := polyQL1 (polyQSubLin (legendrePolyQ l) mid half)
    let term := (QInt.ofNat (2 * l + 1)).mul
      (((QInt.one.sub (getQ cR l)).abs.add (getQ cI l).abs).mul ((getQ bErr l).mul M_l))
    acc.add term) QInt.zero
  let q_norm2 : QInt := (List.range (L + 1)).foldl (fun (acc : QInt) (l : ℕ) =>
    let cr := getQ cR l
    let ci := getQ cI l
    let term := (QInt.ofNat (2 * l + 1)).mul ((cr.mul cr).add (ci.mul ci))
    acc.add term) QInt.zero
  let r_lean : QInt := QInt.mkQ (cert.r0_int + cert.rho_int) cert.scale.natAbs
  let R_tot : QInt := ((r_lean.add err_round).add epsL).add d_coeff
  let bracket : QInt := QInt.one.sub (s_ub.mul R_tot)
  QInt.ltB c0 QInt.one &&
  checkLukacsCert1D cert &&
  QInt.ltB QInt.zero γ₀ &&
  QInt.leB QInt.zero s_ub &&
  QInt.leB QInt.zero epsL &&
  QInt.leB QInt.zero err_round &&
  (List.range (L + 1)).all (fun (l : ℕ) => QInt.leB QInt.zero (getQ bErr l)) &&
  round_ok &&
  QInt.leB ((QInt.ofNat N).div γ₀) (s_ub.mul s_ub) &&
  QInt.ltB QInt.zero q_norm2 &&
  QInt.ltB QInt.zero bracket &&
  QInt.leB (q_norm2.div (bracket.mul bracket)) DF_UB

lemma foldl_qint_add_toReal {α : Type*} (f : α → QInt) (ls : List α) (acc : QInt) :
    (ls.foldl (fun (s : QInt) (a : α) => s.add (f a)) acc).toReal =
      acc.toReal + (ls.map (fun a => (f a).toReal)).sum := by
  induction ls generalizing acc with
  | nil => simp
  | cons a rest ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih, QInt.toReal_add]; ring

lemma list_range_sum_fin {β : Type*} [AddCommMonoid β] (n : ℕ) (f : ℕ → β) :
    ((List.range n).map f).sum = ∑ l : Fin n, f (l : ℕ) := by
  have hrange : List.range n = (List.finRange n).map (fun (l : Fin n) => (l : ℕ)) := by
    apply List.ext_getElem <;> simp
  rw [hrange, List.map_map, ← Fin.sum_univ_def]
  rfl

/-- **End-to-End 1D Broadside Directivity-Factor Ceiling Theorem.**
Directly invokes `Core.dual_kernel_df_ceiling` and `PolyKernel.checkLukacsCert1D_sound` inside
Lean's pure kernel (`by decide`, zero `native_decide`, zero `sorry`). -/
theorem endToEnd1D_df_ceiling
    (L N : ℕ) (c0 γ₀ s_ub epsL err_round DF_UB : QInt)
    (bR bI bErr cR cI : List QInt) (cert : LukacsCert1D)
    (hcheck : checkEndToEnd1D L N c0 γ₀ s_ub epsL err_round DF_UB bR bI bErr cR cI cert = true)
    (r_z : Fin N → ℝ)
    (h_cap : ∀ j : Fin N, c0.toReal ≤ r_z j ∧ r_z j ≤ 1)
    (w d : Fin N → ℂ)
    (b_true : Fin (L + 1) → ℂ)
    (h_b_enc : ∀ l : Fin (L + 1),
      ‖b_true l - (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I)‖ ≤
        (getQ bErr l).toReal)
    (h_tail : ∀ j : Fin N,
      ‖d j - ∑ l : Fin (L + 1), ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        b_true l * (legendreP (l : ℕ) (r_z j) : ℂ)‖ ≤ epsL.toReal)
    (h_dist : ∑ j : Fin N, conj (w j) * d j = 1)
    (h_wng : ∑ j : Fin N, ‖w j‖ ^ 2 ≤ 1 / γ₀.toReal)
    (P_diff : ℝ)
    (h_parseval :
      ∑ l : Fin (L + 1), (1 / (2 * (l : ℕ) + 1 : ℝ)) * ‖Complex.I ^ (l : ℕ) * b_true l‖ ^ 2 *
        ‖∑ j : Fin N, conj (w j) *
          ((legendreP (l : ℕ) (r_z j) / (1 / (2 * (l : ℕ) + 1 : ℝ)) : ℝ) : ℂ)‖ ^ 2 ≤ P_diff) :
    1 / P_diff ≤ DF_UB.toReal := by
  unfold checkEndToEnd1D at hcheck
  simp only [Bool.and_eq_true, List.all_eq_true] at hcheck
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hc0_lt, hcert⟩, hγ0_pos⟩, hs_nn⟩, heps_nn⟩, herr_nn⟩, hbErr_nn'⟩,
    hround⟩, hs_ub⟩, hQ_pos⟩, hbr_pos⟩, hDF⟩ := hcheck
  obtain ⟨hS_pos, hr_sum_pos⟩ := checkLukacsCert1D_scale_pos cert hcert
  have hc0R : c0.toReal < 1 := by simpa [QInt.toReal_one] using QInt.ltB_sound hc0_lt
  have hγ0R : 0 < γ₀.toReal := by simpa [QInt.toReal_zero] using QInt.ltB_sound hγ0_pos
  have hs_nnR : 0 ≤ s_ub.toReal := by simpa [QInt.toReal_zero] using QInt.leB_sound hs_nn
  have heps_nnR : 0 ≤ epsL.toReal := by simpa [QInt.toReal_zero] using QInt.leB_sound heps_nn
  have herr_nnR : 0 ≤ err_round.toReal := by simpa [QInt.toReal_zero] using QInt.leB_sound herr_nn
  have hbErr_nn : ∀ l : Fin (L + 1), 0 ≤ (getQ bErr l).toReal := fun l => by
    simpa [QInt.toReal_zero] using QInt.leB_sound (hbErr_nn' (l : ℕ) (List.mem_range.mpr l.isLt))
  have h2ne : (QInt.ofNat 2).toReal ≠ 0 := by simp [QInt.toReal_ofNat]
  set mid := (QInt.one.add c0).div (QInt.ofNat 2)
  set half := (QInt.one.sub c0).div (QInt.ofNat 2)
  set d_coeff := (List.range (L + 1)).foldl (fun (acc : QInt) (l : ℕ) =>
    let M_l := polyQL1 (polyQSubLin (legendrePolyQ l) mid half)
    let term := (QInt.ofNat (2 * l + 1)).mul
      (((QInt.one.sub (getQ cR l)).abs.add (getQ cI l).abs).mul ((getQ bErr l).mul M_l))
    acc.add term) QInt.zero
  set q_norm2 := (List.range (L + 1)).foldl (fun (acc : QInt) (l : ℕ) =>
    let cr := getQ cR l
    let ci := getQ cI l
    let term := (QInt.ofNat (2 * l + 1)).mul ((cr.mul cr).add (ci.mul ci))
    acc.add term) QInt.zero
  set r_lean := QInt.mkQ (cert.r0_int + cert.rho_int) cert.scale.natAbs
  set R_tot := ((r_lean.add err_round).add epsL).add d_coeff
  set bracket := QInt.one.sub (s_ub.mul R_tot)
  have hd_coeff_eq : d_coeff.toReal = ∑ l : Fin (L + 1),
      (2 * (l : ℕ) + 1 : ℝ) * (|1 - (getQ cR l).toReal| + |(getQ cI l).toReal|) *
        (getQ bErr l).toReal * (polyQL1 (polyQSubLin (legendrePolyQ (l : ℕ)) mid half)).toReal := by
    have h1 := foldl_qint_add_toReal (fun l =>
      (QInt.ofNat (2 * l + 1)).mul
        (((QInt.one.sub (getQ cR l)).abs.add (getQ cI l).abs).mul
          ((getQ bErr l).mul (polyQL1 (polyQSubLin (legendrePolyQ l) mid half)))))
      (List.range (L + 1)) QInt.zero
    simp only [QInt.toReal_zero, zero_add] at h1
    change (List.foldl _ QInt.zero (List.range (L + 1))).toReal = _
    rw [h1, list_range_sum_fin]
    refine Finset.sum_congr rfl (fun l _ => ?_)
    simp only [QInt.toReal_mul, QInt.toReal_add, QInt.toReal_abs, QInt.toReal_sub,
               QInt.toReal_one, QInt.toReal_ofNat]
    push_cast; ring
  have hQ_eq : q_norm2.toReal = ∑ l : Fin (L + 1),
      ‖((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I‖ ^ 2 /
        (1 / (2 * (l : ℕ) + 1 : ℝ)) := by
    have h1 := foldl_qint_add_toReal (fun l =>
      let cr := getQ cR l; let ci := getQ cI l
      (QInt.ofNat (2 * l + 1)).mul ((cr.mul cr).add (ci.mul ci)))
      (List.range (L + 1)) QInt.zero
    simp only [QInt.toReal_zero, zero_add] at h1
    change (List.foldl _ QInt.zero (List.range (L + 1))).toReal = _
    rw [h1, list_range_sum_fin]
    refine Finset.sum_congr rfl (fun l _ => ?_)
    rw [norm_sq_real_add_imag]
    simp only [QInt.toReal_mul, QInt.toReal_add, QInt.toReal_ofNat]
    push_cast; field_simp
  have hS_nat : 0 < cert.scale.natAbs := Int.natAbs_pos.mpr (ne_of_gt hS_pos)
  have hS_eq : (cert.scale.natAbs : ℝ) = (cert.scale : ℝ) := by
    have h1 : ((cert.scale.natAbs : ℤ) : ℝ) = (cert.scale : ℝ) := by
      rw [Int.natAbs_of_nonneg (le_of_lt hS_pos)]
    simpa using h1
  have hr_lean_eq : r_lean.toReal = (((cert.r0_int + cert.rho_int : ℤ) : ℝ) / (cert.scale : ℝ)) := by
    simp only [r_lean, QInt.toReal_mkQ _ _ hS_nat, hS_eq]
  have hr_lean_pos : 0 < r_lean.toReal := by
    rw [hr_lean_eq]
    have h1 : (0 : ℝ) < ((cert.r0_int + cert.rho_int : ℤ) : ℝ) := by exact_mod_cast hr_sum_pos
    have h2 : (0 : ℝ) < (cert.scale : ℝ) := by exact_mod_cast hS_pos
    exact div_pos h1 h2
  have hd_nn : 0 ≤ d_coeff.toReal := by
    rw [hd_coeff_eq]
    refine Finset.sum_nonneg (fun l _ => ?_)
    have h1 : (0 : ℝ) ≤ (2 * (l : ℕ) + 1 : ℝ) := by positivity
    have h2 : (0 : ℝ) ≤ |1 - (getQ cR l).toReal| + |(getQ cI l).toReal| :=
      add_nonneg (abs_nonneg _) (abs_nonneg _)
    exact mul_nonneg (mul_nonneg (mul_nonneg h1 h2) (hbErr_nn l)) (polyQL1_nonneg _)
  have hR_eq : R_tot.toReal = r_lean.toReal + err_round.toReal + epsL.toReal + d_coeff.toReal := by
    simp only [R_tot, QInt.toReal_add]
  have hR_nn : 0 ≤ R_tot.toReal := by linarith
  have hs_ubR : (N : ℝ) / γ₀.toReal ≤ s_ub.toReal ^ 2 := by
    have h := QInt.leB_sound hs_ub
    rw [QInt.toReal_div _ _ (ne_of_gt hγ0R), QInt.toReal_ofNat, QInt.toReal_mul] at h
    linarith [sq s_ub.toReal]
  have hQ_posR : 0 < q_norm2.toReal := by simpa [QInt.toReal_zero] using QInt.ltB_sound hQ_pos
  have hbr_eq : bracket.toReal = 1 - s_ub.toReal * R_tot.toReal := by
    simp only [bracket, QInt.toReal_sub, QInt.toReal_one, QInt.toReal_mul]
  have hbr_posR : 0 < 1 - s_ub.toReal * R_tot.toReal := by
    rw [← hbr_eq]; simpa [QInt.toReal_zero] using QInt.ltB_sound hbr_pos
  have hDF_R : q_norm2.toReal / (1 - s_ub.toReal * R_tot.toReal) ^ 2 ≤ DF_UB.toReal := by
    have hbr_sq_ne : (bracket.mul bracket).toReal ≠ 0 := by
      rw [QInt.toReal_mul, hbr_eq]; exact mul_ne_zero (ne_of_gt hbr_posR) (ne_of_gt hbr_posR)
    have h := QInt.leB_sound hDF
    rw [QInt.toReal_div _ _ hbr_sq_ne, QInt.toReal_mul, hbr_eq, ← sq] at h
    exact h
  have h_res_all : ∀ j : Fin N,
      ‖d j - ∑ l : Fin (L + 1),
        (Complex.I ^ (l : ℕ) * b_true l *
          (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I) /
          ((1 / (2 * (l : ℕ) + 1 : ℝ) : ℝ) : ℂ)) * (legendreP (l : ℕ) (r_z j) : ℂ)‖ ≤ R_tot.toReal := by
    intro j
    set z := r_z j
    set ξ := (2 * z - (1 + c0.toReal)) / (1 - c0.toReal)
    have hξ : |ξ| ≤ 1 := abs_xi_le_one c0.toReal z hc0R (h_cap j).1 (h_cap j).2
    have h1m : (1 : ℝ) - c0.toReal ≠ 0 := by linarith
    have hz_eq : mid.toReal + half.toReal * ξ = z := by
      simp only [mid, half]
      rw [QInt.toReal_div _ _ h2ne, QInt.toReal_div _ _ h2ne,
          QInt.toReal_add, QInt.toReal_sub, QInt.toReal_one, QInt.toReal_ofNat]
      simp only [ξ]; push_cast; field_simp [h1m]; ring
    set dL : ℂ := ∑ l : Fin (L + 1), ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        b_true l * (legendreP (l : ℕ) z : ℂ)
    set hq : ℂ := ∑ l : Fin (L + 1),
        (Complex.I ^ (l : ℕ) * b_true l *
          (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I) /
          ((1 / (2 * (l : ℕ) + 1 : ℝ) : ℝ) : ℂ)) * (legendreP (l : ℕ) z : ℂ)
    set e_mid : ℂ := ∑ l : Fin (L + 1), ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I) *
        (1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)) * (legendreP (l : ℕ) z : ℂ)
    set e_int : ℂ := ((evalPoly1 cert.eR_int ξ / (cert.scale : ℝ)) : ℂ) +
        ((evalPoly1 cert.eI_int ξ / (cert.scale : ℝ)) : ℂ) * Complex.I
    have hsplit : d j - hq = (d j - dL) + ((dL - hq) - e_mid) + (e_mid - e_int) + e_int := by ring
    have hb1 : ‖d j - dL‖ ≤ epsL.toReal := h_tail j
    have hb2 : ‖(dL - hq) - e_mid‖ ≤ d_coeff.toReal := by
      have hdiff_eq : (dL - hq) - e_mid = ∑ l : Fin (L + 1),
          ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
          (b_true l - (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I)) *
          (1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)) * (legendreP (l : ℕ) z : ℂ) := by
        simp only [dL, hq, e_mid, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun l _ => ?_)
        have hpos : ((2 * (l : ℕ) + 1 : ℝ) : ℂ) ≠ 0 := by
          exact_mod_cast (by positivity : (0 : ℝ) < 2 * (l : ℕ) + 1).ne'
        push_cast; field_simp [hpos]
      rw [hdiff_eq, hd_coeff_eq]
      refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum (fun l _ => ?_))
      have hnorm_I : ‖Complex.I ^ (l : ℕ)‖ = 1 := by simp
      have hnorm_fac : ‖((2 * (l : ℕ) + 1 : ℝ) : ℂ)‖ = (2 * (l : ℕ) + 1 : ℝ) := by
        rw [Complex.norm_real, Real.norm_of_nonneg (by positivity)]
      have hnorm_c : ‖1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)‖ ≤
          |1 - (getQ cR l).toReal| + |(getQ cI l).toReal| := by
        have hrew : (1 : ℂ) - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I) =
            ((1 - (getQ cR l).toReal) : ℂ) + ((-(getQ cI l).toReal) : ℂ) * Complex.I := by ring
        rw [hrew]
        simpa [abs_neg] using norm_real_add_imag_le (1 - (getQ cR l).toReal) (-(getQ cI l).toReal)
      have hnorm_P : ‖(legendreP (l : ℕ) z : ℂ)‖ ≤
          (polyQL1 (polyQSubLin (legendrePolyQ (l : ℕ)) mid half)).toReal := by
        rw [Complex.norm_real, Real.norm_eq_abs, ← evalPolyQ_legendrePolyQ, ← hz_eq, ← evalPolyQ_subLin]
        exact abs_evalPolyQ_le_l1 _ ξ hξ
      have hnorm_b := h_b_enc l
      have hb_nn := hbErr_nn l
      calc ‖((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
            (b_true l - (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I)) *
            (1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)) * (legendreP (l : ℕ) z : ℂ)‖
          = (2 * (l : ℕ) + 1 : ℝ) * ‖b_true l - (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I)‖ *
            ‖1 - (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I)‖ * ‖(legendreP (l : ℕ) z : ℂ)‖ := by
            simp only [norm_mul, hnorm_fac, hnorm_I, mul_one]
        _ ≤ (2 * (l : ℕ) + 1 : ℝ) * (getQ bErr l).toReal * (|1 - (getQ cR l).toReal| + |(getQ cI l).toReal|) *
            (polyQL1 (polyQSubLin (legendrePolyQ (l : ℕ)) mid half)).toReal := by
            have h12 := mul_le_mul hnorm_b hnorm_c (norm_nonneg _) hb_nn
            have h123 := mul_le_mul h12 hnorm_P (norm_nonneg _)
              (mul_nonneg hb_nn (add_nonneg (abs_nonneg _) (abs_nonneg _)))
            have hfac_nn : (0 : ℝ) ≤ (2 * (l : ℕ) + 1 : ℝ) := by positivity
            have := mul_le_mul_of_nonneg_left h123 hfac_nn
            linarith
        _ = (2 * (l : ℕ) + 1 : ℝ) * (|1 - (getQ cR l).toReal| + |(getQ cI l).toReal|) *
            (getQ bErr l).toReal * (polyQL1 (polyQSubLin (legendrePolyQ (l : ℕ)) mid half)).toReal := by ring
    have hb3 : ‖e_mid - e_int‖ ≤ err_round.toReal := by
      have heval := eval_buildResidual1DQ L c0 hc0R bR bI cR cI z
      set res := buildResidual1DQ L c0 bR bI cR cI
      set eR_q : List QInt := cert.eR_int.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs)
      set eI_q : List QInt := cert.eI_int.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs)
      have hsub_eq : e_mid - e_int =
          (evalPolyQ (polyQAdd res.1 (eR_q.map QInt.neg)) ξ : ℂ) +
          (evalPolyQ (polyQAdd res.2 (eI_q.map QInt.neg)) ξ : ℂ) * Complex.I := by
        have he_mid_eq : e_mid = (evalPolyQ res.1 ξ : ℂ) + (evalPolyQ res.2 ξ : ℂ) * Complex.I := heval.symm
        rw [he_mid_eq]
        simp only [e_int, evalPolyQ_add, evalPolyQ_neg, eR_q, eI_q,
                   evalPolyQ_intDiv cert.eR_int cert.scale hS_pos ξ,
                   evalPolyQ_intDiv cert.eI_int cert.scale hS_pos ξ]
        push_cast; ring
      rw [hsub_eq]
      have htri := norm_real_add_imag_le
        (evalPolyQ (polyQAdd res.1 (eR_q.map QInt.neg)) ξ)
        (evalPolyQ (polyQAdd res.2 (eI_q.map QInt.neg)) ξ)
      have hl1R := abs_evalPolyQ_le_l1 (polyQAdd res.1 (eR_q.map QInt.neg)) ξ hξ
      have hl1I := abs_evalPolyQ_le_l1 (polyQAdd res.2 (eI_q.map QInt.neg)) ξ hξ
      have hroundR : (polyQL1 (polyQAdd res.1 (eR_q.map QInt.neg))).toReal +
                     (polyQL1 (polyQAdd res.2 (eI_q.map QInt.neg))).toReal ≤ err_round.toReal := by
        simpa [QInt.toReal_add] using QInt.leB_sound hround
      linarith
    have hb4 : ‖e_int‖ ≤ r_lean.toReal := by
      have hsos := checkLukacsCert1D_sound cert hcert ξ hξ
      have hnorm_sq : ‖e_int‖ ^ 2 =
          (evalPoly1 cert.eR_int ξ / (cert.scale : ℝ)) ^ 2 +
          (evalPoly1 cert.eI_int ξ / (cert.scale : ℝ)) ^ 2 := by
        simpa [e_int] using norm_sq_real_add_imag
          (evalPoly1 cert.eR_int ξ / (cert.scale : ℝ))
          (evalPoly1 cert.eI_int ξ / (cert.scale : ℝ))
      have hsq_le : ‖e_int‖ ^ 2 ≤ r_lean.toReal ^ 2 := by
        rw [hnorm_sq, hr_lean_eq]; exact hsos
      nlinarith [norm_nonneg e_int, hr_lean_pos]
    rw [hsplit]
    have h4 : ‖(d j - dL) + ((dL - hq) - e_mid) + (e_mid - e_int) + e_int‖ ≤
        ‖d j - dL‖ + ‖(dL - hq) - e_mid‖ + ‖e_mid - e_int‖ + ‖e_int‖ := by
      have h12 := norm_add_le ((d j - dL) + ((dL - hq) - e_mid) + (e_mid - e_int)) e_int
      have h13 := norm_add_le ((d j - dL) + ((dL - hq) - e_mid)) (e_mid - e_int)
      have h14 := norm_add_le (d j - dL) ((dL - hq) - e_mid)
      linarith
    linarith
  have hmain := dual_kernel_df_ceiling
    r_z w d
    (fun (l : Fin (L + 1)) (z : ℝ) => legendreP (l : ℕ) z)
    (fun (l : Fin (L + 1)) => 1 / (2 * (l : ℕ) + 1 : ℝ))
    (fun (l : Fin (L + 1)) => Complex.I ^ (l : ℕ) * b_true l)
    (fun (l : Fin (L + 1)) => (((getQ cR l).toReal : ℂ) + ((getQ cI l).toReal : ℂ) * Complex.I))
    γ₀.toReal s_ub.toReal R_tot.toReal P_diff
    hγ0R hs_nnR hs_ubR hR_nn
    (fun l => by positivity)
    h_dist h_wng h_res_all h_parseval
    (by rw [← hQ_eq]; exact hQ_posR)
    hbr_posR
  rw [← hQ_eq] at hmain
  exact le_trans hmain.2 hDF_R

/-! ## Exact 2D `QInt` Polynomial Operations & `y`-Even Spherical Harmonics -/

abbrev Poly2Q := List (List QInt)

noncomputable def evalPoly2Q : Poly2Q → ℝ → ℝ → ℝ
  | [], _, _ => 0
  | row :: rest, x, z => evalPolyQ row z + x * evalPoly2Q rest x z

def poly2QAdd : Poly2Q → Poly2Q → Poly2Q
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => polyQAdd x y :: poly2QAdd xs ys

def poly2QScale (c : QInt) : Poly2Q → Poly2Q
  | [] => []
  | row :: rest => polyQScale c row :: poly2QScale c rest

def poly2QMul : Poly2Q → Poly2Q → Poly2Q
  | [], _ => []
  | row :: rest, q =>
      poly2QAdd (q.map (fun (r : List QInt) => polyQMul row r)) ([] :: poly2QMul rest q)

def poly2QL1 : Poly2Q → QInt
  | [] => QInt.zero
  | row :: rest => (polyQL1 row).add (poly2QL1 rest)

def poly2QSubLinAux (sx mid half sxPow : QInt) : Poly2Q → Poly2Q
  | [] => []
  | row :: rest =>
      polyQScale sxPow (polyQSubLin row mid half) :: poly2QSubLinAux sx mid half (sxPow.mul sx) rest

def poly2QSubLin (p : Poly2Q) (sx mid half : QInt) : Poly2Q :=
  poly2QSubLinAux sx mid half QInt.one p

def poly1ToX2Q : List QInt → Poly2Q
  | [] => []
  | a :: rest => [a] :: poly1ToX2Q rest

def poly1ToZ2Q (p : List QInt) : Poly2Q := [p]

def polyQDerivAux (k : ℕ) : List QInt → List QInt
  | [] => []
  | a :: rest => ((QInt.ofNat k).mul a) :: polyQDerivAux (k + 1) rest

def polyQDeriv : List QInt → List QInt
  | [] => []
  | _ :: rest => polyQDerivAux 1 rest

def polyQDerivN : ℕ → List QInt → List QInt
  | 0, p => p
  | n + 1, p => polyQDerivN n (polyQDeriv p)

def factNat : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * factNat n

def chooseNat (n k : ℕ) : ℕ :=
  if k > n then 0 else factNat n / (factNat k * factNat (n - k))

def poly2QPow (p : Poly2Q) : ℕ → Poly2Q
  | 0 => [[QInt.one]]
  | n + 1 => poly2QMul p (poly2QPow p n)

def reXPlusIYPow (m : ℕ) : Poly2Q :=
  let neg1 := QInt.ofInt (-1)
  let y2 : Poly2Q := [[QInt.one, QInt.zero, neg1], [], [neg1]]
  let xPoly : Poly2Q := [[], [QInt.one]]
  let terms := (List.range (m / 2 + 1)).map (fun (j : ℕ) =>
    let k := 2 * j
    let sgn := if j % 2 = 0 then QInt.one else neg1
    let coeff := sgn.mul (QInt.ofNat (chooseNat m k))
    poly2QScale coeff (poly2QMul (poly2QPow xPoly (m - k)) (poly2QPow y2 j)))
  terms.foldl poly2QAdd []

def harmonicPoly2Q (l m : ℕ) : Poly2Q :=
  poly2QMul (poly1ToZ2Q (polyQDerivN m (legendrePolyQ l))) (reXPlusIYPow m)

def harmonicNuQ (l m : ℕ) : QInt :=
  let den := factNat (l - m) * (2 * l + 1) * (if m = 0 then 1 else 2)
  QInt.mkQ (factNat (l + m) : ℤ) den

def evalPolyQ_Q : List QInt → QInt → QInt
  | [], _ => QInt.zero
  | a :: rest, x => a.add (x.mul (evalPolyQ_Q rest x))

def evalPoly2Q_Q : Poly2Q → QInt → QInt → QInt
  | [], _, _ => QInt.zero
  | row :: rest, x, z => (evalPolyQ_Q row z).add (x.mul (evalPoly2Q_Q rest x z))

lemma evalPoly2Q_add (p q : Poly2Q) (x z : ℝ) :
    evalPoly2Q (poly2QAdd p q) x z = evalPoly2Q p x z + evalPoly2Q q x z := by
  induction p generalizing q with
  | nil => simp [poly2QAdd, evalPoly2Q]
  | cons a ps ih =>
    cases q with
    | nil => simp [poly2QAdd, evalPoly2Q]
    | cons b qs =>
      simp only [poly2QAdd, evalPoly2Q, evalPolyQ_add, ih qs]; ring

lemma evalPoly2Q_scale (c : QInt) (p : Poly2Q) (x z : ℝ) :
    evalPoly2Q (poly2QScale c p) x z = c.toReal * evalPoly2Q p x z := by
  induction p with
  | nil => simp [poly2QScale, evalPoly2Q]
  | cons row rest ih =>
    simp only [poly2QScale, evalPoly2Q, evalPolyQ_scale, ih]; ring

lemma evalPoly2Q_subLinAux (p : Poly2Q) (sx mid half sxPow : QInt) (tx ξ : ℝ) :
    evalPoly2Q (poly2QSubLinAux sx mid half sxPow p) tx ξ =
      sxPow.toReal * evalPoly2Q p (sx.toReal * tx) (mid.toReal + half.toReal * ξ) := by
  induction p generalizing sxPow with
  | nil => simp [poly2QSubLinAux, evalPoly2Q]
  | cons row rest ih =>
    simp only [poly2QSubLinAux, evalPoly2Q, evalPolyQ_scale, evalPolyQ_subLin, ih (sxPow.mul sx),
               QInt.toReal_mul]
    ring

lemma evalPoly2Q_subLin (p : Poly2Q) (sx mid half : QInt) (tx ξ : ℝ) :
    evalPoly2Q (poly2QSubLin p sx mid half) tx ξ =
      evalPoly2Q p (sx.toReal * tx) (mid.toReal + half.toReal * ξ) := by
  simp [poly2QSubLin, evalPoly2Q_subLinAux, QInt.toReal_one]

lemma evalPoly2Q_poly1ToX2Q (p : List QInt) (x z : ℝ) :
    evalPoly2Q (poly1ToX2Q p) x z = evalPolyQ p x := by
  induction p with
  | nil => simp [poly1ToX2Q, evalPoly2Q, evalPolyQ]
  | cons a rest ih =>
    simp only [poly1ToX2Q, evalPoly2Q, evalPolyQ, ih]; ring

lemma poly2QL1_nonneg (p : Poly2Q) : 0 ≤ (poly2QL1 p).toReal := by
  induction p with
  | nil => simp [poly2QL1, QInt.toReal_zero]
  | cons r rs ih =>
    simp only [poly2QL1, QInt.toReal_add]
    exact add_nonneg (polyQL1_nonneg r) ih

lemma evalPoly2Q_eq_zero_of_l1_zero (p : Poly2Q) (h : (poly2QL1 p).toReal = 0) (x z : ℝ) :
    evalPoly2Q p x z = 0 := by
  induction p with
  | nil => simp [evalPoly2Q]
  | cons r rs ih =>
    simp only [poly2QL1, QInt.toReal_add] at h
    have hr : (polyQL1 r).toReal = 0 := by linarith [polyQL1_nonneg r, poly2QL1_nonneg rs]
    have hrs : (poly2QL1 rs).toReal = 0 := by linarith [polyQL1_nonneg r, poly2QL1_nonneg rs]
    simp only [evalPoly2Q, evalPolyQ_eq_zero_of_l1_zero r hr z, ih hrs]; ring

lemma abs_evalPoly2Q_le_l1 (p : Poly2Q) (x z : ℝ) (hx : |x| ≤ 1) (hz : |z| ≤ 1) :
    |evalPoly2Q p x z| ≤ (poly2QL1 p).toReal := by
  induction p with
  | nil => simp [evalPoly2Q, poly2QL1, QInt.toReal_zero]
  | cons row rest ih =>
    simp only [evalPoly2Q, poly2QL1, QInt.toReal_add]
    have h1 : |evalPolyQ row z + x * evalPoly2Q rest x z| ≤
        |evalPolyQ row z| + |x| * |evalPoly2Q rest x z| := by
      calc _ ≤ |evalPolyQ row z| + |x * evalPoly2Q rest x z| := abs_add_le _ _
        _ = |evalPolyQ row z| + |x| * |evalPoly2Q rest x z| := by rw [abs_mul]
    have hr := abs_evalPolyQ_le_l1 row z hz
    have h2 : |x| * |evalPoly2Q rest x z| ≤ 1 * (poly2QL1 rest).toReal :=
      mul_le_mul hx ih (abs_nonneg _) zero_le_one
    linarith

lemma evalPoly2Q_intDiv (p : List (List ℤ)) (S : ℤ) (hS : 0 < S) (tx ξ : ℝ) :
    evalPoly2Q (p.map (fun (row : List ℤ) => row.map (fun (x : ℤ) => QInt.mkQ x S.natAbs))) tx ξ =
      evalPoly2 p tx ξ / (S : ℝ) := by
  have hS_ne : (S : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hS
  induction p with
  | nil => simp [evalPoly2Q, evalPoly2]
  | cons row rest ih =>
    simp only [List.map_cons, evalPoly2Q, evalPoly2, evalPolyQ_intDiv row S hS ξ, ih]
    field_simp [hS_ne]

lemma evalPoly2Q_neg (p : Poly2Q) (tx ξ : ℝ) :
    evalPoly2Q (poly2QScale (QInt.ofInt (-1)) p) tx ξ = -evalPoly2Q p tx ξ := by
  rw [evalPoly2Q_scale, QInt.toReal_ofInt]; push_cast; ring

def poly2QEq (p q : Poly2Q) : Bool :=
  QInt.eq0B (poly2QL1 (poly2QAdd p (poly2QScale (QInt.ofInt (-1)) q)))

lemma poly2QEq_sound (p q : Poly2Q) (h : poly2QEq p q = true) (x z : ℝ) :
    evalPoly2Q p x z = evalPoly2Q q x z := by
  have h0 := evalPoly2Q_eq_zero_of_l1_zero _ (QInt.eq0B_sound h) x z
  rw [evalPoly2Q_add, evalPoly2Q_neg] at h0
  linarith

/-! ## 2D End-to-End Endfire Checker & Theorem -/

def evenModesList (L : ℕ) : List (ℕ × ℕ) :=
  (List.range (L + 1)).flatMap (fun (l : ℕ) => (List.range (l + 1)).map (fun (m : ℕ) => (l, m)))

lemma evenModesList_fst_lt (L : ℕ) (idx : Fin (evenModesList L).length) :
    ((evenModesList L)[idx]).1 < L + 1 := by
  have hmem : (evenModesList L)[idx] ∈ evenModesList L := List.getElem_mem idx.isLt
  unfold evenModesList at hmem
  simp only [List.mem_flatMap, List.mem_range, List.mem_map] at hmem
  rcases hmem with ⟨l, hl, _, _, hpair⟩
  have : ((evenModesList L)[idx]).1 = l := by simp only [evenModesList, ← hpair]
  omega

def checkAdditionDeg (l : ℕ) : Bool :=
  let lhs := poly2QScale (QInt.ofNat (2 * l + 1)) (poly1ToX2Q (legendrePolyQ l))
  let rhs := (List.range (l + 1)).foldl (fun (acc : Poly2Q) (m : ℕ) =>
    let U := harmonicPoly2Q l m
    let u0 := evalPoly2Q_Q U QInt.one QInt.zero
    let w := u0.div (harmonicNuQ l m)
    poly2QAdd acc (poly2QScale w U)) []
  poly2QEq lhs rhs

lemma factNat_pos (n : ℕ) : 0 < factNat n := by
  induction n with
  | zero => simp [factNat]
  | succ k ih => simp only [factNat]; exact Nat.mul_pos (Nat.succ_pos k) ih

lemma harmonicNuQ_pos (l m : ℕ) : 0 < (harmonicNuQ l m).toReal := by
  unfold harmonicNuQ
  have hden : 0 < factNat (l - m) * (2 * l + 1) * (if m = 0 then 1 else 2) := by
    have h1 := factNat_pos (l - m)
    have h2 : 0 < 2 * l + 1 := by omega
    have h3 : 0 < (if m = 0 then 1 else 2) := by split_ifs <;> omega
    exact Nat.mul_pos (Nat.mul_pos h1 h2) h3
  rw [QInt.toReal_mkQ _ _ hden]
  have hnum : (0 : ℝ) < (factNat (l + m) : ℝ) := by exact_mod_cast factNat_pos (l + m)
  have hdenR : (0 : ℝ) < ((factNat (l - m) * (2 * l + 1) * (if m = 0 then 1 else 2) : ℕ) : ℝ) := by
    exact_mod_cast hden
  exact div_pos (by exact_mod_cast factNat_pos (l + m)) hdenR

lemma checkAdditionDeg_sound (l : ℕ) (h : checkAdditionDeg l = true) (x z : ℝ) :
    (2 * (l : ℕ) + 1 : ℝ) * legendreP l x =
      ((List.range (l + 1)).map (fun (m : ℕ) =>
        ((evalPoly2Q_Q (harmonicPoly2Q l m) QInt.one QInt.zero).toReal / (harmonicNuQ l m).toReal) *
          evalPoly2Q (harmonicPoly2Q l m) x z)).sum := by
  have heq := poly2QEq_sound _ _ h x z
  rw [evalPoly2Q_scale, QInt.toReal_ofNat, evalPoly2Q_poly1ToX2Q, evalPolyQ_legendrePolyQ] at heq
  have hfold : ∀ (ms : List ℕ) (acc : Poly2Q),
      evalPoly2Q (ms.foldl (fun (a : Poly2Q) (m : ℕ) =>
        let U := harmonicPoly2Q l m
        poly2QAdd a (poly2QScale ((evalPoly2Q_Q U QInt.one QInt.zero).div (harmonicNuQ l m)) U)) acc) x z =
      evalPoly2Q acc x z + (ms.map (fun (m : ℕ) =>
        ((evalPoly2Q_Q (harmonicPoly2Q l m) QInt.one QInt.zero).toReal / (harmonicNuQ l m).toReal) *
          evalPoly2Q (harmonicPoly2Q l m) x z)).sum := by
    intro ms
    induction ms with
    | nil => intro acc; simp
    | cons m rest ih =>
      intro acc
      simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih, evalPoly2Q_add, evalPoly2Q_scale,
                 QInt.toReal_div _ _ (ne_of_gt (harmonicNuQ_pos l m))]
      ring
  rw [hfold (List.range (l + 1)) []] at heq
  simp only [evalPoly2Q, zero_add] at heq
  push_cast at heq
  exact heq

def buildResidual2DStep (L : ℕ) (bR bI cR cI : List QInt)
    (acc : Poly2Q × Poly2Q) (idx : Fin (evenModesList L).length) : Poly2Q × Poly2Q :=
  let lm := (evenModesList L)[idx]
  let l := lm.1
  let m := lm.2
  let U := harmonicPoly2Q l m
  let u0 := evalPoly2Q_Q U QInt.one QInt.zero
  let nu := harmonicNuQ l m
  let (wr0, wi0) := mulIpow l (getQ bR l) (getQ bI l)
  let wr := wr0.div nu
  let wi := wi0.div nu
  let dr := u0.sub (getQ cR idx.val)
  let di := (getQ cI idx.val).neg
  let ar := (wr.mul dr).sub (wi.mul di)
  let ai := (wr.mul di).add (wi.mul dr)
  (poly2QAdd acc.1 (poly2QScale ar U), poly2QAdd acc.2 (poly2QScale ai U))

def buildResidual2DQ (L : ℕ) (c0 sx : QInt) (bR bI cR cI : List QInt) : Poly2Q × Poly2Q :=
  let two := QInt.ofNat 2
  let mid := (QInt.one.add c0).div two
  let half := (QInt.one.sub c0).div two
  let (eRxz, eIxz) := (List.finRange (evenModesList L).length).foldl
    (buildResidual2DStep L bR bI cR cI) ([], [])
  (poly2QSubLin eRxz sx mid half, poly2QSubLin eIxz sx mid half)

lemma eval_buildResidual2DQ (L : ℕ) (c0 sx : QInt) (hc0 : c0.toReal < 1) (hsx : 0 < sx.toReal)
    (bR bI cR cI : List QInt) (x z : ℝ) :
    let res := buildResidual2DQ L c0 sx bR bI cR cI
    let tx := x / sx.toReal
    let ξ := (2 * z - (1 + c0.toReal)) / (1 - c0.toReal)
    (evalPoly2Q res.1 tx ξ : ℂ) + (evalPoly2Q res.2 tx ξ : ℂ) * Complex.I =
      ∑ idx : Fin (evenModesList L).length,
        let lm := (evenModesList L)[idx]
        let U := harmonicPoly2Q lm.1 lm.2
        Complex.I ^ lm.1 * (((getQ bR lm.1).toReal : ℂ) + ((getQ bI lm.1).toReal : ℂ) * Complex.I) *
        ((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
            (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
          ((harmonicNuQ lm.1 lm.2).toReal : ℂ)) *
        (evalPoly2Q U x z : ℂ) := by
  intro res tx ξ
  have h1m : (1 : ℝ) - c0.toReal ≠ 0 := by linarith
  have hsx_ne : sx.toReal ≠ 0 := ne_of_gt hsx
  have h2ne : (QInt.ofNat 2).toReal ≠ 0 := by simp [QInt.toReal_ofNat]
  have hx_eq : sx.toReal * tx = x := by simp only [tx]; field_simp [hsx_ne]
  have hz_eq : ((QInt.one.add c0).div (QInt.ofNat 2)).toReal +
               ((QInt.one.sub c0).div (QInt.ofNat 2)).toReal * ξ = z := by
    rw [QInt.toReal_div _ _ h2ne, QInt.toReal_div _ _ h2ne,
        QInt.toReal_add, QInt.toReal_sub, QInt.toReal_one, QInt.toReal_ofNat]
    simp only [ξ]; push_cast; field_simp [h1m]; ring
  have hfold : ∀ (ls : List (Fin (evenModesList L).length)) (aR aI : Poly2Q),
      let p := ls.foldl (buildResidual2DStep L bR bI cR cI) (aR, aI)
      (evalPoly2Q p.1 x z : ℂ) + (evalPoly2Q p.2 x z : ℂ) * Complex.I =
        ((evalPoly2Q aR x z : ℂ) + (evalPoly2Q aI x z : ℂ) * Complex.I) +
        (ls.map (fun (idx : Fin (evenModesList L).length) =>
          let lm := (evenModesList L)[idx]
          let U := harmonicPoly2Q lm.1 lm.2
          Complex.I ^ lm.1 * (((getQ bR lm.1).toReal : ℂ) + ((getQ bI lm.1).toReal : ℂ) * Complex.I) *
          ((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
              (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
            ((harmonicNuQ lm.1 lm.2).toReal : ℂ)) *
          (evalPoly2Q U x z : ℂ))).sum := by
    intro ls
    induction ls with
    | nil => intro aR aI; simp
    | cons idx rest ih =>
      intro aR aI
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      rw [ih]
      simp only [buildResidual2DStep, evalPoly2Q_add, evalPoly2Q_scale]
      set lm := (evenModesList L)[idx]
      set U := harmonicPoly2Q lm.1 lm.2
      have hI := mulIpow_spec lm.1 (getQ bR lm.1) (getQ bI lm.1)
      have hnu_ne : (harmonicNuQ lm.1 lm.2).toReal ≠ 0 := ne_of_gt (harmonicNuQ_pos lm.1 lm.2)
      set w0 := mulIpow lm.1 (getQ bR lm.1) (getQ bI lm.1)
      have hterm :
          ((((w0.1.div (harmonicNuQ lm.1 lm.2)).mul ((evalPoly2Q_Q U QInt.one QInt.zero).sub (getQ cR idx.val))).sub
            ((w0.2.div (harmonicNuQ lm.1 lm.2)).mul (getQ cI idx.val).neg)).toReal : ℂ) *
            (evalPoly2Q U x z : ℂ) +
          ((((w0.1.div (harmonicNuQ lm.1 lm.2)).mul (getQ cI idx.val).neg).add
            ((w0.2.div (harmonicNuQ lm.1 lm.2)).mul ((evalPoly2Q_Q U QInt.one QInt.zero).sub (getQ cR idx.val)))).toReal : ℂ) *
            (evalPoly2Q U x z : ℂ) * Complex.I =
          Complex.I ^ lm.1 * (((getQ bR lm.1).toReal : ℂ) + ((getQ bI lm.1).toReal : ℂ) * Complex.I) *
            ((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
                (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
              ((harmonicNuQ lm.1 lm.2).toReal : ℂ)) *
            (evalPoly2Q U x z : ℂ) := by
        rw [hI]
        simp only [QInt.toReal_sub, QInt.toReal_add, QInt.toReal_mul, QInt.toReal_neg,
                   QInt.toReal_div _ _ hnu_ne]
        push_cast; ring_nf; rw [Complex.I_sq]; ring
      push_cast at hterm ⊢
      calc _ = ((evalPoly2Q aR x z : ℂ) + (evalPoly2Q aI x z : ℂ) * Complex.I) +
               (((((w0.1.div (harmonicNuQ lm.1 lm.2)).mul ((evalPoly2Q_Q U QInt.one QInt.zero).sub (getQ cR idx.val))).sub
                  ((w0.2.div (harmonicNuQ lm.1 lm.2)).mul (getQ cI idx.val).neg)).toReal : ℂ) *
                  (evalPoly2Q U x z : ℂ) +
                ((((w0.1.div (harmonicNuQ lm.1 lm.2)).mul (getQ cI idx.val).neg).add
                  ((w0.2.div (harmonicNuQ lm.1 lm.2)).mul ((evalPoly2Q_Q U QInt.one QInt.zero).sub (getQ cR idx.val)))).toReal : ℂ) *
                  (evalPoly2Q U x z : ℂ) * Complex.I) +
               (List.map _ rest).sum := by ring
        _ = _ := by rw [hterm]; ring
  have h1 := hfold (List.finRange (evenModesList L).length) [] []
  simp only [res, buildResidual2DQ, evalPoly2Q_subLin, hx_eq, hz_eq]
  rw [h1]
  simp only [evalPoly2Q, Complex.ofReal_zero, zero_mul, add_zero, zero_add]
  rw [← Fin.sum_univ_def]

lemma list_sum_flatMap {α β : Type*} [AddCommMonoid β] (l : List α) (f : α → List β) :
    (l.flatMap f).sum = (l.map (fun a => (f a).sum)).sum := by
  induction l with
  | nil => simp
  | cons a rest ih => simp [List.flatMap_cons, List.sum_append, ih]

lemma list_map_finRange_get {α β : Type*} (l : List α) (f : α → β) :
    (List.finRange l.length).map (fun (idx : Fin l.length) => f (l[idx])) = l.map f := by
  apply List.ext_getElem <;> simp

lemma sum_evenModesList {β : Type*} [AddCommMonoid β] (L : ℕ) (f : ℕ × ℕ → β) :
    (∑ idx : Fin (evenModesList L).length, f ((evenModesList L)[idx])) =
      ∑ l : Fin (L + 1), ((List.range ((l : ℕ) + 1)).map (fun (m : ℕ) => f ((l : ℕ), m))).sum := by
  rw [Fin.sum_univ_def, list_map_finRange_get (evenModesList L) f]
  unfold evenModesList
  rw [List.map_flatMap, list_sum_flatMap, Fin.sum_univ_def]
  have hrange : List.range (L + 1) = (List.finRange (L + 1)).map (fun (l : Fin (L + 1)) => (l : ℕ)) := by
    apply List.ext_getElem <;> simp
  rw [hrange, List.map_map]
  congr 1
  apply List.map_congr_left
  intro l _
  simp [List.map_map]; rfl

lemma eval_dL_2D_eq (L : ℕ) (b_true : Fin (L + 1) → ℂ)
    (hadd_ok : ∀ l ∈ List.range (L + 1), checkAdditionDeg l = true) (x z : ℝ) :
    (∑ l : Fin (L + 1), ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
      b_true l * (legendreP (l : ℕ) x : ℂ)) =
    ∑ idx : Fin (evenModesList L).length,
      (Complex.I ^ ((evenModesList L)[idx]).1 *
        b_true ⟨((evenModesList L)[idx]).1, evenModesList_fst_lt L idx⟩ *
        (((evalPoly2Q_Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) QInt.one QInt.zero).toReal : ℂ) /
          ((harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal : ℂ))) *
      (evalPoly2Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) x z : ℂ) := by
  let g : ℕ × ℕ → ℂ := fun lm =>
    if hl : lm.1 < L + 1 then
      (Complex.I ^ lm.1 * b_true ⟨lm.1, hl⟩ *
        (((evalPoly2Q_Q (harmonicPoly2Q lm.1 lm.2) QInt.one QInt.zero).toReal : ℂ) /
          ((harmonicNuQ lm.1 lm.2).toReal : ℂ))) *
      (evalPoly2Q (harmonicPoly2Q lm.1 lm.2) x z : ℂ)
    else 0
  have h_rhs : (∑ idx : Fin (evenModesList L).length,
      (Complex.I ^ ((evenModesList L)[idx]).1 *
        b_true ⟨((evenModesList L)[idx]).1, evenModesList_fst_lt L idx⟩ *
        (((evalPoly2Q_Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) QInt.one QInt.zero).toReal : ℂ) /
          ((harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal : ℂ))) *
      (evalPoly2Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) x z : ℂ)) =
      ∑ idx : Fin (evenModesList L).length, g ((evenModesList L)[idx]) := by
    refine Finset.sum_congr rfl (fun idx _ => ?_)
    simp only [g]; split_ifs with h
    · rfl
    · exact absurd (evenModesList_fst_lt L idx) h
  rw [h_rhs, sum_evenModesList]
  refine Finset.sum_congr rfl (fun l _ => ?_)
  have hadd_l := checkAdditionDeg_sound (l : ℕ) (hadd_ok (l : ℕ) (List.mem_range.mpr l.isLt)) x z
  have hadd_C : (((2 * (l : ℕ) + 1 : ℝ) * legendreP (l : ℕ) x : ℝ) : ℂ) =
      ((List.range ((l : ℕ) + 1)).map (fun (m : ℕ) =>
        ((((evalPoly2Q_Q (harmonicPoly2Q (l : ℕ) m) QInt.one QInt.zero).toReal : ℂ) /
          ((harmonicNuQ (l : ℕ) m).toReal : ℂ)) *
          (evalPoly2Q (harmonicPoly2Q (l : ℕ) m) x z : ℂ)))).sum := by
    rw [hadd_l]
    have hsum_cast : ∀ (ls : List ℕ),
        (((ls.map (fun m =>
            ((evalPoly2Q_Q (harmonicPoly2Q (l : ℕ) m) QInt.one QInt.zero).toReal / (harmonicNuQ (l : ℕ) m).toReal) *
              evalPoly2Q (harmonicPoly2Q (l : ℕ) m) x z)).sum : ℝ) : ℂ) =
        (ls.map (fun m => ((((evalPoly2Q_Q (harmonicPoly2Q (l : ℕ) m) QInt.one QInt.zero).toReal : ℂ) /
          ((harmonicNuQ (l : ℕ) m).toReal : ℂ)) *
          (evalPoly2Q (harmonicPoly2Q (l : ℕ) m) x z : ℂ)))).sum := by
      intro ls; induction ls with
      | nil => simp
      | cons m ms ih => simp only [List.map_cons, List.sum_cons, Complex.ofReal_add, ih]; push_cast; rfl
    exact hsum_cast (List.range ((l : ℕ) + 1))
  have hlhs : ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) * b_true l * (legendreP (l : ℕ) x : ℂ) =
      (Complex.I ^ (l : ℕ) * b_true l) * (((2 * (l : ℕ) + 1 : ℝ) * legendreP (l : ℕ) x : ℝ) : ℂ) := by
    push_cast; ring
  rw [hlhs, hadd_C]
  have hmul_sum : ∀ (c : ℂ) (ls : List ℕ) (h1 : ℕ → ℂ),
      c * (ls.map h1).sum = (ls.map (fun m => c * h1 m)).sum := by
    intro c ls h1; induction ls with
    | nil => simp
    | cons m ms ih => simp only [List.map_cons, List.sum_cons, mul_add, ih]
  rw [hmul_sum]
  congr 1
  apply List.map_congr_left
  intro m _
  simp only [g]; split_ifs with h
  · ring
  · exact absurd l.isLt h

def checkEndToEnd2D (L N : ℕ) (c0 sx γ₀ s_ub epsL err_round DF_UB : QInt)
    (bR bI bErr cR cI : List QInt) (cert : PutinarCert2D) : Bool :=
  let two := QInt.ofNat 2
  let mid := (QInt.one.add c0).div two
  let half := (QInt.one.sub c0).div two
  let modes := evenModesList L
  let res := buildResidual2DQ L c0 sx bR bI cR cI
  let eR_q : Poly2Q := cert.eR_int.map (fun (r : List ℤ) => r.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs))
  let eI_q : Poly2Q := cert.eI_int.map (fun (r : List ℤ) => r.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs))
  let diffR := poly2QAdd res.1 (poly2QScale (QInt.ofInt (-1)) eR_q)
  let diffI := poly2QAdd res.2 (poly2QScale (QInt.ofInt (-1)) eI_q)
  let round_ok : Bool := QInt.leB ((poly2QL1 diffR).add (poly2QL1 diffI)) err_round
  let add_ok : Bool := (List.range (L + 1)).all checkAdditionDeg
  let d_coeff : QInt := (List.finRange modes.length).foldl (fun (acc : QInt) (idx : Fin modes.length) =>
    let lm := modes[idx]
    let U := harmonicPoly2Q lm.1 lm.2
    let u0 := evalPoly2Q_Q U QInt.one QInt.zero
    let M_lm := poly2QL1 (poly2QSubLin U sx mid half)
    let term := (((u0.sub (getQ cR idx.val)).abs.add (getQ cI idx.val).abs).div
      (harmonicNuQ lm.1 lm.2)).mul ((getQ bErr lm.1).mul M_lm)
    acc.add term) QInt.zero
  let q_norm2 : QInt := (List.finRange modes.length).foldl (fun (acc : QInt) (idx : Fin modes.length) =>
    let lm := modes[idx]
    let cr := getQ cR idx.val
    let ci := getQ cI idx.val
    let term := ((cr.mul cr).add (ci.mul ci)).div (harmonicNuQ lm.1 lm.2)
    acc.add term) QInt.zero
  let r_lean : QInt := QInt.mkQ (cert.r0_int + cert.rho_int) cert.scale.natAbs
  let R_tot : QInt := ((r_lean.add err_round).add epsL).add d_coeff
  let bracket : QInt := QInt.one.sub (s_ub.mul R_tot)
  QInt.ltB c0 QInt.one &&
  QInt.ltB QInt.zero sx &&
  QInt.leB QInt.zero c0 &&
  QInt.leB (QInt.one.sub (c0.mul c0)) (sx.mul sx) &&
  add_ok &&
  checkPutinarCert2D cert &&
  QInt.ltB QInt.zero γ₀ &&
  QInt.leB QInt.zero s_ub &&
  QInt.leB QInt.zero epsL &&
  QInt.leB QInt.zero err_round &&
  (List.range (L + 1)).all (fun (l : ℕ) => QInt.leB QInt.zero (getQ bErr l)) &&
  round_ok &&
  QInt.leB ((QInt.ofNat N).div γ₀) (s_ub.mul s_ub) &&
  QInt.ltB QInt.zero q_norm2 &&
  QInt.ltB QInt.zero bracket &&
  QInt.leB (q_norm2.div (bracket.mul bracket)) DF_UB

set_option maxHeartbeats 1000000 in
/-- **End-to-End 2D Endfire Directivity-Factor Ceiling Theorem.**
Verifies the spherical-harmonic addition theorem at `u0 = (1, 0, 0)`, exact rational `y`-even
harmonics `U_{l,m}(x, z)` and norms `ν_{l,m}`, outward modal enclosures, and pure-kernel 2D
Matrix-Putinar SOS certificate, then invokes `Core.dual_kernel_df_ceiling` directly! -/
theorem endToEnd2D_df_ceiling
    (L N : ℕ) (c0 sx γ₀ s_ub epsL err_round DF_UB : QInt)
    (bR bI bErr cR cI : List QInt) (cert : PutinarCert2D)
    (hcheck : checkEndToEnd2D L N c0 sx γ₀ s_ub epsL err_round DF_UB bR bI bErr cR cI cert = true)
    (hw1_nonneg : ∀ (x y z : ℝ), x ^ 2 + y ^ 2 + z ^ 2 = 1 → c0.toReal ≤ z →
      0 ≤ evalPoly2 cert.w1_poly (x / sx.toReal) ((2 * z - (1 + c0.toReal)) / (1 - c0.toReal)))
    (r : Fin N → ℝ × ℝ × ℝ)
    (h_sph : ∀ j : Fin N, (r j).1 ^ 2 + (r j).2.1 ^ 2 + (r j).2.2 ^ 2 = 1)
    (h_cap : ∀ j : Fin N, c0.toReal ≤ (r j).2.2)
    (w d : Fin N → ℂ)
    (b_true : Fin (L + 1) → ℂ)
    (h_b_enc : ∀ l : Fin (L + 1),
      ‖b_true l - (((getQ bR l).toReal : ℂ) + ((getQ bI l).toReal : ℂ) * Complex.I)‖ ≤
        (getQ bErr l).toReal)
    (h_tail : ∀ j : Fin N,
      ‖d j - ∑ l : Fin (L + 1), ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        b_true l * (legendreP (l : ℕ) (r j).1 : ℂ)‖ ≤ epsL.toReal)
    (h_dist : ∑ j : Fin N, conj (w j) * d j = 1)
    (h_wng : ∑ j : Fin N, ‖w j‖ ^ 2 ≤ 1 / γ₀.toReal)
    (P_diff : ℝ)
    (h_parseval :
      (∑ idx : Fin (evenModesList L).length,
        (harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal *
          ‖Complex.I ^ ((evenModesList L)[idx]).1 *
            b_true ⟨((evenModesList L)[idx]).1, evenModesList_fst_lt L idx⟩‖ ^ 2 *
          ‖∑ j : Fin N, conj (w j) *
            ((evalPoly2Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) (r j).1 (r j).2.2 /
              (harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal : ℝ) : ℂ)‖ ^ 2) ≤ P_diff) :
    1 / P_diff ≤ DF_UB.toReal := by
  unfold checkEndToEnd2D at hcheck
  simp only [Bool.and_eq_true, List.all_eq_true] at hcheck
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hc0_lt, hsx_pos⟩, hc0_nn⟩, hsx_bound⟩, hadd_ok⟩,
    hcert⟩, hγ0_pos⟩, hs_nn⟩, heps_nn⟩, herr_nn⟩, hbErr_nn'⟩, hround⟩, hs_ub⟩, hQ_pos⟩, hbr_pos⟩, hDF⟩ := hcheck
  obtain ⟨hS_pos, hr_sum_pos⟩ := checkPutinarCert2D_scale_pos cert hcert
  have hc0R : c0.toReal < 1 := by simpa [QInt.toReal_one] using QInt.ltB_sound hc0_lt
  have hsxR : 0 < sx.toReal := by simpa [QInt.toReal_zero] using QInt.ltB_sound hsx_pos
  have hc0_nnR : 0 ≤ c0.toReal := by simpa [QInt.toReal_zero] using QInt.leB_sound hc0_nn
  have hsx_boundR : 1 - c0.toReal ^ 2 ≤ sx.toReal ^ 2 := by
    have h := QInt.leB_sound hsx_bound
    simp only [QInt.toReal_sub, QInt.toReal_one, QInt.toReal_mul] at h
    linarith [sq c0.toReal, sq sx.toReal]
  have hγ0R : 0 < γ₀.toReal := by simpa [QInt.toReal_zero] using QInt.ltB_sound hγ0_pos
  have hs_nnR : 0 ≤ s_ub.toReal := by simpa [QInt.toReal_zero] using QInt.leB_sound hs_nn
  have heps_nnR : 0 ≤ epsL.toReal := by simpa [QInt.toReal_zero] using QInt.leB_sound heps_nn
  have herr_nnR : 0 ≤ err_round.toReal := by simpa [QInt.toReal_zero] using QInt.leB_sound herr_nn
  have hbErr_nn : ∀ l : Fin (L + 1), 0 ≤ (getQ bErr l).toReal := fun l => by
    simpa [QInt.toReal_zero] using QInt.leB_sound (hbErr_nn' (l : ℕ) (List.mem_range.mpr l.isLt))
  have hnu_pos : ∀ idx : Fin (evenModesList L).length,
      0 < (harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal := fun idx =>
    harmonicNuQ_pos _ _
  have h2ne : (QInt.ofNat 2).toReal ≠ 0 := by simp [QInt.toReal_ofNat]
  set mid := (QInt.one.add c0).div (QInt.ofNat 2)
  set half := (QInt.one.sub c0).div (QInt.ofNat 2)
  set d_coeff := (List.finRange (evenModesList L).length).foldl
    (fun (acc : QInt) (idx : Fin (evenModesList L).length) =>
      let lm := (evenModesList L)[idx]
      let U := harmonicPoly2Q lm.1 lm.2
      let u0 := evalPoly2Q_Q U QInt.one QInt.zero
      let M_lm := poly2QL1 (poly2QSubLin U sx mid half)
      let term := (((u0.sub (getQ cR idx.val)).abs.add (getQ cI idx.val).abs).div
        (harmonicNuQ lm.1 lm.2)).mul ((getQ bErr lm.1).mul M_lm)
      acc.add term) QInt.zero
  set q_norm2 := (List.finRange (evenModesList L).length).foldl
    (fun (acc : QInt) (idx : Fin (evenModesList L).length) =>
      let lm := (evenModesList L)[idx]
      let cr := getQ cR idx.val
      let ci := getQ cI idx.val
      let term := ((cr.mul cr).add (ci.mul ci)).div (harmonicNuQ lm.1 lm.2)
      acc.add term) QInt.zero
  set r_lean := QInt.mkQ (cert.r0_int + cert.rho_int) cert.scale.natAbs
  set R_tot := ((r_lean.add err_round).add epsL).add d_coeff
  set bracket := QInt.one.sub (s_ub.mul R_tot)
  have hd_coeff_eq : d_coeff.toReal = ∑ idx : Fin (evenModesList L).length,
      let lm := (evenModesList L)[idx]
      let U := harmonicPoly2Q lm.1 lm.2
      ((|(evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal| + |(getQ cI idx.val).toReal|) /
        (harmonicNuQ lm.1 lm.2).toReal) * (getQ bErr lm.1).toReal *
        (poly2QL1 (poly2QSubLin U sx mid half)).toReal := by
    have h1 := foldl_qint_add_toReal (fun (idx : Fin (evenModesList L).length) =>
      let lm := (evenModesList L)[idx]
      let U := harmonicPoly2Q lm.1 lm.2
      let u0 := evalPoly2Q_Q U QInt.one QInt.zero
      let M_lm := poly2QL1 (poly2QSubLin U sx mid half)
      (((u0.sub (getQ cR idx.val)).abs.add (getQ cI idx.val).abs).div
        (harmonicNuQ lm.1 lm.2)).mul ((getQ bErr lm.1).mul M_lm))
      (List.finRange (evenModesList L).length) QInt.zero
    simp only [QInt.toReal_zero, zero_add] at h1
    change (List.foldl _ QInt.zero (List.finRange (evenModesList L).length)).toReal = _
    rw [h1, ← Fin.sum_univ_def]
    refine Finset.sum_congr rfl (fun idx _ => ?_)
    have hnu_ne := ne_of_gt (hnu_pos idx)
    simp only [QInt.toReal_mul, QInt.toReal_div _ _ hnu_ne, QInt.toReal_add, QInt.toReal_abs, QInt.toReal_sub]
    ring
  have hQ_eq : q_norm2.toReal = ∑ idx : Fin (evenModesList L).length,
      ‖((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I‖ ^ 2 /
        (harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal := by
    have h1 := foldl_qint_add_toReal (fun (idx : Fin (evenModesList L).length) =>
      let lm := (evenModesList L)[idx]
      let cr := getQ cR idx.val; let ci := getQ cI idx.val
      ((cr.mul cr).add (ci.mul ci)).div (harmonicNuQ lm.1 lm.2))
      (List.finRange (evenModesList L).length) QInt.zero
    simp only [QInt.toReal_zero, zero_add] at h1
    change (List.foldl _ QInt.zero (List.finRange (evenModesList L).length)).toReal = _
    rw [h1, ← Fin.sum_univ_def]
    refine Finset.sum_congr rfl (fun idx _ => ?_)
    have hnu_ne := ne_of_gt (hnu_pos idx)
    rw [norm_sq_real_add_imag]
    simp only [QInt.toReal_div _ _ hnu_ne, QInt.toReal_add, QInt.toReal_mul]; ring
  have hS_nat : 0 < cert.scale.natAbs := Int.natAbs_pos.mpr (ne_of_gt hS_pos)
  have hS_eq : (cert.scale.natAbs : ℝ) = (cert.scale : ℝ) := by
    have h1 : ((cert.scale.natAbs : ℤ) : ℝ) = (cert.scale : ℝ) := by
      rw [Int.natAbs_of_nonneg (le_of_lt hS_pos)]
    simpa using h1
  have hr_lean_eq : r_lean.toReal = (((cert.r0_int + cert.rho_int : ℤ) : ℝ) / (cert.scale : ℝ)) := by
    simp only [r_lean, QInt.toReal_mkQ _ _ hS_nat, hS_eq]
  have hr_lean_pos : 0 < r_lean.toReal := by
    rw [hr_lean_eq]
    have h1 : (0 : ℝ) < ((cert.r0_int + cert.rho_int : ℤ) : ℝ) := by exact_mod_cast hr_sum_pos
    have h2 : (0 : ℝ) < (cert.scale : ℝ) := by exact_mod_cast hS_pos
    exact div_pos h1 h2
  have hd_nn : 0 ≤ d_coeff.toReal := by
    rw [hd_coeff_eq]
    refine Finset.sum_nonneg (fun idx _ => ?_)
    have hb := hbErr_nn ⟨((evenModesList L)[idx]).1, evenModesList_fst_lt L idx⟩
    have hM := poly2QL1_nonneg (poly2QSubLin (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) sx mid half)
    have h1 : (0 : ℝ) ≤ (|(evalPoly2Q_Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal| +
        |(getQ cI idx.val).toReal|) / (harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal :=
      div_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) (le_of_lt (hnu_pos idx))
    exact mul_nonneg (mul_nonneg h1 hb) hM
  have hR_eq : R_tot.toReal = r_lean.toReal + err_round.toReal + epsL.toReal + d_coeff.toReal := by
    simp only [R_tot, QInt.toReal_add]
  have hR_nn : 0 ≤ R_tot.toReal := by linarith
  have hs_ubR : (N : ℝ) / γ₀.toReal ≤ s_ub.toReal ^ 2 := by
    have h := QInt.leB_sound hs_ub
    rw [QInt.toReal_div _ _ (ne_of_gt hγ0R), QInt.toReal_ofNat, QInt.toReal_mul] at h
    linarith [sq s_ub.toReal]
  have hQ_posR : 0 < q_norm2.toReal := by simpa [QInt.toReal_zero] using QInt.ltB_sound hQ_pos
  have hbr_eq : bracket.toReal = 1 - s_ub.toReal * R_tot.toReal := by
    simp only [bracket, QInt.toReal_sub, QInt.toReal_one, QInt.toReal_mul]
  have hbr_posR : 0 < 1 - s_ub.toReal * R_tot.toReal := by
    rw [← hbr_eq]; simpa [QInt.toReal_zero] using QInt.ltB_sound hbr_pos
  have hDF_R : q_norm2.toReal / (1 - s_ub.toReal * R_tot.toReal) ^ 2 ≤ DF_UB.toReal := by
    have hbr_sq_ne : (bracket.mul bracket).toReal ≠ 0 := by
      rw [QInt.toReal_mul, hbr_eq]; exact mul_ne_zero (ne_of_gt hbr_posR) (ne_of_gt hbr_posR)
    have h := QInt.leB_sound hDF
    rw [QInt.toReal_div _ _ hbr_sq_ne, QInt.toReal_mul, hbr_eq, ← sq] at h
    exact h
  have h_res_all : ∀ j : Fin N,
      ‖d j - ∑ idx : Fin (evenModesList L).length,
        (Complex.I ^ ((evenModesList L)[idx]).1 *
          b_true ⟨((evenModesList L)[idx]).1, evenModesList_fst_lt L idx⟩ *
          (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I) /
          ((harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal : ℂ)) *
        (evalPoly2Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) (r j).1 (r j).2.2 : ℂ)‖ ≤ R_tot.toReal := by
    intro j
    set x := (r j).1
    set y := (r j).2.1
    set z := (r j).2.2
    have hsph_j : x ^ 2 + y ^ 2 + z ^ 2 = 1 := h_sph j
    have hcap_j : c0.toReal ≤ z := h_cap j
    have hz_hi : z ≤ 1 := by nlinarith [sq_nonneg x, sq_nonneg y]
    set tx := x / sx.toReal
    set ξ := (2 * z - (1 + c0.toReal)) / (1 - c0.toReal)
    have hξ : |ξ| ≤ 1 := abs_xi_le_one c0.toReal z hc0R hcap_j hz_hi
    have htx : |tx| ≤ 1 := abs_tx_le_one c0.toReal sx.toReal x y z hc0_nnR hsxR hsph_j hcap_j hsx_boundR
    have h1m : (1 : ℝ) - c0.toReal ≠ 0 := by linarith
    have hsx_ne : sx.toReal ≠ 0 := ne_of_gt hsxR
    have hx_eq : sx.toReal * tx = x := by simp only [tx]; field_simp [hsx_ne]
    have hz_eq : mid.toReal + half.toReal * ξ = z := by
      simp only [mid, half]
      rw [QInt.toReal_div _ _ h2ne, QInt.toReal_div _ _ h2ne,
          QInt.toReal_add, QInt.toReal_sub, QInt.toReal_one, QInt.toReal_ofNat]
      simp only [ξ]; push_cast; field_simp [h1m]; ring
    set dL : ℂ := ∑ l : Fin (L + 1), ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        b_true l * (legendreP (l : ℕ) x : ℂ)
    set hq : ℂ := ∑ idx : Fin (evenModesList L).length,
        (Complex.I ^ ((evenModesList L)[idx]).1 *
          b_true ⟨((evenModesList L)[idx]).1, evenModesList_fst_lt L idx⟩ *
          (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I) /
          ((harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal : ℂ)) *
        (evalPoly2Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) x z : ℂ)
    set e_mid : ℂ := ∑ idx : Fin (evenModesList L).length,
        let lm := (evenModesList L)[idx]
        let U := harmonicPoly2Q lm.1 lm.2
        Complex.I ^ lm.1 * (((getQ bR lm.1).toReal : ℂ) + ((getQ bI lm.1).toReal : ℂ) * Complex.I) *
        ((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
            (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
          ((harmonicNuQ lm.1 lm.2).toReal : ℂ)) *
        (evalPoly2Q U x z : ℂ)
    set e_int : ℂ := ((evalPoly2 cert.eR_int tx ξ / (cert.scale : ℝ)) : ℂ) +
        ((evalPoly2 cert.eI_int tx ξ / (cert.scale : ℝ)) : ℂ) * Complex.I
    have hsplit : d j - hq = (d j - dL) + ((dL - hq) - e_mid) + (e_mid - e_int) + e_int := by ring
    have hb1 : ‖d j - dL‖ ≤ epsL.toReal := h_tail j
    have hb2 : ‖(dL - hq) - e_mid‖ ≤ d_coeff.toReal := by
      have hdL_add := eval_dL_2D_eq L b_true hadd_ok x z
      have hdiff_eq : (dL - hq) - e_mid = ∑ idx : Fin (evenModesList L).length,
          let lm := (evenModesList L)[idx]
          let lFin : Fin (L + 1) := ⟨lm.1, evenModesList_fst_lt L idx⟩
          let U := harmonicPoly2Q lm.1 lm.2
          Complex.I ^ lm.1 * (b_true lFin - (((getQ bR lm.1).toReal : ℂ) + ((getQ bI lm.1).toReal : ℂ) * Complex.I)) *
          ((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
              (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
            ((harmonicNuQ lm.1 lm.2).toReal : ℂ)) *
          (evalPoly2Q U x z : ℂ) := by
        simp only [dL]; rw [hdL_add]
        simp only [hq, e_mid, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun idx _ => ?_); ring
      rw [hdiff_eq, hd_coeff_eq]
      refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum (fun idx _ => ?_))
      set lm := (evenModesList L)[idx]
      set lFin : Fin (L + 1) := ⟨lm.1, evenModesList_fst_lt L idx⟩
      set U := harmonicPoly2Q lm.1 lm.2
      have hnu_p := hnu_pos idx
      have hnorm_I : ‖Complex.I ^ lm.1‖ = 1 := by simp
      have hnorm_c : ‖(((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
            (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I))‖ ≤
          |(evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal| + |(getQ cI idx.val).toReal| := by
        have hrew : (((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
              (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) =
            (((evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal) : ℂ) +
              ((-(getQ cI idx.val).toReal) : ℂ) * Complex.I := by ring
        rw [hrew]
        simpa [abs_neg] using norm_real_add_imag_le
          ((evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal) (-(getQ cI idx.val).toReal)
      have hnorm_div : ‖((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
              (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
            ((harmonicNuQ lm.1 lm.2).toReal : ℂ))‖ ≤
          (|(evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal| + |(getQ cI idx.val).toReal|) /
            (harmonicNuQ lm.1 lm.2).toReal := by
        rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (le_of_lt hnu_p)]
        exact div_le_div_of_nonneg_right hnorm_c (le_of_lt hnu_p)
      have hnorm_U : ‖(evalPoly2Q U x z : ℂ)‖ ≤ (poly2QL1 (poly2QSubLin U sx mid half)).toReal := by
        rw [Complex.norm_real, Real.norm_eq_abs, ← hx_eq, ← hz_eq, ← evalPoly2Q_subLin]
        exact abs_evalPoly2Q_le_l1 _ tx ξ htx hξ
      have hnorm_b := h_b_enc lFin
      have hb_nn := hbErr_nn lFin
      have hdiv_nn : (0 : ℝ) ≤ (|(evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal| +
          |(getQ cI idx.val).toReal|) / (harmonicNuQ lm.1 lm.2).toReal :=
        div_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) (le_of_lt hnu_p)
      calc ‖Complex.I ^ lm.1 * (b_true lFin - (((getQ bR lm.1).toReal : ℂ) + ((getQ bI lm.1).toReal : ℂ) * Complex.I)) *
            ((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
                (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
              ((harmonicNuQ lm.1 lm.2).toReal : ℂ)) *
            (evalPoly2Q U x z : ℂ)‖
          = ‖b_true lFin - (((getQ bR lm.1).toReal : ℂ) + ((getQ bI lm.1).toReal : ℂ) * Complex.I)‖ *
            ‖((((evalPoly2Q_Q U QInt.one QInt.zero).toReal : ℂ) -
                (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I)) /
              ((harmonicNuQ lm.1 lm.2).toReal : ℂ))‖ *
            ‖(evalPoly2Q U x z : ℂ)‖ := by
            simp only [norm_mul, hnorm_I, one_mul]
        _ ≤ ((getQ bErr lm.1).toReal *
              ((|(evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal| + |(getQ cI idx.val).toReal|) /
                (harmonicNuQ lm.1 lm.2).toReal)) *
            (poly2QL1 (poly2QSubLin U sx mid half)).toReal := by
            exact mul_le_mul (mul_le_mul hnorm_b hnorm_div (norm_nonneg _) hb_nn)
              hnorm_U (norm_nonneg _) (mul_nonneg hb_nn hdiv_nn)
        _ = ((|(evalPoly2Q_Q U QInt.one QInt.zero).toReal - (getQ cR idx.val).toReal| + |(getQ cI idx.val).toReal|) /
              (harmonicNuQ lm.1 lm.2).toReal) * (getQ bErr lm.1).toReal *
            (poly2QL1 (poly2QSubLin U sx mid half)).toReal := by ring
    have hb3 : ‖e_mid - e_int‖ ≤ err_round.toReal := by
      have heval := eval_buildResidual2DQ L c0 sx hc0R hsxR bR bI cR cI x z
      set res := buildResidual2DQ L c0 sx bR bI cR cI
      set eR_q : Poly2Q := cert.eR_int.map (fun (r : List ℤ) => r.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs))
      set eI_q : Poly2Q := cert.eI_int.map (fun (r : List ℤ) => r.map (fun (x : ℤ) => QInt.mkQ x cert.scale.natAbs))
      have hsub_eq : e_mid - e_int =
          (evalPoly2Q (poly2QAdd res.1 (poly2QScale (QInt.ofInt (-1)) eR_q)) tx ξ : ℂ) +
          (evalPoly2Q (poly2QAdd res.2 (poly2QScale (QInt.ofInt (-1)) eI_q)) tx ξ : ℂ) * Complex.I := by
        have he_mid_eq : e_mid = (evalPoly2Q res.1 tx ξ : ℂ) + (evalPoly2Q res.2 tx ξ : ℂ) * Complex.I := heval.symm
        rw [he_mid_eq]
        simp only [e_int, evalPoly2Q_add, evalPoly2Q_neg, eR_q, eI_q,
                   evalPoly2Q_intDiv cert.eR_int cert.scale hS_pos tx ξ,
                   evalPoly2Q_intDiv cert.eI_int cert.scale hS_pos tx ξ]
        push_cast; ring
      rw [hsub_eq]
      have htri := norm_real_add_imag_le
        (evalPoly2Q (poly2QAdd res.1 (poly2QScale (QInt.ofInt (-1)) eR_q)) tx ξ)
        (evalPoly2Q (poly2QAdd res.2 (poly2QScale (QInt.ofInt (-1)) eI_q)) tx ξ)
      have hl1R := abs_evalPoly2Q_le_l1 (poly2QAdd res.1 (poly2QScale (QInt.ofInt (-1)) eR_q)) tx ξ htx hξ
      have hl1I := abs_evalPoly2Q_le_l1 (poly2QAdd res.2 (poly2QScale (QInt.ofInt (-1)) eI_q)) tx ξ htx hξ
      have hroundR : (poly2QL1 (poly2QAdd res.1 (poly2QScale (QInt.ofInt (-1)) eR_q))).toReal +
                     (poly2QL1 (poly2QAdd res.2 (poly2QScale (QInt.ofInt (-1)) eI_q))).toReal ≤ err_round.toReal := by
        simpa [QInt.toReal_add] using QInt.leB_sound hround
      linarith
    have hb4 : ‖e_int‖ ≤ r_lean.toReal := by
      have hw1 := hw1_nonneg x y z hsph_j hcap_j
      have hsos := checkPutinarCert2D_sound cert hcert tx ξ htx hξ hw1
      have hnorm_sq : ‖e_int‖ ^ 2 =
          (evalPoly2 cert.eR_int tx ξ / (cert.scale : ℝ)) ^ 2 +
          (evalPoly2 cert.eI_int tx ξ / (cert.scale : ℝ)) ^ 2 := by
        simpa [e_int] using norm_sq_real_add_imag
          (evalPoly2 cert.eR_int tx ξ / (cert.scale : ℝ))
          (evalPoly2 cert.eI_int tx ξ / (cert.scale : ℝ))
      have hsq_le : ‖e_int‖ ^ 2 ≤ r_lean.toReal ^ 2 := by
        rw [hnorm_sq, hr_lean_eq]; exact hsos
      nlinarith [norm_nonneg e_int, hr_lean_pos]
    rw [hsplit]
    have h4 : ‖(d j - dL) + ((dL - hq) - e_mid) + (e_mid - e_int) + e_int‖ ≤
        ‖d j - dL‖ + ‖(dL - hq) - e_mid‖ + ‖e_mid - e_int‖ + ‖e_int‖ := by
      have h12 := norm_add_le ((d j - dL) + ((dL - hq) - e_mid) + (e_mid - e_int)) e_int
      have h13 := norm_add_le ((d j - dL) + ((dL - hq) - e_mid)) (e_mid - e_int)
      have h14 := norm_add_le (d j - dL) ((dL - hq) - e_mid)
      linarith
    linarith
  have hmain := dual_kernel_df_ceiling
    r w d
    (fun (idx : Fin (evenModesList L).length) (p : ℝ × ℝ × ℝ) =>
      evalPoly2Q (harmonicPoly2Q ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2) p.1 p.2.2)
    (fun (idx : Fin (evenModesList L).length) =>
      (harmonicNuQ ((evenModesList L)[idx]).1 ((evenModesList L)[idx]).2).toReal)
    (fun (idx : Fin (evenModesList L).length) =>
      Complex.I ^ ((evenModesList L)[idx]).1 *
        b_true ⟨((evenModesList L)[idx]).1, evenModesList_fst_lt L idx⟩)
    (fun (idx : Fin (evenModesList L).length) =>
      (((getQ cR idx.val).toReal : ℂ) + ((getQ cI idx.val).toReal : ℂ) * Complex.I))
    γ₀.toReal s_ub.toReal R_tot.toReal P_diff
    hγ0R hs_nnR hs_ubR hR_nn
    hnu_pos
    h_dist h_wng h_res_all h_parseval
    (by rw [← hQ_eq]; exact hQ_posR)
    hbr_posR
  rw [← hQ_eq] at hmain
  exact le_trans hmain.2 hDF_R

end SphericalCapBeamforming

end
