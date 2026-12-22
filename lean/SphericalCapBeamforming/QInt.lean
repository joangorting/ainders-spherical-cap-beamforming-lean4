module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic

@[expose] public section

namespace SphericalCapBeamforming

/-!
# Pure-Kernel Reducible Exact Rationals (`QInt`)

In Lean 4.36.0's module system, `Rat.add` / `Rat.mul` / `Rat.inv` are not exposed for kernel
`decide` reduction. `QInt` stores an exact reduced rational `num / (denPred + 1)` using only
kernel-native `Int` and `Nat` arithmetic with `Nat.gcd` normalization, enabling fast pure-kernel
`by decide` verification with zero `native_decide` and zero custom axioms.
-/

structure QInt where
  num : ℤ
  denPred : ℕ
deriving DecidableEq

namespace QInt

def den (q : QInt) : ℕ := q.denPred + 1

def zero : QInt := ⟨0, 0⟩
def one : QInt := ⟨1, 0⟩
def ofInt (z : ℤ) : QInt := ⟨z, 0⟩
def ofNat (n : ℕ) : QInt := ⟨(n : ℤ), 0⟩

def mkQ (n : ℤ) (d : ℕ) : QInt :=
  if d = 0 then ⟨0, 0⟩
  else
    let g := Nat.gcd n.natAbs d
    ⟨n / (g : ℤ), d / g - 1⟩

noncomputable def toReal (q : QInt) : ℝ := (q.num : ℝ) / ((q.denPred + 1 : ℕ) : ℝ)

def neg (a : QInt) : QInt := ⟨-a.num, a.denPred⟩
def abs (a : QInt) : QInt := ⟨(a.num.natAbs : ℤ), a.denPred⟩
def add (a b : QInt) : QInt :=
  mkQ (a.num * (b.den : ℤ) + b.num * (a.den : ℤ)) (a.den * b.den)
def sub (a b : QInt) : QInt :=
  mkQ (a.num * (b.den : ℤ) - b.num * (a.den : ℤ)) (a.den * b.den)
def mul (a b : QInt) : QInt :=
  mkQ (a.num * b.num) (a.den * b.den)
def div (a b : QInt) : QInt :=
  if b.num > 0 then mkQ (a.num * (b.den : ℤ)) (a.den * b.num.natAbs)
  else if b.num < 0 then mkQ (-(a.num * (b.den : ℤ))) (a.den * b.num.natAbs)
  else zero

def leB (a b : QInt) : Bool :=
  decide (a.num * (b.den : ℤ) ≤ b.num * (a.den : ℤ))

def ltB (a b : QInt) : Bool :=
  decide (a.num * (b.den : ℤ) < b.num * (a.den : ℤ))

def eq0B (a : QInt) : Bool := decide (a.num = 0)

lemma den_pos (q : QInt) : 0 < q.den := Nat.succ_pos q.denPred

lemma den_real_pos (q : QInt) : (0 : ℝ) < (q.den : ℝ) := by
  exact_mod_cast den_pos q

lemma toReal_eq (q : QInt) : q.toReal = (q.num : ℝ) / (q.den : ℝ) := rfl

lemma toReal_zero : zero.toReal = 0 := by simp [zero, toReal]
lemma toReal_one : one.toReal = 1 := by simp [one, toReal]
lemma toReal_ofInt (z : ℤ) : (ofInt z).toReal = (z : ℝ) := by simp [ofInt, toReal]
lemma toReal_ofNat (n : ℕ) : (ofNat n).toReal = (n : ℝ) := by simp [ofNat, toReal]

lemma toReal_mkQ (n : ℤ) (d : ℕ) (hd : 0 < d) :
    (mkQ n d).toReal = (n : ℝ) / (d : ℝ) := by
  unfold mkQ
  have hd0 : d ≠ 0 := Nat.ne_of_gt hd
  split_ifs with h
  · exact absurd h hd0
  set g := Nat.gcd n.natAbs d
  have hg_pos : 0 < g := Nat.gcd_pos_of_pos_right n.natAbs hd
  have hg_dvd_d : g ∣ d := Nat.gcd_dvd_right n.natAbs d
  have hg_dvd_n_abs : g ∣ n.natAbs := Nat.gcd_dvd_left n.natAbs d
  have hg_dvd_n : (g : ℤ) ∣ n := Int.ofNat_dvd_left.mpr hg_dvd_n_abs
  have hd_div_pos : 0 < d / g := Nat.div_pos (Nat.le_of_dvd hd hg_dvd_d) hg_pos
  have hd_mul : (d / g) * g = d := Nat.div_mul_cancel hg_dvd_d
  have hn_mul : (n / (g : ℤ)) * (g : ℤ) = n := Int.ediv_mul_cancel hg_dvd_n
  have hpred : d / g - 1 + 1 = d / g := Nat.sub_add_cancel hd_div_pos
  simp only [toReal, hpred]
  have hd_r_ne : (d : ℝ) ≠ 0 := by exact_mod_cast hd0
  have hdg_r_ne : ((d / g : ℕ) : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt hd_div_pos
  have hd_mul_r : ((d / g : ℕ) : ℝ) * (g : ℝ) = (d : ℝ) := by exact_mod_cast hd_mul
  have hn_mul_r : ((n / (g : ℤ) : ℤ) : ℝ) * (g : ℝ) = (n : ℝ) := by exact_mod_cast hn_mul
  field_simp [hdg_r_ne, hd_r_ne]
  calc ((n / (g : ℤ) : ℤ) : ℝ) * (d : ℝ)
      = ((n / (g : ℤ) : ℤ) : ℝ) * (((d / g : ℕ) : ℝ) * (g : ℝ)) := by rw [hd_mul_r]
    _ = (((n / (g : ℤ) : ℤ) : ℝ) * (g : ℝ)) * ((d / g : ℕ) : ℝ) := by ring
    _ = (n : ℝ) * ((d / g : ℕ) : ℝ) := by rw [hn_mul_r]
    _ = ((d / g : ℕ) : ℝ) * (n : ℝ) := by ring

lemma toReal_neg (a : QInt) : a.neg.toReal = -a.toReal := by
  simp [neg, toReal, neg_div]

lemma toReal_abs (a : QInt) : a.abs.toReal = |a.toReal| := by
  simp only [abs, toReal, abs_div]
  have hden : (0 : ℝ) < ((a.denPred + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos a.denPred
  rw [abs_of_pos hden]
  congr 1
  exact_mod_cast (Int.natCast_natAbs a.num).symm

lemma toReal_add (a b : QInt) : (a.add b).toReal = a.toReal + b.toReal := by
  unfold add
  rw [toReal_mkQ _ _ (Nat.mul_pos (den_pos a) (den_pos b))]
  simp only [toReal_eq]
  have ha : (a.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos a)
  have hb : (b.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos b)
  push_cast; field_simp [ha, hb]

lemma toReal_sub (a b : QInt) : (a.sub b).toReal = a.toReal - b.toReal := by
  unfold sub
  rw [toReal_mkQ _ _ (Nat.mul_pos (den_pos a) (den_pos b))]
  simp only [toReal_eq]
  have ha : (a.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos a)
  have hb : (b.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos b)
  push_cast; field_simp [ha, hb]

lemma toReal_mul (a b : QInt) : (a.mul b).toReal = a.toReal * b.toReal := by
  unfold mul
  rw [toReal_mkQ _ _ (Nat.mul_pos (den_pos a) (den_pos b))]
  simp only [toReal_eq]
  have ha : (a.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos a)
  have hb : (b.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos b)
  push_cast; field_simp [ha, hb]

lemma toReal_div (a b : QInt) (hb : b.toReal ≠ 0) :
    (a.div b).toReal = a.toReal / b.toReal := by
  have hbnum : b.num ≠ 0 := by
    intro h0; apply hb; simp [toReal, h0]
  unfold div
  have hbn_pos : 0 < b.num.natAbs := Int.natAbs_pos.mpr hbnum
  have ha_ne : (a.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos a)
  have hb_ne : (b.den : ℝ) ≠ 0 := ne_of_gt (den_real_pos b)
  have hbn_r_ne : (b.num : ℝ) ≠ 0 := by exact_mod_cast hbnum
  split_ifs with hp hn
  · rw [toReal_mkQ _ _ (Nat.mul_pos (den_pos a) hbn_pos)]
    have hnat : (b.num.natAbs : ℝ) = (b.num : ℝ) := by
      have h1 : ((b.num.natAbs : ℤ) : ℝ) = (b.num : ℝ) := by
        rw [Int.natAbs_of_nonneg (le_of_lt hp)]
      simpa using h1
    simp only [toReal_eq]; push_cast; rw [hnat]; field_simp [ha_ne, hb_ne, hbn_r_ne]
  · rw [toReal_mkQ _ _ (Nat.mul_pos (den_pos a) hbn_pos)]
    have hnat : (b.num.natAbs : ℝ) = -(b.num : ℝ) := by
      have h1 : ((b.num.natAbs : ℤ) : ℝ) = ((-b.num : ℤ) : ℝ) := by
        rw [Int.ofNat_natAbs_of_nonpos (le_of_lt hn)]
      simpa using h1
    simp only [toReal_eq]; push_cast; rw [hnat]; field_simp [ha_ne, hb_ne, hbn_r_ne]
  · exfalso; omega

lemma leB_sound {a b : QInt} (h : leB a b = true) : a.toReal ≤ b.toReal := by
  unfold leB at h; simp only [decide_eq_true_eq] at h
  have hr : (a.num : ℝ) * (b.den : ℝ) ≤ (b.num : ℝ) * (a.den : ℝ) := by exact_mod_cast h
  simp only [toReal_eq]
  exact (div_le_div_iff₀ (den_real_pos a) (den_real_pos b)).mpr hr

lemma ltB_sound {a b : QInt} (h : ltB a b = true) : a.toReal < b.toReal := by
  unfold ltB at h; simp only [decide_eq_true_eq] at h
  have hr : (a.num : ℝ) * (b.den : ℝ) < (b.num : ℝ) * (a.den : ℝ) := by exact_mod_cast h
  simp only [toReal_eq]
  exact (div_lt_div_iff₀ (den_real_pos a) (den_real_pos b)).mpr hr

lemma eq0B_sound {a : QInt} (h : eq0B a = true) : a.toReal = 0 := by
  unfold eq0B at h; simp only [decide_eq_true_eq] at h
  simp [toReal, h]

lemma toReal_nonneg_of_abs (a : QInt) : 0 ≤ a.abs.toReal := by
  rw [toReal_abs]; exact abs_nonneg _

end QInt

end SphericalCapBeamforming

end
