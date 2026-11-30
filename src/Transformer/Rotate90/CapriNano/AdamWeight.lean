module

public import Transformer.Rotate90.CapriNano.Adam

/-!
# The weight update of AdamW on the grid

The direction is a quotient of a corrected first moment by a corrected
root. A lower bound of the denominator over a group of coordinates turns
the errors of both into an error of the weight.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

/-- The bias corrections after `T` updates and their grid approximations. -/
structure Corrections (q k1 k2 : ℕ) (κ1 κ2 : ℝ) : Prop where
  one_le : 1 ≤ κ1
  one_le' : 1 ≤ κ2
  le : κ2 ≤ 8
  near : |κ1 - k1 * ulp q| ≤ ulp q
  near' : |κ2 - k2 * ulp q| ≤ ulp q

/-- Multipliers that bound the weight's error in terms of the moments' errors. -/
structure Multipliers (C : AdamConst) (R dmin qmax dlow j1 j2 : ℕ) : Prop where
  pos : 0 < dlow
  low : dlow + (8 * R + 2048) * 2 ^ C.q ≤ dmin
  first : C.a * (C.k1 + 1) * 2 ^ C.q * 2 ^ 32 ≤ j1 * (100 * dlow)
  second : (qmax + 1) * (C.k2 + 1) * 2 ^ 32 ≤ j2 * dlow

variable {C : AdamConst}

private theorem denominator_bounds {R dmin dlow den E x' : ℕ} {κ1 κ2 s' ε : ℝ} (hκ : Corrections C.q C.k1 C.k2 κ1 κ2)
    (hden : den = C.k2 * x' + E) (hε : |ε - E * (ulp C.q * ulp C.q)| ≤ ulp C.q * ulp C.q)
    (hs : |s' - x' * ulp C.q| ≤ R * ulp C.q) (hx : x' * ulp C.q ≤ 1024)
    (hlow : dlow + (8 * R + 2048) * 2 ^ C.q ≤ dmin) (hd : dmin ≤ den) :
    |den * (ulp C.q * ulp C.q) - (κ2 * s' + ε)| ≤ κ2 * |s' - x' * ulp C.q| + 1025 * ulp C.q ∧
      dlow * (ulp C.q * ulp C.q) ≤ κ2 * s' + ε := by
  have hu := ulp_pos C.q
  have hu1 : ulp C.q ≤ 1 := by
    rw [ulp, div_le_one (by positivity)]
    exact one_le_pow₀ (by norm_num)
  have hx0 : 0 ≤ x' * ulp C.q := by positivity
  set u := ulp C.q
  have hκ0 : 0 ≤ κ2 := by linarith [hκ.one_le']
  have e : den * (u * u) - (κ2 * s' + ε) =
      -(κ2 * (s' - x' * u)) - (κ2 - C.k2 * u) * (x' * u) - (ε - E * (u * u)) := by
    rw [hden]
    push_cast
    ring
  have h₁ : |den * (u * u) - (κ2 * s' + ε)| ≤ κ2 * |s' - x' * u| + 1025 * u := by
    rw [e]
    refine (abs_sub _ _).trans ((add_le_add_left (abs_sub _ _) _).trans ?_)
    rw [abs_neg, abs_mul, abs_mul, abs_of_nonneg hκ0, abs_of_nonneg hx0]
    have t₁ := mul_le_mul hκ.near' hx hx0 hu.le
    nlinarith
  refine ⟨h₁, ?_⟩
  have h₂ : (dlow : ℝ) + (8 * R + 2048) * 2 ^ C.q ≤ den := by exact_mod_cast hlow.trans hd
  have h₃ : (8 * R + 2048) * u ≤ ((8 * R + 2048) * 2 ^ C.q : ℝ) * (u * u) := by
    rw [mul_assoc _ (2 ^ C.q) (u * u), ← mul_assoc (2 ^ C.q) u u, two_pow_mul_ulp, one_mul]
  have h₄ := mul_le_mul_of_nonneg_right h₂ (mul_pos hu hu).le
  have h₅ : κ2 * |s' - x' * u| ≤ 8 * (R * u) := mul_le_mul hκ.le hs (abs_nonneg _) (by norm_num)
  have h₆ := (abs_le.1 h₁).2
  nlinarith

theorem direction_bounds {R dmin qmax dlow j1 j2 den E M' x' Q : ℕ} {κ1 κ2 m' s' ε : ℝ}
    (hκ : Corrections C.q C.k1 C.k2 κ1 κ2) (hJ : Multipliers C R dmin qmax dlow j1 j2) (hden : den = C.k2 * x' + E)
    (hε : |ε - E * (ulp C.q * ulp C.q)| ≤ ulp C.q * ulp C.q)
    (hs : |s' - x' * ulp C.q| ≤ R * ulp C.q) (hx : x' * ulp C.q ≤ 1024) (hM : |dec C.q (C.q + 10) M'| ≤ 1024)
    (hd : dmin ≤ den) (hQ : Q = C.a * C.k1 * (M' - 2 ^ (C.q + 10) + (2 ^ (C.q + 10) - M')) * 2 ^ C.q / (100 * den))
    (hq : Q ≤ qmax) :
    ∃ t : ℝ, |t| = C.a / 100 * |C.k1 * ulp C.q * dec C.q (C.q + 10) M' / (den * (ulp C.q * ulp C.q))| ∧
      t = C.a / 100 * (C.k1 * ulp C.q * dec C.q (C.q + 10) M' / (den * (ulp C.q * ulp C.q))) ∧
      |(|t| - Q * ulp C.q)| ≤ ulp C.q ∧
      |C.a / 100 * (κ1 * m' / (κ2 * s' + ε)) - t| ≤ fx j1 * (|m' - dec C.q (C.q + 10) M'| + 1024 * ulp C.q) +
        fx j2 * (|s' - x' * ulp C.q| + 1025 * ulp C.q) := by
  obtain ⟨hD₁, hD₂⟩ := denominator_bounds hκ hden hε hs hx hJ.low hd
  have hu := ulp_pos C.q
  set u := ulp C.q
  set μ := dec C.q (C.q + 10) M'
  have hqu : (2 : ℝ) ^ C.q * u = 1 := two_pow_mul_ulp C.q
  have hdl : (0 : ℝ) < dlow := by exact_mod_cast hJ.pos
  have hdn : (dlow : ℝ) ≤ den := by
    have : dlow ≤ den := le_trans (le_trans (Nat.le_add_right _ _) hJ.low) hd
    exact_mod_cast this
  have hden0 : (0 : ℝ) < den := lt_of_lt_of_le hdl hdn
  have ha : (0 : ℝ) ≤ C.a / 100 := by positivity
  have hDL : 0 < dlow * (u * u) := by positivity
  set DL := dlow * (u * u)
  set D := κ2 * s' + ε
  have hDpos : 0 < D := lt_of_lt_of_le hDL hD₂
  set D' := den * (u * u)
  have hD'pos : 0 < D' := by positivity
  set t := C.a / 100 * (C.k1 * u * μ / D') with ht
  have habs : |t| = C.a / 100 * |C.k1 * u * μ / D'| := by rw [ht, abs_mul, abs_of_nonneg ha]
  have hμ : |μ| = ((M' - 2 ^ (C.q + 10) + (2 ^ (C.q + 10) - M') : ℕ) : ℝ) * u := by
    rw [abs_sub_add_sub]
    push_cast
    change |dec C.q (C.q + 10) M'| = _
    rw [dec, abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ C.q), div_eq_mul_one_div]
    rfl
  have htQ : |t| = ((C.a * C.k1 * (M' - 2 ^ (C.q + 10) + (2 ^ (C.q + 10) - M')) * 2 ^ C.q : ℕ) : ℝ) /
      ((100 * den : ℕ) : ℝ) * u := by
    rw [habs, abs_div, abs_mul, abs_mul, abs_of_pos hD'pos, abs_of_pos hu, Nat.abs_cast, hμ]
    push_cast
    simp only [D']
    have h1 : u = 1 / 2 ^ C.q := rfl
    generalize ((M' - 2 ^ (C.q + 10) : ℕ) : ℝ) + ((2 ^ (C.q + 10) - M' : ℕ) : ℝ) = z
    rw [h1]
    field_simp
  have hb : 0 < 100 * den := by
    have : 0 < den := by exact_mod_cast hden0
    omega
  obtain ⟨q₁, q₂⟩ := div_floor (a := C.a * C.k1 * (M' - 2 ^ (C.q + 10) + (2 ^ (C.q + 10) - M')) * 2 ^ C.q) hb
  rw [← hQ] at q₁ q₂
  have hQ1 : |(|t| - Q * u)| ≤ u := by
    rw [htQ, ← sub_mul, abs_mul, abs_of_pos hu]
    exact mul_le_of_le_one_left hu.le (abs_le.2 ⟨by linarith, by linarith⟩)
  refine ⟨t, habs, rfl, hQ1, ?_⟩
  have hQmax : |t| ≤ (qmax + 1) * u := by
    have h1 := (abs_le.1 hQ1).2
    have h2 : (Q : ℝ) * u ≤ qmax * u := mul_le_mul_of_nonneg_right (by exact_mod_cast hq) hu.le
    linarith
  have J1 : C.a / 100 * κ1 / DL ≤ fx j1 := by
    have h1 : κ1 ≤ (C.k1 + 1) * u := by linarith [(abs_le.1 hκ.near).2]
    have h2 : (C.a * (C.k1 + 1) * 2 ^ C.q * 2 ^ 32 : ℝ) ≤ j1 * (100 * dlow) := by exact_mod_cast hJ.first
    rw [div_le_iff₀ hDL, fx]
    calc C.a / 100 * κ1 ≤ C.a / 100 * ((C.k1 + 1) * u) := mul_le_mul_of_nonneg_left h1 ha
      _ = C.a * (C.k1 + 1) * 2 ^ C.q * 2 ^ 32 * (u * u / (100 * 2 ^ 32)) := by
          have : (C.k1 + 1 : ℝ) * u = (C.k1 + 1) * ((2 ^ C.q * u) * u) := by rw [hqu, one_mul]
          rw [this]
          ring
      _ ≤ j1 * (100 * dlow) * (u * u / (100 * 2 ^ 32)) := mul_le_mul_of_nonneg_right h2 (by positivity)
      _ = _ := by simp only [DL]; ring
  have J1' : C.a / 100 / DL ≤ fx j1 := le_trans (by
    refine div_le_div_of_nonneg_right ?_ hDL.le
    nlinarith [hκ.one_le]) J1
  have J2 : |t| * κ2 / DL ≤ fx j2 := by
    have h1 : κ2 ≤ (C.k2 + 1) * u := by linarith [(abs_le.1 hκ.near').2]
    have h2 : ((qmax + 1) * (C.k2 + 1) * 2 ^ 32 : ℝ) ≤ j2 * dlow := by exact_mod_cast hJ.second
    rw [div_le_iff₀ hDL, fx]
    calc |t| * κ2 ≤ (qmax + 1) * u * ((C.k2 + 1) * u) :=
          mul_le_mul hQmax h1 (by linarith [hκ.one_le']) (by positivity)
      _ = (qmax + 1) * (C.k2 + 1) * 2 ^ 32 * (u * u / 2 ^ 32) := by ring
      _ ≤ j2 * dlow * (u * u / 2 ^ 32) := mul_le_mul_of_nonneg_right h2 (by positivity)
      _ = _ := by simp only [DL]; ring
  have J2' : |t| / DL ≤ fx j2 := le_trans (by
    refine div_le_div_of_nonneg_right ?_ hDL.le
    nlinarith [hκ.one_le', abs_nonneg t]) J2
  have hnum : |κ1 * m' - C.k1 * u * μ| ≤ κ1 * |m' - μ| + 1024 * u := by
    have e : κ1 * m' - C.k1 * u * μ = κ1 * (m' - μ) + (κ1 - C.k1 * u) * μ := by ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_pos (by linarith [hκ.one_le] : 0 < κ1)]
    have := mul_le_mul hκ.near hM (abs_nonneg _) hu.le
    linarith
  have e : C.a / 100 * (κ1 * m' / D) - t = C.a / 100 / D * (κ1 * m' - C.k1 * u * μ) + t / D * (D' - D) := by
    rw [ht]
    field_simp
    ring
  rw [e]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_div t, abs_of_pos hDpos, abs_of_nonneg (by positivity : 0 ≤ C.a / 100 / D)]
  have d₁ : C.a / 100 / D ≤ C.a / 100 / DL := div_le_div_of_nonneg_left ha hDL hD₂
  have d₂ : |t| / D ≤ |t| / DL := div_le_div_of_nonneg_left (abs_nonneg t) hDL hD₂
  have b₁ := mul_le_mul d₁ hnum (abs_nonneg _) (by positivity)
  have b₂ := mul_le_mul d₂ hD₁ (abs_nonneg _) (by positivity)
  have hm0 := abs_nonneg (m' - μ)
  have hs0 := abs_nonneg (s' - x' * u)
  have c₁ : C.a / 100 / DL * (κ1 * |m' - μ| + 1024 * u) ≤ fx j1 * (|m' - μ| + 1024 * u) := by
    have e1 : C.a / 100 / DL * (κ1 * |m' - μ| + 1024 * u) = C.a / 100 * κ1 / DL * |m' - μ| + C.a / 100 / DL * (1024 * u) := by ring
    rw [e1, mul_add]
    exact add_le_add (mul_le_mul_of_nonneg_right J1 hm0) (mul_le_mul_of_nonneg_right J1' (by positivity))
  have c₂ : |t| / DL * (κ2 * |s' - x' * u| + 1025 * u) ≤ fx j2 * (|s' - x' * u| + 1025 * u) := by
    have e1 : |t| / DL * (κ2 * |s' - x' * u| + 1025 * u) = |t| * κ2 / DL * |s' - x' * u| + |t| / DL * (1025 * u) := by ring
    rw [e1, mul_add]
    exact add_le_add (mul_le_mul_of_nonneg_right J2 hs0) (mul_le_mul_of_nonneg_right J2' (by positivity))
  linarith

end

end Transformer.Rotate90.CapriNano
