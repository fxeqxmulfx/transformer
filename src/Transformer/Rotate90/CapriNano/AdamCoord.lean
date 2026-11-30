module

public import Transformer.Rotate90.CapriNano.AdamWeight

/-!
# The errors of a group of coordinates

Coordinates share a radius in groups: a row of the table or a matrix. The
radii before and after an update are related by three integer inequalities.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

variable {C : AdamConst} {p : ℕ}

private theorem base_bounds (hp : p = C.q + C.s) (ha : C.a ≤ 1000000) (W : ℕ) :
    |(1 - C.a / 1000000) * dec p (p + 10) W -
      dec C.q (C.q + 10) (((1000000 - C.a) * W + C.a * 2 ^ (p + 10)) / (1000000 * 2 ^ C.s))| ≤ ulp C.q := by
  have hu := ulp_pos C.q
  obtain ⟨d₁, d₂⟩ := div_floor (a := (1000000 - C.a) * W + C.a * 2 ^ (p + 10)) (b := 1000000 * 2 ^ C.s) (by positivity)
  have key : (1 - C.a / 1000000) * dec p (p + 10) W -
      dec C.q (C.q + 10) (((1000000 - C.a) * W + C.a * 2 ^ (p + 10)) / (1000000 * 2 ^ C.s)) =
      ((((1000000 - C.a) * W + C.a * 2 ^ (p + 10) : ℕ) : ℝ) / ((1000000 * 2 ^ C.s : ℕ) : ℝ) -
        ((((1000000 - C.a) * W + C.a * 2 ^ (p + 10)) / (1000000 * 2 ^ C.s) : ℕ) : ℝ)) * ulp C.q := by
    generalize ((((1000000 - C.a) * W + C.a * 2 ^ (p + 10)) / (1000000 * 2 ^ C.s) : ℕ) : ℕ) = z
    rw [Nat.cast_add, Nat.cast_mul (1000000 - C.a), Nat.cast_sub ha]
    push_cast
    unfold dec
    rw [hp, ulp, pow_add 2 (C.q + C.s) 10, pow_add 2 C.q C.s, pow_add 2 C.q 10]
    field_simp
    ring
  rw [key, abs_mul, abs_of_pos hu]
  exact mul_le_of_le_one_left hu.le (abs_le.2 ⟨by linarith, by linarith⟩)

/-- One coordinate of the weights after an update. -/
theorem weightK_spec (hp : p = C.q + C.s) (ha : C.a ≤ 1000000) {E R dmin qmax dlow j1 j2 W M' x' W' : ℕ}
    {κ1 κ2 w m' s' ε : ℝ} (hκ : Corrections C.q C.k1 C.k2 κ1 κ2) (hJ : Multipliers C R dmin qmax dlow j1 j2)
    (hε : |ε - E * (ulp C.q * ulp C.q)| ≤ ulp C.q * ulp C.q) (hs : |s' - x' * ulp C.q| ≤ R * ulp C.q)
    (hx : x' * ulp C.q ≤ 1024) (hM : |dec C.q (C.q + 10) M'| ≤ 1024) (h : weightK C E dmin qmax W M' x' W' = true) :
    |(1 - C.a / 1000000) * w - C.a / 100 * (κ1 * m' / (κ2 * s' + ε)) - dec C.q (C.q + 10) W'| ≤
      (1 - C.a / 1000000) * |w - dec p (p + 10) W| + (fx j1 * (|m' - dec C.q (C.q + 10) M'| + 1024 * ulp C.q) +
        fx j2 * (|s' - x' * ulp C.q| + 1025 * ulp C.q) + 2 * ulp C.q) := by
  simp only [weightK, force_eq] at h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  set Q := Nat.div (Nat.shiftLeft (Nat.mul (Nat.mul C.a C.k1) (Nat.add (Nat.sub M' (Nat.pow 2 (Nat.add C.q 10)))
    (Nat.sub (Nat.pow 2 (Nat.add C.q 10)) M'))) C.q) (Nat.mul 100 (Nat.add (Nat.mul C.k2 x') E)) with hQd
  have hQ : Q = C.a * C.k1 * (M' - 2 ^ (C.q + 10) + (2 ^ (C.q + 10) - M')) * 2 ^ C.q / (100 * (C.k2 * x' + E)) := by
    rw [hQd]
    change (C.a * C.k1 * (M' - 2 ^ (C.q + 10) + (2 ^ (C.q + 10) - M'))) <<< C.q / (100 * (C.k2 * x' + E)) = _
    rw [Nat.shiftLeft_eq]
  clear_value Q
  obtain ⟨t, htabs, ht, hQt, hdir⟩ := direction_bounds (m' := m') hκ hJ rfl hε hs hx hM (Nat.le_of_ble_eq_true h₁) hQ
    (Nat.le_of_ble_eq_true h₂)
  have hu := ulp_pos C.q
  have hb := base_bounds hp ha W
  set base := ((1000000 - C.a) * W + C.a * 2 ^ (p + 10)) / (1000000 * 2 ^ C.s) with hbase
  have hbeq : Nat.div (Nat.add (Nat.mul (Nat.sub 1000000 C.a) W) (Nat.shiftLeft C.a (Nat.add (Nat.add C.q C.s) 10)))
      (Nat.shiftLeft 1000000 C.s) = base := by
    rw [hbase, hp]
    change ((1000000 - C.a) * W + C.a <<< (C.q + C.s + 10)) / (1000000 <<< C.s) = _
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]
  rw [hbeq] at h
  clear_value base
  have hbr : dec C.q (C.q + 10) W' = dec C.q (C.q + 10) base - t + (t - (dec C.q (C.q + 10) base - dec C.q (C.q + 10) W')) := by ring
  have hdW : |t - (dec C.q (C.q + 10) base - dec C.q (C.q + 10) W')| ≤ ulp C.q := by
    have hk : 0 ≤ C.a / 100 * ((C.k1 : ℝ) * ulp C.q / (((C.k2 * x' + E : ℕ) : ℝ) * (ulp C.q * ulp C.q))) := by positivity
    have ht' : t = C.a / 100 * ((C.k1 : ℝ) * ulp C.q / (((C.k2 * x' + E : ℕ) : ℝ) * (ulp C.q * ulp C.q))) *
        dec C.q (C.q + 10) M' := by rw [ht]; ring
    have hdd (a b : ℕ) : dec C.q (C.q + 10) a - dec C.q (C.q + 10) b = ((a : ℝ) - b) * ulp C.q := by
      unfold dec ulp
      ring
    rw [hdd]
    by_cases hG : 2 ^ (C.q + 10) ≤ M'
    · have hμ : 0 ≤ dec C.q (C.q + 10) M' := by
        have : (2 : ℝ) ^ (C.q + 10) ≤ M' := by exact_mod_cast hG
        unfold dec
        exact div_nonneg (by linarith) (by positivity)
      have ht0 : 0 ≤ t := ht' ▸ mul_nonneg hk hμ
      have hG' : Nat.ble (Nat.pow 2 (Nat.add C.q 10)) M' = true := Nat.ble_eq_true_of_le hG
      rw [hG'] at h
      have e : W' + Q = base := Nat.eq_of_beq_eq_true h
      rw [← e, Nat.cast_add, add_sub_cancel_left]
      rwa [abs_of_nonneg ht0] at hQt
    · have hG2 := Nat.lt_of_not_le hG
      have hμ : dec C.q (C.q + 10) M' ≤ 0 := by
        have : (M' : ℝ) ≤ (2 : ℝ) ^ (C.q + 10) := by exact_mod_cast hG2.le
        unfold dec
        exact div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)
      have ht0 : t ≤ 0 := ht' ▸ mul_nonpos_of_nonneg_of_nonpos hk hμ
      have hG' : Nat.ble (Nat.pow 2 (Nat.add C.q 10)) M' = false := by
        rw [← Bool.not_eq_true]
        exact fun hb => hG (Nat.le_of_ble_eq_true hb)
      rw [hG'] at h
      have e : W' = base + Q := Nat.eq_of_beq_eq_true h
      rw [abs_of_nonpos ht0] at hQt
      rw [e, Nat.cast_add, ← abs_neg]
      refine le_trans (le_of_eq ?_) hQt
      congr 1
      ring
  have h1a : (0 : ℝ) ≤ 1 - C.a / 1000000 := by
    have : (C.a : ℝ) ≤ 1000000 := by exact_mod_cast ha
    linarith [div_le_one_of_le₀ this (by norm_num)]
  have e : (1 - C.a / 1000000) * w - C.a / 100 * (κ1 * m' / (κ2 * s' + ε)) - dec C.q (C.q + 10) W' =
      (1 - C.a / 1000000) * (w - dec p (p + 10) W) + ((1 - C.a / 1000000) * dec p (p + 10) W - dec C.q (C.q + 10) base) -
        (C.a / 100 * (κ1 * m' / (κ2 * s' + ε)) - t) - (t - (dec C.q (C.q + 10) base - dec C.q (C.q + 10) W')) := by ring
  rw [e]
  refine (abs_sub _ _).trans ?_
  have i₁ := abs_sub ((1 - C.a / 1000000) * (w - dec p (p + 10) W) +
    ((1 - C.a / 1000000) * dec p (p + 10) W - dec C.q (C.q + 10) base)) (C.a / 100 * (κ1 * m' / (κ2 * s' + ε)) - t)
  have i₂ := abs_add_le ((1 - C.a / 1000000) * (w - dec p (p + 10) W))
    ((1 - C.a / 1000000) * dec p (p + 10) W - dec C.q (C.q + 10) base)
  rw [abs_mul, abs_of_nonneg h1a] at i₂
  linarith

end

end Transformer.Rotate90.CapriNano
