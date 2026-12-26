module

public import Transformer.TwoBases.HiddenPairs.RowWeight

/-!
# The weights when all hidden pairs are on one row

Source: the construction for `experiments/hidden_pair_margin/README.md`, § *What it found*, the row
`x = 0`. Let every pair off the row `x₀` be seen, and `s` pairs on it. A seen pair of the row gets the
weight `|G| / s`, a hidden one `0`, and the other rows make up for it (`RowWeight`).

`exists_balanced_of_hidden_row`: with `6 |G| ≤ s²` these weights are positive on the seen pairs, and
along every answer their squared distances from `1` add up to at most `0.41² |G|`. The square of the
one weight on the row is `(|G| / s)² ≤ |G| / 6`, and this is where the root of `|G|` comes from.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The deviation of a row of which the second inputs `values` are seen: `-1` on a hidden pair, and
the same number on every seen one. -/
noncomputable def evenDeviation (values : Finset G) (y : G) : ℝ :=
  if y ∈ values then Fintype.card G / #values - 1 else -1

omit [AddCommGroup G] in
lemma sum_evenDeviation {values : Finset G} (nonempty : values.Nonempty) :
    ∑ y, evenDeviation values y = 0 := by
  have count : (#values : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr nonempty.card_ne_zero
  have term (y : G) : evenDeviation values y =
      (if y ∈ values then (Fintype.card G / #values : ℝ) else 0) - 1 := by
    rw [evenDeviation]
    split_ifs <;> ring
  simp only [term, sum_sub_distrib, sum_ite_mem, univ_inter, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

omit [AddCommGroup G] in
lemma sum_sq_evenDeviation {values : Finset G} (nonempty : values.Nonempty) :
    ∑ y, evenDeviation values y ^ 2 = Fintype.card G * (Fintype.card G / #values - 1 : ℝ) := by
  have count : (#values : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr nonempty.card_ne_zero
  have term (y : G) : evenDeviation values y ^ 2 =
      (if y ∈ values then ((Fintype.card G / #values - 1) ^ 2 - 1 : ℝ) else 0) + 1 := by
    rw [evenDeviation]
    split_ifs <;> ring
  simp only [term, sum_add_distrib, sum_ite_mem, univ_inter, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- The arithmetic of the spread: `a = |G| / s` with `a² ≤ |G| / 6`, on an answer that meets the row
in a seen pair or in a hidden one. -/
lemma line_energy_bound {n a t : ℝ} (n_ge : 6 ≤ n) (a_ge : 1 ≤ a) (a_le : 6 * a ^ 2 ≤ n)
    (value : t = a - 1 ∨ t = -1 ∧ 8 ≤ n) :
    t ^ 2 + (n * (a - 1) + (n - 4) * t ^ 2) / (n - 2) ^ 2 ≤ (41 / 100) ^ 2 * n := by
  have positive : 0 < (n - 2) ^ 2 := by nlinarith
  have total : t ^ 2 + (n * (a - 1) + (n - 4) * t ^ 2) / (n - 2) ^ 2 =
      (t ^ 2 * (n - 2) ^ 2 + (n * (a - 1) + (n - 4) * t ^ 2)) / (n - 2) ^ 2 := by
    rw [add_div (t ^ 2 * (n - 2) ^ 2), mul_div_cancel_right₀ _ positive.ne']
  rw [total, div_le_iff₀ positive]
  have a_le_square : a ≤ a ^ 2 := by nlinarith
  rcases value with rfl | ⟨rfl, eight⟩
  · have first : (a - 1) ^ 2 ≤ n / 6 - 1 := by nlinarith
    have second : a - 1 ≤ n / 6 - 1 := by linarith
    calc (a - 1) ^ 2 * (n - 2) ^ 2 + (n * (a - 1) + (n - 4) * (a - 1) ^ 2)
        = (a - 1) ^ 2 * (n * (n - 3)) + n * (a - 1) := by ring
      _ ≤ (n / 6 - 1) * (n * (n - 3)) + n * (n / 6 - 1) := by
          have : 0 ≤ n * (n - 3) := by nlinarith
          have : 0 ≤ n := by linarith
          gcongr
      _ = n * (n - 2) * (n / 6 - 1) := by ring
      _ ≤ n * (n - 2) * ((41 / 100) ^ 2 * (n - 2)) := by
          have : 0 ≤ n * (n - 2) := by nlinarith
          gcongr
          linarith
      _ = _ := by ring
  · have product : n * a ≤ n * (n / 6) := by
      have : 0 ≤ n := by linarith
      gcongr
      linarith
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 8 := ⟨n - 8, by ring⟩
    have m_nonneg : 0 ≤ m := by linarith
    nlinarith [pow_nonneg m_nonneg 3, pow_nonneg m_nonneg 2]

/-- The weights when all hidden pairs are on the row `top`. -/
lemma exists_balanced_of_hidden_row {seen : Finset (G × G)} {top : G}
    (on_row : ∀ x y, (x, y) ∉ seen → x = top) {values : Finset G}
    (shown : ∀ y, y ∈ values ↔ (top, y) ∈ seen) (enough : 6 * Fintype.card G ≤ #values ^ 2) :
    ∃ weight : G → G → ℝ, Balanced univ weight ∧ (∀ x y, (x, y) ∉ seen → weight x y = 0) ∧
      (∀ x y, (x, y) ∈ seen → 0 < weight x y) ∧
      ∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ (41 / 100 : ℝ) ^ 2 * Fintype.card G := by
  have card_pos : 0 < Fintype.card G := Fintype.card_pos
  have count_le : #values ≤ Fintype.card G := card_le_univ values
  have six : 6 ≤ #values := by nlinarith
  have count_pos : (0 : ℝ) < #values := by exact_mod_cast (by lia : 0 < #values)
  have nonempty : values.Nonempty := Finset.card_pos.mp (by lia)
  have large : 2 < Fintype.card G := by lia
  have large_real : (6 : ℝ) ≤ Fintype.card G := by exact_mod_cast six.trans count_le
  set a : ℝ := Fintype.card G / #values with a_eq
  have a_ge : 1 ≤ a := (one_le_div count_pos).mpr (by exact_mod_cast count_le)
  have a_le : 6 * a ^ 2 ≤ Fintype.card G := by
    have enough_real : (6 : ℝ) * Fintype.card G ≤ (#values : ℝ) ^ 2 := by exact_mod_cast enough
    rw [a_eq, div_pow, mul_div_assoc', div_le_iff₀ (by positivity)]
    nlinarith
  have deviation_le (y : G) : evenDeviation values y ≤ a - 1 := by
    rw [evenDeviation]
    split_ifs <;> linarith
  refine ⟨rowWeight top (evenDeviation values), balanced_rowWeight large (sum_evenDeviation nonempty),
    fun x y outside => ?_, fun x y mem => ?_, fun z => ?_⟩
  · have on_top := on_row x y outside
    subst on_top
    rw [rowWeight, ite_eq_left rfl, evenDeviation, ite_eq_right (mt (shown y).mp outside)]
    norm_num
  · rw [rowWeight]
    split_ifs with on_top
    · subst on_top
      rw [evenDeviation, ite_eq_left ((shown y).mpr mem)]
      linarith
    · have positive : (0 : ℝ) < Fintype.card G - 2 := by linarith
      have six_real : (6 : ℝ) ≤ #values := by exact_mod_cast six
      have a_small : a ≤ Fintype.card G / 6 := by
        rw [a_eq]
        gcongr
      rw [sub_pos, div_lt_one positive]
      linarith [deviation_le y, deviation_le (x + y - top)]
  · rw [sum_sq_rowWeight large (sum_evenDeviation nonempty), sum_sq_evenDeviation nonempty]
    refine line_energy_bound large_real a_ge a_le ?_
    rw [evenDeviation]
    split_ifs with inside
    · exact .inl rfl
    · refine .inr ⟨rfl, ?_⟩
      have fewer : #values < Fintype.card G := card_lt_univ_of_notMem inside
      have eight : 8 ≤ Fintype.card G := by nlinarith
      exact_mod_cast eight

/-! The witness: every pair is seen. `HiddenLine` has one with hidden pairs. -/

example := exists_balanced_of_hidden_row (G := ZMod 97) (seen := univ) (top := 0) (values := univ)
  (fun x y outside => absurd (mem_univ _) outside) (fun y => by simp only [mem_univ])
  (by rw [card_univ, ZMod.card]; norm_num)

end Transformer.TwoBases.HiddenPairs
