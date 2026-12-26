module

public import Transformer.TwoBases.HiddenPairs.Readable

/-!
# How well the seen pairs read a hidden one, for a given number of hidden pairs on a line

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units. `Readable` has the number `240` for a tenth of each line hidden. With only a few hidden
pairs on each line the number is much smaller, and `LeastDecay` needs this.

* `exists_balanced_of_most`: with at most `most` hidden pairs on each line, fewer than a fifth, the
  squared distances of the weights from `1` add up on a line to at most
  `most + |G| (3 most / (|G| - 3 most))²`. The first term is the hidden pairs themselves.
* `readable_of_most`: so the seen pairs read a hidden one with any `factor` that satisfies one
  inequality between numbers.
* `readable_of_three`, `readable_of_seven`: modulo 97 the number is `5.6` for at most three hidden pairs
  on a line, and `45` for at most seven.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {pair : G × G} {most : ℕ} {spread reach factor : ℝ}

/-- **Weights for at most `most` hidden pairs on each line.** -/
theorem exists_balanced_of_most (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most)
    (small : 5 * most < Fintype.card G)
    (enough : most + Fintype.card G * (3 * (most / (Fintype.card G - 3 * most))) ^ 2 ≤
      spread ^ 2 * Fintype.card G) :
    ∃ weight : G → G → ℝ, Balanced seen weight ∧ Steady spread weight := by
  have fifth (direction : Fin 3) (line : G) :
      5 * #(hiddenOn seen direction line) < Fintype.card G :=
    (Nat.mul_le_mul_left 5 (few direction line)).trans_lt small
  obtain ⟨potential, solves⟩ := exists_solution fifth
  have nonempty := nonempty_of_few fifth
  have small_real : (5 : ℝ) * most < Fintype.card G := by exact_mod_cast small
  have most_nonneg := Nat.cast_nonneg (α := ℝ) most
  set high : ℝ := most / (Fintype.card G - 3 * most) with high_eq
  have bounds (direction : Fin 3) (line : G) :
      0 ≤ potential direction line ∧ potential direction line ≤ high := by
    obtain ⟨low, top⟩ := solution_bounds few small solves direction line
    exact ⟨low, (le_div_iff₀ (by linarith)).mpr ((mul_comm _ _).trans_le top)⟩
  have middle := mean_bounds bounds 0
  have square (index : G × G) : correction potential index ^ 2 ≤ (3 * high) ^ 2 := by
    rw [correction_eq_three nonempty solves index]
    have first := bounds 0 (place 0 index)
    have second := bounds 1 (place 1 index)
    have third := bounds 2 (place 2 index)
    exact sq_le_sq' (by linarith) (by linarith)
  refine ⟨_, balanced_correctedWeight nonempty solves, .inl fun z => le_trans ?_ enough⟩
  rw [← sum_onLine_two (fun index => (correctedWeight seen potential index - 1) ^ 2),
    sum_sq_correctedWeight, add_comm]
  refine add_le_add (Nat.cast_le.mpr (few 2 z)) ?_
  refine (sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => sq_nonneg _).trans ?_
  refine (sum_le_card_nsmul _ _ _ fun index _ => square index).trans_eq ?_
  rw [card_onLine, nsmul_eq_mul]

/-- **A hidden pair is readable with `factor`** when the numbers of the weights and of the trade leave
room for it. -/
theorem readable_of_most (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most)
    (small : 5 * most < Fintype.card G) (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread)
    (reach_nonneg : 0 ≤ reach)
    (spread_enough : most + Fintype.card G * (3 * (most / (Fintype.card G - 3 * most))) ^ 2 ≤
      spread ^ 2 * Fintype.card G)
    (reach_enough : 1 + Fintype.card G * (5 * (1 / (Fintype.card G - 5 * most))) ^ 2 ≤
      reach ^ 2 * Fintype.card G)
    (room : (spread + √(Fintype.card G) / factor * reach) ^ 2 +
      2 * (spread + √(Fintype.card G) / factor * reach) ≤ 1) : Readable seen pair factor := by
  obtain ⟨weight, balanced, steady⟩ := exists_balanced_of_most few small spread_enough
  obtain ⟨trade, traded, short⟩ := exists_trade few small outside
  exact ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg,
    steadyTogether_of_lines steady fun direction line => (short direction line).trans reach_enough,
    room⟩

section NinetySeven

variable {seen : Finset (ZMod 97 × ZMod 97)} {pair : ZMod 97 × ZMod 97}

/-- The room modulo 97, with the square of the reach times `97` given as a number. -/
lemma room_of {square root : ℝ} (root_nonneg : 0 ≤ root)
    (root_square : square ≤ root ^ 2) (factor_pos : 0 < factor) (spread_nonneg : 0 ≤ spread)
    (room : (spread + root / factor) ^ 2 + 2 * (spread + root / factor) ≤ 1) :
    (spread + √(Fintype.card (ZMod 97)) / factor * √(square / 97)) ^ 2 +
      2 * (spread + √(Fintype.card (ZMod 97)) / factor * √(square / 97)) ≤ 1 := by
  have product : √(Fintype.card (ZMod 97)) / factor * √(square / 97) = √square / factor := by
    rw [ZMod.card, Nat.cast_ofNat, div_mul_eq_mul_div, ← Real.sqrt_mul (by norm_num),
      mul_div_cancel₀ _ (by norm_num)]
  have root_le : √square ≤ root := Real.sqrt_le_iff.mpr ⟨root_nonneg, root_square⟩
  have below : √square / factor ≤ root / factor := by gcongr
  have positive : 0 ≤ √square / factor := by positivity
  rw [product]
  nlinarith

/-- Modulo 97, with at most three hidden pairs on each line. -/
theorem readable_of_three (few : ∀ direction line, #(hiddenOn seen direction line) ≤ 3)
    (outside : pair ∉ seen) : Readable seen pair (28 / 5) := by
  refine readable_of_most (spread := 407 / 2000) (reach := √(1361 / 1000 / 97)) few
    (by rw [ZMod.card]; norm_num) outside (by norm_num) (Real.sqrt_nonneg _)
    (by rw [ZMod.card]; norm_num) ?_ (room_of (root := 1167 / 1000) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num))
  rw [ZMod.card, Real.sq_sqrt (by norm_num)]
  norm_num

/-- Modulo 97, with at most seven hidden pairs on each line. -/
theorem readable_of_seven (few : ∀ direction line, #(hiddenOn seen direction line) ≤ 7)
    (outside : pair ∉ seen) : Readable seen pair 45 := by
  refine readable_of_most (spread := 1927 / 5000) (reach := √(1631 / 1000 / 97)) few
    (by rw [ZMod.card]; norm_num) outside (by norm_num) (Real.sqrt_nonneg _)
    (by rw [ZMod.card]; norm_num) ?_ (room_of (root := 12772 / 10000) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num))
  rw [ZMod.card, Real.sq_sqrt (by norm_num)]
  norm_num

/-- The witness: seven pairs of the row `0` are hidden. -/
example : Readable ((range 7).image fun index : ℕ => ((0 : ZMod 97), (index : ZMod 97)))ᶜ
    ((0 : ZMod 97), (0 : ZMod 97)) 45 :=
  readable_of_seven (fun direction line => (card_hiddenOn_le _ direction line).trans
    (by rw [compl_compl]; exact card_image_le))
    (by rw [notMem_compl]; exact mem_image.mpr ⟨0, by simp, by simp⟩)

end NinetySeven

end Transformer.TwoBases.HiddenPairs
