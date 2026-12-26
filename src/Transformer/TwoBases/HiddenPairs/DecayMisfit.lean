module

public import Transformer.TwoBases.HiddenPairs.DecayCost

/-!
# The levels of a layer that does not fit exactly

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. A layer that is trained with a small
weight decay does not fit the seen pairs exactly. `sum_min_level_sub_le` then misses a number that does not
depend on the level, and at a small level this is too much.

`levels_of_misfit`: with at most a tenth of each answer hidden, the levels of the seen pairs count for a
`part` of `1 - (10/9) √misfit / |G|`, the same at every level. For small levels this follows from one level
near `√|G|`, for the units cut off lower down in proportion are not more.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {k : Type*} [Fintype k]

/-- With at most a tenth of an answer hidden its root is at least `9/10` of `√|G|`. -/
lemma sqrt_seenOn_ge (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G) (z : G) :
    9 / 10 * √(Fintype.card G) ≤ √(#(seenOn seen 2 z)) := by
  have count : (#(seenOn seen 2 z) : ℝ) + #(hiddenOn seen 2 z) = Fintype.card G := by
    exact_mod_cast card_seen_add_card_hidden seen 2 z
  have tenth : (10 : ℝ) * #(hiddenOn seen 2 z) ≤ Fintype.card G := by exact_mod_cast few z
  refine Real.le_sqrt_of_sq_le ?_
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  linarith

/-- What a layer loses by its misfit, as a part of the levels. -/
noncomputable def lostPart (seen : Finset (G × G)) (left right out : k → G → ℂ) : ℝ :=
  10 / 9 * √(misfit seen left right out) / Fintype.card G

lemma lostPart_nonneg (seen : Finset (G × G)) (left right out : k → G → ℂ) :
    0 ≤ lostPart seen left right out := by
  unfold lostPart
  positivity

/-- **The levels of a layer with a misfit**: they are those of the seen pairs, less one part of them. -/
theorem levels_of_misfit (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G)
    (left right out : k → G → ℂ) (level : ℝ) (level_nonneg : 0 ≤ level) :
    (1 - lostPart seen left right out) * ∑ z, min (answerRoot seen z ^ 3) level ≤
      ∑ j, min (unitRoot left right out j ^ 3) level := by
  simp only [answerRoot_cube, unitRoot_cube]
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.sqrt_pos.mpr card_pos
  have square := Real.sq_sqrt card_pos.le
  have miss_nonneg := Real.sqrt_nonneg (misfit seen left right out)
  have part_nonneg := lostPart_nonneg seen left right out
  have part_mul : lostPart seen left right out * Fintype.card G =
      10 / 9 * √(misfit seen left right out) := div_mul_cancel₀ _ card_pos.ne'
  set bottom : ℝ := 9 / 10 * √(Fintype.card G) with bottom_eq
  have bottom_pos : 0 < bottom := by positivity
  have constant (value : ℝ) : ∑ _z : G, value = Fintype.card G * value := by simp
  have paid : lostPart seen left right out * (Fintype.card G * bottom) =
      √(Fintype.card G) * √(misfit seen left right out) := by
    rw [← mul_assoc, part_mul, bottom_eq]
    ring
  rcases le_or_gt bottom level with high | low
  · have bound := sum_min_level_sub_le seen left right out level_nonneg
    have large : Fintype.card G * bottom ≤ ∑ z, min √(#(seenOn seen 2 z)) level := by
      rw [← constant]
      exact sum_le_sum fun z _ => le_min (sqrt_seenOn_ge few z) high
    have := mul_le_mul_of_nonneg_left large part_nonneg
    linarith
  · have bound := sum_min_level_sub_le seen left right out bottom_pos.le
    rw [sum_congr rfl fun z _ => min_eq_right (sqrt_seenOn_ge few z), constant, ← bottom_eq] at bound
    rw [sum_congr rfl fun z _ => min_eq_right (low.le.trans (sqrt_seenOn_ge few z)), constant]
    have share (j : k) : level / bottom * min (unitSize left right out j) bottom ≤
        min (unitSize left right out j) level := by
      have ratio_le : level / bottom ≤ 1 := (div_le_one bottom_pos).mpr low.le
      have ratio_nonneg : 0 ≤ level / bottom := div_nonneg level_nonneg bottom_pos.le
      refine le_min ?_ ?_
      · exact (mul_le_mul_of_nonneg_left (min_le_left _ _) ratio_nonneg).trans
          (mul_le_of_le_one_left (unitSize_nonneg _ _ _ _) ratio_le)
      · exact (mul_le_mul_of_nonneg_left (min_le_right _ _) ratio_nonneg).trans_eq
          (div_mul_cancel₀ _ bottom_pos.ne')
    refine le_trans ?_ (sum_le_sum fun j _ => share j)
    rw [← mul_sum]
    refine le_trans (le_of_eq ?_)
      (mul_le_mul_of_nonneg_left bound (div_nonneg level_nonneg bottom_pos.le))
    rw [← paid]
    field_simp

/-- The witness: modulo 11 the pair `(0, 0)` is hidden, for any layer. -/
example (left right out : Fin 3 → ZMod 11 → ℂ) :=
  levels_of_misfit (few_hidden_eleven 2) left right out 1 zero_le_one

end Transformer.TwoBases.HiddenPairs
