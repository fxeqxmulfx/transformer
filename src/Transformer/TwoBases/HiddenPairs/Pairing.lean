module

public import Transformer.TwoBases.HiddenPairs.Cross

/-!
# No unit meets the seen labels better than a wave

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*: "one needs weights of
the seen margins that add up to 1 and that no neuron of norm 1 values above γ*". This is that
statement for product units. `SelfFound.norm_unitPairing_le` has it with every pair seen.

Let the weights be `Balanced` and `Steady`, with a `spread` for which `spread² + 2 spread ≤ 1`, that
is `spread ≤ √2 - 1`.

* `norm_weightedPairing_le_of_answers`: a unit paired with the weighted labels gives at most `√|G|`
  times the product of its three sizes, as with every pair seen and all weights `1`. Here the weights
  are steady along the answers; `Direction` has the other two directions and the units that attain
  the bound.

The weights may change the pairing of a unit only as far as the unit is no wave (`norm_cross_le`),
and what a unit lacks to be a wave it also loses against the labels (`size_sq_weighted_le`). With
`spread² + 2 spread ≤ 1` the loss is at least as large as the change.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {seen : Finset (G × G)}
  {weight : G → G → ℝ} {spread : ℝ}

/-- **The squared size of a weighted meeting**: at most what the sizes allow, less a multiple of
the gap. -/
theorem size_sq_weighted_le (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (steady : ∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (left right : G → ℂ) : size (weightedMeeting weight left right) ^ 2 ≤
      Fintype.card G * (size left ^ 2 * size right ^ 2) -
        (1 - 2 * spread - spread ^ 2) * gap left right := by
  set deviation : G → G → ℝ := fun x y => weight x y - 1 with deviation_eq
  have row_zero (x : G) : ∑ y, deviation x y = 0 := by
    simp [deviation_eq, sum_sub_distrib, balanced.row]
  have column_zero (y : G) : ∑ x, deviation x y = 0 := by
    simp [deviation_eq, sum_sub_distrib, balanced.column]
  have answer_zero (z : G) : ∑ x, deviation x (z - x) = 0 := by
    simp [deviation_eq, sum_sub_distrib, balanced.answer]
  have added := size_sq_weightedMeeting_le answer_zero steady left right
  have cross := norm_cross_le row_zero column_zero answer_zero spread_nonneg steady left right
  have split (z : G) : weightedMeeting weight left right z =
      meeting left right z + weightedMeeting deviation left right z := by
    simp only [weightedMeeting, meeting, deviation_eq, ← sum_add_distrib]
    exact sum_congr rfl fun x _ => by push_cast; ring
  have expand : size (weightedMeeting weight left right) ^ 2 = size (meeting left right) ^ 2 +
      2 * (∑ z, star (meeting left right z) * weightedMeeting deviation left right z).re +
      size (weightedMeeting deviation left right) ^ 2 := by
    simp only [size_sq_eq_sum, Complex.re_sum, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun z _ => ?_
    rw [split, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq,
      ← Complex.normSq_eq_norm_sq, Complex.normSq_add, ← Complex.conj_re, map_mul,
      Complex.conj_conj, Complex.star_def]
    ring
  have real_part := (Complex.re_le_norm
    (∑ z, star (meeting left right z) * weightedMeeting deviation left right z)).trans cross
  rw [expand]
  have := gap_nonneg left right
  rw [show size (meeting left right) ^ 2 =
    Fintype.card G * (size left ^ 2 * size right ^ 2) - gap left right by rw [gap]; ring]
  linarith

/-- The pairing, sorted by the answer. -/
theorem weightedPairing_eq (weight : G → G → ℝ) (left right out : G → ℂ) :
    weightedPairing weight left right out = ∑ z, weightedMeeting weight left right z * out z := by
  simp only [weightedPairing, weightedMeeting, sum_mul]
  rw [sum_comm (s := (univ : Finset G)) (t := (univ : Finset G))
    (f := fun z x => (weight x (z - x) : ℂ) * (left x * right (z - x)) * out z)]
  refine sum_congr rfl fun x _ => ?_
  rw [← Equiv.sum_comp (Equiv.addLeft x) fun z =>
    (weight x (z - x) : ℂ) * (left x * right (z - x)) * out z]
  exact sum_congr rfl fun y _ => by simp [mul_assoc]

/-- Cauchy–Schwarz for `out`. -/
theorem norm_weightedPairing_le_size (weight : G → G → ℝ) (left right out : G → ℂ) :
    ‖weightedPairing weight left right out‖ ≤ size (weightedMeeting weight left right) * size out := by
  have bound := norm_sum_star_mul_le univ (fun z => star (weightedMeeting weight left right z)) out
  simpa only [star_star, norm_star, ← weightedPairing_eq, size] using bound

/-- The bound when the weights are steady along the answers. -/
theorem norm_weightedPairing_le_of_answers (balanced : Balanced seen weight)
    (spread_nonneg : 0 ≤ spread) (small : spread ^ 2 + 2 * spread ≤ 1)
    (steady : ∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (left right out : G → ℂ) : ‖weightedPairing weight left right out‖ ≤
      √(Fintype.card G) * (size left * size right * size out) := by
  have square := size_sq_weighted_le balanced spread_nonneg steady left right
  have loss := mul_nonneg (show 0 ≤ 1 - 2 * spread - spread ^ 2 by linarith)
    (gap_nonneg left right)
  have left_nonneg := zero_le_size left
  have right_nonneg := zero_le_size right
  have bound : size (weightedMeeting weight left right) ≤
      √(Fintype.card G) * (size left * size right) := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), mul_pow]
    linarith
  calc _ ≤ _ := norm_weightedPairing_le_size weight left right out
    _ ≤ √(Fintype.card G) * (size left * size right) * size out :=
        mul_le_mul_of_nonneg_right bound (zero_le_size out)
    _ = _ := by ring

/-! The witnesses, with every pair seen. -/

example (left right : ZMod 5 → ℂ) :=
  size_sq_weighted_le balanced_one (le_refl (0 : ℝ)) (by simp) left right

example (left right out : ZMod 5 → ℂ) := norm_weightedPairing_le_of_answers balanced_one
  (le_refl (0 : ℝ)) (by norm_num) (by simp) left right out

end Transformer.TwoBases.HiddenPairs
