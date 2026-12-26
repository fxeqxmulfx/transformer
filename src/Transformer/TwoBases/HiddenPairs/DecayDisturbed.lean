module

public import Transformer.TwoBases.HiddenPairs.DecayLeast
public import Transformer.TwoBases.HiddenPairs.NearLeast
public import Transformer.TwoBases.HiddenPairs.VolumeNear

/-!
# What the units read when the trade of a hidden pair is added

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units, carried from the
least layer to layers near it. `Trade` has numbers on the seen pairs that stand in for one hidden pair. Here
a multiple of them is added to the balanced weights with which each unit reads (`disturbedMeeting`).

* `size_disturbedMeeting_le`: a unit still reads at most `√|G|` times the product of its sizes.
* `lineErrors`: the errors of the pairs of each answer, added up with given numbers. Their squares are at most
  those of the numbers times those of the errors (`frobeniusSq_lineErrors_le`).
* `seenError`: the errors of the seen pairs alone. Their squares add up to the `misfit`.

`DecayChange` puts these together into the table of what the units read and write.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach : ℝ} {k : Type*} [Fintype k]

/-- What a unit reads at each answer with the weights and `scale` times the trade, the trade laid on the
candidates `x + y + shift`. -/
def disturbedMeeting (weight trade : G → G → ℝ) (scale : ℂ) (shift : G) (left right : G → ℂ)
    (answer : G) : ℂ :=
  weightedMeeting weight left right answer + scale * weightedMeeting trade left right (answer - shift)

/-- What a unit reads, met with a function of the candidates, is its disturbed pairing. -/
lemma sum_disturbedMeeting (scale : ℂ) (shift : G) (left right out : G → ℂ) :
    ∑ z, disturbedMeeting weight trade scale shift left right z * out z =
      weightedPairing weight left right out +
        scale * weightedPairing trade left right fun z => out (z + shift) := by
  rw [weightedPairing_eq, weightedPairing_eq, ← Equiv.sum_comp (Equiv.subRight shift) fun z =>
    weightedMeeting trade left right z * out (z + shift), mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun z _ => ?_
  simp only [disturbedMeeting, Equiv.subRight_apply, sub_add_cancel]
  ring

/-- **A small trade does not let a unit read more.** -/
lemma size_disturbedMeeting_le (balanced : Balanced seen weight) (zero : ZeroSums trade)
    (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach) {scale : ℂ}
    (small : (spread + ‖scale‖ * reach) ^ 2 + 2 * (spread + ‖scale‖ * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (shift : G) (left right : G → ℂ) :
    size (disturbedMeeting weight trade scale shift left right) ≤
      √(Fintype.card G) * (size left * size right) :=
  size_le_of_meets (mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg (zero_le_size _) (zero_le_size _)))
    fun other => by
      rw [sum_disturbedMeeting]
      exact (norm_disturbed_le balanced zero spread_nonneg reach_nonneg small steady left right other
        shift).trans_eq (by ring)

variable [DecidableEq G] {left right out : k → G → ℂ} {pair : G × G}

/-- Errors of pairs, added up over the pairs of each answer with given numbers. -/
noncomputable def lineErrors (numbers : G → G → ℝ) (errors : G → G → G → ℂ) (shift : G) :
    Matrix G G ℂ :=
  Matrix.of fun answer candidate => ∑ x, (numbers x (answer - shift - x) : ℂ) *
    errors x (answer - shift - x) candidate

omit [DecidableEq G] in
/-- Cauchy–Schwarz on every line. -/
lemma frobeniusSq_lineErrors_le (numbers : G → G → ℝ) (errors : G → G → G → ℂ) (shift : G) :
    frobeniusSq (lineErrors numbers errors shift) ≤ (∑ index : G × G, numbers index.1 index.2 ^ 2) *
      ∑ index : G × G, ∑ candidate, ‖errors index.1 index.2 candidate‖ ^ 2 := by
  have line (answer : G) : ∑ x, numbers x (answer - shift - x) ^ 2 ≤
      ∑ index : G × G, numbers index.1 index.2 ^ 2 := by
    rw [Fintype.sum_prod_type]
    exact sum_le_sum fun x _ => single_le_sum (f := fun y => numbers x y ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ (answer - shift - x))
  have entry (answer candidate : G) : ‖lineErrors numbers errors shift answer candidate‖ ^ 2 ≤
      (∑ index : G × G, numbers index.1 index.2 ^ 2) *
        ∑ x, ‖errors x (answer - shift - x) candidate‖ ^ 2 := by
    have bound : ‖lineErrors numbers errors shift answer candidate‖ ≤
        ∑ x, |numbers x (answer - shift - x)| * ‖errors x (answer - shift - x) candidate‖ := by
      refine (norm_sum_le _ _).trans_eq (sum_congr rfl fun x _ => ?_)
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
    refine (pow_le_pow_left₀ (norm_nonneg _) bound 2).trans ((sum_mul_sq_le_sq_mul_sq _ _ _).trans ?_)
    simp only [sq_abs]
    exact mul_le_mul_of_nonneg_right (line answer) (sum_nonneg fun _ _ => sq_nonneg _)
  refine (sum_le_sum fun answer _ => sum_le_sum fun candidate _ => entry answer candidate).trans_eq ?_
  simp only [← mul_sum]
  congr 1
  calc ∑ answer, ∑ candidate, ∑ x, ‖errors x (answer - shift - x) candidate‖ ^ 2
      = ∑ x, ∑ answer, ∑ candidate, ‖errors x (answer - shift - x) candidate‖ ^ 2 := by
        exact (sum_congr rfl fun answer _ => sum_comm).trans sum_comm
    _ = _ := by
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun x _ => ?_
        exact Equiv.sum_comp ((Equiv.subRight shift).trans (Equiv.subRight x)) fun y =>
          ∑ candidate, ‖errors x y candidate‖ ^ 2

/-- The errors of the seen pairs, and `0` at a hidden one. -/
noncomputable def seenError (seen : Finset (G × G)) (left right out : k → G → ℂ) (x y candidate : G) :
    ℂ :=
  if (x, y) ∈ seen then error left right out x y candidate else 0

lemma sum_seenError (seen : Finset (G × G)) (left right out : k → G → ℂ) :
    ∑ index : G × G, ∑ candidate, ‖seenError seen left right out index.1 index.2 candidate‖ ^ 2 =
      misfit seen left right out := by
  rw [misfit, ← sum_subset (subset_univ seen)]
  · exact sum_congr rfl fun index mem => by simp only [seenError, Prod.mk.eta, mem, ite_true]
  · intro index _ outside
    simp [seenError, outside]

end Transformer.TwoBases.HiddenPairs
