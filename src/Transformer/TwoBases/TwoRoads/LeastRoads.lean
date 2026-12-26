module

public import Transformer.TwoBases.TwoRoads.Balanced
public import Transformer.TwoBases.TwoRoads.LeastLoss
public import Transformer.TwoBases.TwoRoads.PriceCommon
public import Transformer.TwoBases.TwoRoads.RaceStarts

/-!
# With complex weights each road alone, learnt to its end, is a least loss

Source: `experiments/capri_milli_convergence/tracks/roads.md`. A run learns one half of the task by
a rule and the other by rote, and the question of the track is what each road costs and whether such
a state is a critical point, a saddle or a minimum.

Here it is answered for the network of `ComplexRoads`: complex weights, all questions seen, the
plain labels to give. `both_roads_least`: at every weight decay up to `100` there are two states of
one network, with 97 units of either road.

* In the first the common road does all the work: 96 units that divide by a character and one for
  `a = 0`, each with a table of the sums. The other road has the weights `0`.
* In the second the other road does it: 97 units that add by a wave, each with a table of the
  divisions. The common road has the weights `0`.

The scores of both are a positive multiple of the labels, so every question has its right answer.
And **no weights of the network have a lower loss than either**, mixed ones included. So with
complex weights both are global minima, and the two roads cost the same.

**What this does not say.** The weights of the experiment are real. There the bound holds
(`network_decay_ge` in `PriceReal` has one for real weights) but these states do not exist, for a
wave does not fit into one real unit and most characters do not either. Which road is cheaper then
is open. All questions are seen here; with hidden ones a table says nothing of them (`Rote`). Other
weights can have the same loss: a phase can be moved from one part of a unit to another. And it is
about the end of a road and not about which one is taken.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.TwoBases.Standstill (card_units label partSize partSize_nonneg)

attribute [local instance] fact97

variable {unit first second third : Type*} [Fintype unit] [Fintype first] [Fintype second]
  [Fintype third]

lemma norm_sq_labelScores : ‖labelScores‖ ^ 2 = 903264 := by
  have row (question : Question) : ∑ candidate, ‖labelScores (question, candidate)‖ ^ 2 = 1 := by
    rw [sum_eq_single (answer question) (fun candidate _ other => by
      simp [labelScores_apply, label, other]) fun absent => (absent (mem_univ _)).elim]
    simp [labelScores_apply, label]
  refine (EuclideanSpace.norm_sq_eq _).trans ((Fintype.sum_prod_type _).trans ?_)
  rw [sum_congr rfl fun question _ => row question, sum_const, card_univ, Fintype.card_prod,
    Fintype.card_prod, card_units, ZMod.card, nsmul_one]
  norm_num

/-- Half the squared error and the weight decay of 97 units of one size that write a multiple of the
labels. -/
lemma balanced_loss {scores : EuclideanSpace ℂ Place} {decay size square : ℝ}
    (writes : scores = ((size ^ 3 / √9312 : ℝ) : ℂ) • labelScores)
    (weighs : square = (97 : ℕ) * (3 * size ^ 2)) :
    1 / 2 * ‖scores - labelScores‖ ^ 2 + decay / 2 * square =
      451632 + 97 * floorAt √9312 decay size := by
  have positive : (0 : ℝ) < √9312 := by positivity
  have root := Real.sq_sqrt (show (0 : ℝ) ≤ 9312 by norm_num)
  have left : scores - labelScores = ((size ^ 3 / √9312 - 1 : ℝ) : ℂ) • labelScores := by
    rw [writes, Complex.ofReal_sub, Complex.ofReal_one, sub_smul, one_smul]
  have far : (size ^ 3 / √9312 - 1) ^ 2 * 9312 = (size ^ 3 - √9312) ^ 2 := by
    nth_rewrite 2 [← root]
    field_simp
  rw [left, norm_smul, mul_pow, norm_sq_labelScores, Complex.norm_real, Real.norm_eq_abs, sq_abs,
    weighs, floorAt]
  push_cast
  linear_combination (97 / 2 : ℝ) * far + (97 / 2 : ℝ) * root

omit [Fintype first] [Fintype second] [Fintype third] in
/-- No weights have no scores. -/
lemma complexRoadScores_zero (cut : Place ≃ first × second × third) :
    complexRoadScores cut (0 : ComplexWeights unit first second third) = 0 := by
  ext place
  refine sum_eq_zero fun which _ => ?_
  change (0 : ℂ) * _ * _ = 0
  rw [zero_mul, zero_mul]

/-- **With complex weights each road alone, learnt to its end, is a least loss of the network**, for
every weight decay up to `100`. There are weights of the common road and weights of the other, 97
units each, that write one positive multiple of the labels, have one size and one loss, and no
weights of both roads together have a lower one. -/
theorem both_roads_least {decay : ℝ} (decay_nonneg : 0 ≤ decay) (small : decay ≤ 100) :
    ∃ (common : ComplexCommon (Option (ZMod 96))) (other : ComplexOther (ZMod 97)) (factor : ℝ),
      0 < factor ∧ complexRoadScores commonCut common = (factor : ℂ) • labelScores ∧
        complexRoadScores otherCut other = (factor : ℂ) • labelScores ∧ ‖common‖ = ‖other‖ ∧
          ∀ (common' : ComplexCommon (Option (ZMod 96))) (other' : ComplexOther (ZMod 97)),
            answerLoss decay common (0 : ComplexOther (ZMod 97)) ≤
                answerLoss decay common' other' ∧
              answerLoss decay (0 : ComplexCommon (Option (ZMod 96))) other ≤
                answerLoss decay common' other' := by
  obtain ⟨⟨top, rests⟩, -⟩ := exists_rests decay_nonneg small
  have positive : (0 : ℝ) < √9312 := by positivity
  obtain ⟨numerator, denominator, sums, fits, sizes⟩ := common_units
  obtain ⟨divisions, summand, candidate, fits', sizes'⟩ := other_units
  obtain ⟨common, writes, weighs⟩ := exists_balanced commonCut numerator denominator sums
    (fun place => fits place.1 place.2) sizes rests.1.le
  obtain ⟨other, writes', weighs'⟩ := exists_balanced otherCut divisions summand candidate
    (fun place => (sum_congr rfl fun _ _ => mul_assoc _ _ _).trans (fits' place.1 place.2)) sizes'
      rests.1.le
  rw [Fintype.card_option, ZMod.card] at weighs
  rw [ZMod.card] at weighs'
  have least := answerLoss_ge (k := Option (ZMod 96)) (l := ZMod 97) decay_nonneg rests
    (half_of_small rests small)
  have one : answerLoss decay common (0 : ComplexOther (ZMod 97)) =
      451632 + 97 * floorAt √9312 decay top := by
    rw [answerLoss, roadsLoss, complexRoadScores_zero, add_zero, norm_zero]
    exact balanced_loss writes (by rw [weighs]; ring)
  have two : answerLoss decay (0 : ComplexCommon (Option (ZMod 96))) other =
      451632 + 97 * floorAt √9312 decay top := by
    rw [answerLoss, roadsLoss, complexRoadScores_zero, zero_add, norm_zero]
    exact balanced_loss writes' (by rw [weighs']; ring)
  refine ⟨common, other, top ^ 3 / √9312, div_pos (pow_pos rests.1 3) positive, writes, writes',
    ?_, fun common' other' => ⟨one.trans_le (least common' other'),
      two.trans_le (least common' other')⟩⟩
  exact (pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).1 (weighs.trans weighs'.symm)

/-- At the decay `1` no network of two units of the common road and three of the other has a lower
loss than 97 units at the rest size. -/
example : ∃ top, IsRestSize √9312 1 top ∧
    ∀ (common : ComplexCommon (Fin 2)) (other : ComplexOther (Fin 3)),
      451632 + 97 * floorAt √9312 1 top ≤ answerLoss 1 common other := by
  obtain ⟨⟨top, rests⟩, -⟩ := exists_rests (decay := 1) zero_le_one (by norm_num)
  exact ⟨top, rests, answerLoss_ge zero_le_one rests (half_of_small rests (by norm_num))⟩

/-- At the decay `1` two such states of one network, and neither is the state without weights. -/
example : ∃ (common : ComplexCommon (Option (ZMod 96))) (other : ComplexOther (ZMod 97)),
    common ≠ 0 ∧ other ≠ 0 ∧ ∀ (common' : ComplexCommon (Option (ZMod 96)))
      (other' : ComplexOther (ZMod 97)),
      answerLoss 1 common (0 : ComplexOther (ZMod 97)) ≤ answerLoss 1 common' other' ∧
        answerLoss 1 (0 : ComplexCommon (Option (ZMod 96))) other ≤
          answerLoss 1 common' other' := by
  obtain ⟨common, other, factor, positive, writes, writes', -, least⟩ :=
    both_roads_least (decay := 1) zero_le_one (by norm_num)
  have loud : ((factor : ℝ) : ℂ) • labelScores ≠ 0 := by
    refine smul_ne_zero (Complex.ofReal_ne_zero.2 positive.ne') fun zero => ?_
    have square := norm_sq_labelScores
    rw [zero, norm_zero] at square
    norm_num at square
  refine ⟨common, other, fun zero => loud ?_, fun zero => loud ?_, least⟩
  · rw [← writes, zero, complexRoadScores_zero]
  · rw [← writes', zero, complexRoadScores_zero]

end Transformer.TwoBases.TwoRoads
