module

public import Transformer.TwoBases.SelfFedStep
public import Transformer.TwoBases.SelfFedWall

/-!
# A cross-entropy that holds the margin from both sides

Source: `experiments/capri_milli_mixed/README.md`, § *Where the square comes from*, where the road
has walls, and `SelfFedWall.lean`, which asks for a loss with a margin of rest. The cross-entropy of
a pair with its right label has none: it asks for more margin at every margin (`seenPull` is above
0).

* `wrong_labels_price`: if a share `price` of the labels names a rival instead, the mean
  cross-entropy is that of the right label and a price of `price` for each unit of the margin.
* `hasDerivAt_pricedLoss`, `seenPull_rest`: this loss rests at `log (rivals (1 − price) / price)`,
  where the rivals hold the probability `price`, and is steep there by `price (1 − price)`.

The examples put a clock and a table on its road, so the theorems of `SelfFedWall.lean` hold for a
cross-entropy. The labels of the runs are all right. What puts a price on their margins, if anything
does, is not known; `SelfFedEven.lean` and `SelfFedRest.lean` are about a loss without one.
-/

@[expose] public section

namespace Transformer.TwoBases

variable {rivals price : ℝ}

/-- The cross-entropy of a seen pair, with a price on the margin. -/
noncomputable def pricedLoss (rivals price margin : ℝ) : ℝ :=
  seenLoss rivals margin + price * margin

/-- **Wrong labels put a price on the margin.** The mean cross-entropy when a share `price` of the
labels names a rival in place of the answer. -/
theorem wrong_labels_price {Candidate : Type*} [Fintype Candidate] [DecidableEq Candidate]
    {answer rival : Candidate} (hrival : rival ≠ answer) (top margin price : ℝ) :
    (1 - price) * DirichletClocks.crossEntropy
        (fun q => if q = answer then top else top - margin) answer +
      price * DirichletClocks.crossEntropy
        (fun q => if q = answer then top else top - margin) rival =
      pricedLoss (Fintype.card Candidate - 1) price margin := by
  have hmore : DirichletClocks.crossEntropy (fun q => if q = answer then top else top - margin)
      rival = DirichletClocks.crossEntropy (fun q => if q = answer then top else top - margin)
        answer + margin := by
    simp only [DirichletClocks.crossEntropy, ite_true, hrival, ite_false]
    ring
  rw [hmore, crossEntropy_of_margin, pricedLoss]
  ring

/-- Its slope is the price less the pull of the right label, and the slope rises. -/
theorem hasDerivAt_pricedLoss (hrivals : 0 ≤ rivals) (margin : ℝ) :
    HasDerivAt (pricedLoss rivals price) (price - seenPull rivals margin) margin ∧
      HasDerivAt (fun margin => price - seenPull rivals margin)
        (seenPull rivals margin * (1 - seenPull rivals margin)) margin := by
  constructor
  · refine ((hasDerivAt_seenLoss hrivals margin).add (hasDerivAt_const_mul price)).congr_deriv ?_
    ring
  · exact ((hasDerivAt_seenPull hrivals margin).const_sub price).congr_deriv (neg_neg _)

/-- **It rests** at the margin `log (rivals (1 − price) / price)`. -/
theorem seenPull_rest (hrivals : 0 < rivals) (hprice : 0 < price) (hlt : price < 1) :
    seenPull rivals (Real.log (rivals * (1 - price) / price)) = price := by
  have : 0 < 1 - price := sub_pos.mpr hlt
  rw [seenPull, Real.exp_log (by positivity)]
  field_simp
  ring

section Example

/-- Of Capri's 97 candidates, a tenth of the labels names candidate 6 in place of 5. -/
example (margin : ℝ) := wrong_labels_price (answer := (5 : Fin 97)) (rival := 6) (by decide) 0
  margin (1 / 10)

/-- The place of a clock or a table that gives half of the margin `log 96`. -/
private noncomputable def half : ℝ := Real.log (Real.log 96 / 2)

private lemma exp_half_add : Real.exp half + Real.exp half = Real.log 96 := by
  rw [half, Real.exp_log (half_pos (Real.log_pos (by norm_num))), add_halves]

private lemma half_rest : 1 / 2 - seenPull 96 (Real.exp half + Real.exp half) = 0 := by
  have := seenPull_rest (rivals := 96) (price := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  rw [exp_half_add, sub_eq_zero, ← this]
  norm_num

/-- Two parts `e^p` and `e^q` of the margin of a pair of 97 candidates half of whose labels are
wrong: at the margin `log 96` of rest the loss is steep on both sides. -/
example := hasDerivAt_slope_across Real.hasDerivAt_exp Real.hasDerivAt_exp half_rest
  (hasDerivAt_pricedLoss (by norm_num) _).2 (Real.hasDerivAt_exp half) (Real.hasDerivAt_exp half)
  1 1

example := hasDerivAt_loss_across Real.hasDerivAt_exp Real.hasDerivAt_exp (first := half)
  (second := half) (fun margin => (hasDerivAt_pricedLoss (rivals := 96) (price := 1 / 2)
    (by norm_num) margin).1) 1 1 0

example := hasDerivAt_margin_along Real.hasDerivAt_exp Real.hasDerivAt_exp (first := half)
  (second := half) 1

example := hasDerivAt_balance_along Real.hasDerivAt_exp Real.hasDerivAt_exp (Real.exp_pos half)
  (Real.exp_pos half) 1

example := hasDerivAt_wall_along (steep := 1 / 4) (Real.hasDerivAt_exp half)
  (Real.hasDerivAt_exp half) 1

end Example

end Transformer.TwoBases
