module

public import Transformer.TwoBases.HiddenPairs.DecayObjective
public import Transformer.TwoBases.HiddenPairs.RecordedRuns
public import Transformer.TwoBases.SelfFound.SizeSmallLayer

/-!
# Hidden sets that a small weight decay answers right, the recorded ones among them

Source: `experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole* and § *Weight decay
and the hidden pairs*, and `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units: the numbers of `DecayObjective`. The sum in question is half the squared errors of the seen
pairs, over all candidates, plus `decay` times the squares of all weights.

* `lead_pos_of_few_hidden_of_objective`: at most a tenth of each row, column and answer is hidden, in any
  finite abelian group, `decay` is positive, and `750 · decay · |G| ^ (4/3) ≤ 1`.
* `lead_pos_of_evenlyHidden_of_objective`: 500 pairs modulo 97 with the counts of `EvenlyHidden`, and
  `0 < decay ≤ 1 / 700000`.
* `lead_pos_of_recorded_of_objective`: **the 500 pairs of each of the ten recorded seeds, with the same
  bound.**
* `lead_pos_of_recorded_of_minimum`: so every global minimum of the sum, at any width of at least `97`
  units, answers all 9409 pairs right. There is one at every positive `decay` (`exists_minimum_seen`).

The `decay` has to be positive. At `0` every layer that fits the seen pairs is a global minimum, also one that
is silent at the hidden ones.

**What it does not say.** That gradient descent or AdamW reaches a global minimum. The bounds are what the
proof gives and not the largest that are true. The coefficient is not to be compared with the `0.01` of the
runs: that one is taken off the weights by AdamW, beside a mean cross-entropy, in another network. Here the
errors are added up over the `8909` seen pairs. For their mean over the pairs the bound is `1.6 / 10 ^ 10`.
The minimum is over complex weights. No real layer that fits the seen pairs has as little weight decay as the
clock (`DecayReal`), so a least layer among the real ones need not be as good as the clock for this sum, and the
theorems say nothing of it.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {k : Type*} [Fintype k] {decay : ℝ}

section General

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {left right out : k → G → ℂ}

/-- **With at most a tenth of each line hidden a small weight decay answers every pair right**: a layer that
is no worse than the clock for half the misfit of the seen pairs plus `decay` times the squares of all
weights, with `0 < decay` and `750 · decay · |G| ^ (4/3) ≤ 1`. -/
theorem lead_pos_of_few_hidden_of_objective
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (decay_pos : 0 < decay) (decay_small : 750 * (decay * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) ≤ 1)
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)))
    (x y : G) {candidate : G} (wrong : candidate ≠ x + y) : 0 < lead left right out x y candidate := by
  by_cases mem : (x, y) ∈ seen
  · refine lead_pos_of_norm_error_lt (fun candidate => ?_) wrong
    refine (norm_error_le_sqrt_misfit left right out mem candidate).trans_lt ?_
    refine (Real.sqrt_lt' (by norm_num)).mpr ?_
    linarith [misfit_le_of_objective decay_pos decay_small objective]
  refine lead_pos_of_readable_of_objective (factor := 240) (by norm_num)
    (fun pair outside => readable_of_few_hidden few outside) decay_pos decay_small ?_ objective x y wrong
  have one : 0 < #(hiddenOn seen 0 (place 0 (x, y))) :=
    card_pos.mpr ⟨(x, y), mem_filter.mpr ⟨mem_onLine.mpr rfl, mem⟩⟩
  have large : (9 : ℝ) ≤ Fintype.card G := by
    have := few 0 (place 0 (x, y))
    exact_mod_cast (by lia : 9 ≤ Fintype.card G)
  have root : 3 ≤ √(Fintype.card G : ℝ) := Real.le_sqrt_of_sq_le (by linarith)
  linarith

/-- The sum of loss and weight decay has a least value, at every width and for every hidden set. -/
theorem exists_minimum_seen (seen : Finset (G × G)) (decay_pos : 0 < decay) :
    ∃ left right out : k → G → ℂ, ∀ left' right' out' : k → G → ℂ,
      misfit seen left right out / 2 + decay * weightDecay left right out ≤
        misfit seen left' right' out' / 2 + decay * weightDecay left' right' out' := by
  obtain ⟨weights, least⟩ := exists_minimum (E := (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ))
    (loss := fun weights => misfit seen weights.1 weights.2.1 weights.2.2 / 2)
    (by unfold misfit error unitScores; fun_prop) continuous_weightDecay
    (fun _ => div_nonneg (misfit_nonneg _ _ _ _) zero_le_two) isBounded_weightDecay decay_pos
  exact ⟨weights.1, weights.2.1, weights.2.2, fun left' right' out' => least (left', right', out')⟩

/-- A least value is no worse than the clock, when there are at least `|G|` units. -/
lemma objective_of_minimum (width : Fintype.card G ≤ Fintype.card k)
    (least : ∀ left' right' out' : k → G → ℂ,
      misfit seen left right out / 2 + decay * weightDecay left right out ≤
        misfit seen left' right' out' / 2 + decay * weightDecay left' right' out') :
    misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) := by
  obtain ⟨left', right', out', fits, attained⟩ := exists_least_decay width
  refine (least left' right' out').trans_eq ?_
  rw [misfit_eq_zero (fitsSeen_of_fitsLabels fits seen), attained, zero_div, zero_add]

end General

variable {seen : Finset (ZMod 97 × ZMod 97)} {left right out : k → ZMod 97 → ℂ} {seed : ℕ}

lemma power_ninetySeven : (97 : ℝ) ^ (4 / 3 : ℝ) ≤ 44572 / 100 := by
  have third : (97 : ℝ) ^ (1 / 3 : ℝ) ≤ 4595 / 1000 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by norm_num) ?_
    rw [rpow_third_cube (by norm_num)]
    norm_num
  rw [rpow_four_thirds (by norm_num)]
  linarith

/-- **A positive weight decay of at most `1 / 700000` answers 500 evenly hidden pairs modulo 97 right**, in a
layer that is no worse than the clock for half the misfit of the seen pairs plus `decay` times the squares of
all weights. -/
theorem lead_pos_of_evenlyHidden_of_objective (even : EvenlyHidden seen) (decay_pos : 0 < decay)
    (decay_small : decay ≤ 1 / 700000)
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (97 : ℝ) ^ (4 / 3 : ℝ)))
    (x y : ZMod 97) {candidate : ZMod 97} (wrong : candidate ≠ x + y) :
    0 < lead left right out x y candidate := by
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  have product : decay * (97 : ℝ) ^ (4 / 3 : ℝ) ≤ 1 / 700000 * (44572 / 100) :=
    mul_le_mul decay_small power_ninetySeven (by positivity) (by norm_num)
  have root : (98 / 10 : ℝ) ≤ √97 := Real.le_sqrt_of_sq_le (by norm_num)
  refine lead_pos_of_readable_of_objective (factor := 3400) (by norm_num)
    (fun pair outside => readable_of_evenlyHidden even outside) decay_pos ?_ ?_ (count ▸ objective) x y
    wrong
  · rw [← count]
    linarith
  · rw [← count]
    linarith

/-- **The 500 pairs that a recorded run hides are answered right with a small weight decay.** A layer of
any number of product units with complex weights, given `x = a / b` and `c`, is no worse than the clock for
half the squared errors on the `8909` pairs that the seed leaves plus `decay` times the squares of all
weights, and `0 < decay ≤ 1 / 700000`. Then all 9409 pairs are answered right. -/
theorem lead_pos_of_recorded_of_objective (recorded : seed < 10) (decay_pos : 0 < decay)
    (decay_small : decay ≤ 1 / 700000)
    (objective : misfit (drawnPairs seed)ᶜ left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (97 : ℝ) ^ (4 / 3 : ℝ)))
    (x y : ZMod 97) {candidate : ZMod 97} (wrong : candidate ≠ x + y) :
    0 < lead left right out x y candidate :=
  lead_pos_of_evenlyHidden_of_objective (evenlyHidden_of_recorded recorded) decay_pos decay_small
    objective x y wrong

/-- **Every global minimum of loss and weight decay on what a recorded run sees answers the 500 pairs that
it does not see**, at any width of at least `97` units and with a positive `decay` of at most
`1 / 700000`. It does not say that training reaches a global minimum. -/
theorem lead_pos_of_recorded_of_minimum (recorded : seed < 10) (width : 97 ≤ Fintype.card k)
    (decay_pos : 0 < decay) (decay_small : decay ≤ 1 / 700000)
    (least : ∀ left' right' out' : k → ZMod 97 → ℂ,
      misfit (drawnPairs seed)ᶜ left right out / 2 + decay * weightDecay left right out ≤
        misfit (drawnPairs seed)ᶜ left' right' out' / 2 + decay * weightDecay left' right' out')
    (x y : ZMod 97) {candidate : ZMod 97} (wrong : candidate ≠ x + y) :
    0 < lead left right out x y candidate := by
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  refine lead_pos_of_recorded_of_objective recorded decay_pos decay_small ?_ x y wrong
  rw [count]
  exact objective_of_minimum (by rwa [ZMod.card]) least

/-! The witnesses: the pair `(0, 0)` modulo 11 is hidden from the clock, and the pairs of the seed `3` from
a global minimum with `100` units. -/

example : ∃ left right out : Fin 11 → ZMod 11 → ℂ, ∀ x y candidate, candidate ≠ x + y →
    0 < lead left right out x y candidate := by
  obtain ⟨left, right, out, least⟩ := exists_minimum_seen (k := Fin 11) (decay := 1 / 750 / 121)
    {((0 : ZMod 11), (0 : ZMod 11))}ᶜ (by norm_num)
  refine ⟨left, right, out, fun x y _ => lead_pos_of_few_hidden_of_objective few_hidden_eleven
    (by norm_num) ?_ (objective_of_minimum (by simp) least) x y⟩
  have power : (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ) ≤ (Fintype.card (ZMod 11) : ℝ) ^ (2 : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le (by simp) (by norm_num)
  rw [ZMod.card] at *
  norm_num at *
  linarith

example : ∃ left right out : Fin 100 → ZMod 97 → ℂ, ∀ x y candidate, candidate ≠ x + y →
    0 < lead left right out x y candidate :=
  let ⟨left, right, out, least⟩ := exists_minimum_seen (k := Fin 100) (decay := 1 / 700000)
    (drawnPairs 3)ᶜ (by norm_num)
  ⟨left, right, out, fun x y _ => lead_pos_of_recorded_of_minimum (seed := 3) (by norm_num) (by simp)
    (by norm_num) le_rfl least x y⟩

end Transformer.TwoBases.HiddenPairs
