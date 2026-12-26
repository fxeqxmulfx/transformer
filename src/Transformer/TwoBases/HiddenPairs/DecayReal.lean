module

public import Transformer.TwoBases.HiddenPairs.DecayLeastSets
public import Transformer.TwoBases.TablePrice.Real

/-!
# With real weights every layer that fits the seen pairs has more weight decay than the complex clock

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, and
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units. The networks of the
runs have real weights, and `DecayLeast` is about complex ones. Its bound `3 |G| ^ (4/3)` holds for real
weights as well, for they are complex numbers. Here is the limit of that.

* `lt_weightDecay_of_real`: **when `|G|` is odd, no layer with real weights attains the bound.** The least
  layers consist of single characters, and a character of a group of odd order that is real is the constant
  `1`.
* `lt_weightDecay_of_real_of_recorded`: this for the pairs that each of the ten recorded seeds leaves.

**What it does not say.** How much more a real layer needs, which real layer has the least weight decay, and
whether that one is a clock or answers the hidden pairs. The real clock of `TablePrice`, whose scores are the
labels less `1 / |G|`, has `6 (|G| - 1) |G| ^ (1/3)` (`exists_same_scores_decay` with every pair seen), nearly
twice the bound. So for real weights `DecayLeast` and `DecayObjectiveSets` do not say that the clock is the
cheapest layer, nor that a cheapest layer is right at a hidden pair.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice (neg_ne_of_odd)

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {seen : Finset (G × G)} {weight : G → G → ℝ} {spread : ℝ} {left right out : k → G → ℂ}

omit [DecidableEq G] in
/-- A real function that is a multiple of a character is constant, when the order is odd. -/
lemma eq_at_zero_of_real_character (odd : Odd (Fintype.card G)) {function : G → ℂ}
    (real : ∀ x, (function x).im = 0) (some_value : function 0 ≠ 0) {character : AddChar G ℂ}
    (multiple : ∀ x, function x = function 0 * character x) (x : G) : function x = function 0 := by
  have trivial_character : character = 0 := by
    by_contra nontrivial
    refine neg_ne_of_odd odd nontrivial (DFunLike.ext _ _ fun y => ?_)
    have turned := congrArg (starRingEnd ℂ) (multiple y)
    rw [map_mul, Complex.conj_eq_iff_im.mpr (real y), Complex.conj_eq_iff_im.mpr (real 0),
      multiple y] at turned
    rw [AddChar.neg_apply, AddChar.map_neg_eq_conj]
    exact (mul_left_cancel₀ some_value turned).symm
  rw [multiple x, trivial_character, AddChar.zero_apply, mul_one]

/-- **With real weights more weight decay than the complex clock is needed**, when `|G|` is odd: a layer of
any width that fits the seen pairs and whose functions of the first input are real has more than
`3 |G| ^ (4/3)`. The seen pairs carry balanced weights that are steady with `spread < √2 - 1`. It gives no
number for how much more. -/
theorem lt_weightDecay_of_real [Nontrivial G] (odd : Odd (Fintype.card G)) (balanced : Balanced seen weight)
    (spread_nonneg : 0 ≤ spread) (tight : spread ^ 2 + 2 * spread < 1) (steady : Steady spread weight)
    (real : ∀ j x, (left j x).im = 0) (fits : FitsSeen seen left right out) :
    3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) < weightDecay left right out := by
  by_contra! least
  have labels := fitsLabels_of_least_weightDecay balanced spread_nonneg tight steady fits least
  obtain ⟨step, step_ne⟩ := exists_ne (0 : G)
  have constant (j : k) : left j step = left j 0 := by
    rcases exists_character_of_least_weightDecay balanced spread_nonneg tight steady fits least j with
      none | ⟨some_value, -, -, character, reads, -, -⟩
    · simp [none.1]
    · exact eq_at_zero_of_real_character odd (real j) some_value reads step
  have same : unitScores left right out step 0 0 = unitScores left right out 0 0 0 :=
    Finset.sum_congr rfl fun j _ => by rw [constant]
  rw [labels, labels, add_zero, add_zero, ite_eq_right step_ne.symm, ite_eq_left rfl] at same
  exact zero_ne_one same

/-- **The same for what a recorded run sees**: a layer of product units with real weights, given `x = a / b`
and `c`, whose scores are the labels on the `8909` pairs that the seed leaves has more weight decay than
`3 · 97 ^ (4/3)`. -/
theorem lt_weightDecay_of_real_of_recorded {seed : ℕ} (recorded : seed < 10)
    {left right out : k → ZMod 97 → ℂ} (real : ∀ j x, (left j x).im = 0)
    (fits : FitsSeen (drawnPairs seed)ᶜ left right out) :
    3 * (97 : ℝ) ^ (4 / 3 : ℝ) < weightDecay left right out := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  obtain ⟨weight, balanced, -, steady⟩ :=
    exists_balanced_of_evenlyHidden (evenlyHidden_of_recorded recorded)
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  exact count ▸ lt_weightDecay_of_real (by rw [ZMod.card]; decide) balanced (by norm_num) (by norm_num)
    steady real fits

/-! The witness: the layer with one unit of zeros and ones for each pair. Hidden are the pairs of the seed
`3`, and the pair `(0, 0)` modulo 11. -/

/-- A layer of zeros and ones that has the labels as its scores. -/
lemma exists_real_layer : ∃ left right out : G × G → G → ℂ, (∀ j x, (left j x).im = 0) ∧
    FitsLabels left right out := by
  refine ⟨fun pair => Pi.single pair.1 1, fun pair => Pi.single pair.2 1,
    fun pair => Pi.single (pair.1 + pair.2) 1, fun pair x => ?_, fun x y z => ?_⟩
  · by_cases same : x = pair.1 <;> simp [same]
  · rw [unitScores, Finset.sum_eq_single (x, y) (fun pair _ other => ?_) (by simp)]
    · simp [Pi.single_apply]
    · by_contra some_value
      simp only [Pi.single_apply, mul_ite, mul_one, mul_zero, ite_eq_right_iff,
        Classical.not_imp] at some_value
      exact other (Prod.ext some_value.2.2.1.symm some_value.2.1.symm)

example : ∃ left right out : ZMod 97 × ZMod 97 → ZMod 97 → ℂ, (∀ j x, (left j x).im = 0) ∧
    FitsLabels left right out ∧ 3 * (97 : ℝ) ^ (4 / 3 : ℝ) < weightDecay left right out :=
  let ⟨left, right, out, real, fits⟩ := exists_real_layer (G := ZMod 97)
  ⟨left, right, out, real, fits, lt_weightDecay_of_real_of_recorded (seed := 3) (by norm_num) real
    (fitsSeen_of_fitsLabels fits _)⟩

example : ∃ left right out : ZMod 11 × ZMod 11 → ZMod 11 → ℂ,
    3 * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ) < weightDecay left right out :=
  haveI : Nontrivial (ZMod 11) := ⟨0, 1, by decide⟩
  let ⟨left, right, out, real, fits⟩ := exists_real_layer (G := ZMod 11)
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_few_hidden few_hidden_eleven
  ⟨left, right, out, lt_weightDecay_of_real (by rw [ZMod.card]; decide) balanced (by norm_num)
    (by norm_num) steady real (fitsSeen_of_fitsLabels fits _)⟩

end Transformer.TwoBases.HiddenPairs
