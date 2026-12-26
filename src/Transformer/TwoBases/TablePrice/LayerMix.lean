module

public import Transformer.TwoBases.TablePrice.SameScores

/-!
# A layer times a number, and a mix of two layers

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; the tools for the prices by the
height, the mean lift of all answers (`ClockHeight.lean`).

* `Layer.times`: what a layer writes, multiplied by a number. The price is multiplied by its
  absolute value.
* `Layer.mix`: a part of a second layer beside the rest of a first one. The scores, the lifts and,
  for a part between `0` and `1`, the prices are mixed alike, and two layers that lead by `1` at the
  seen pairs give one that does.
* `exists_mix_of_height`: so between a layer and a cheaper one with more height there is one of any
  height between that is cheaper than the first. It is a mix of the two.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*}

/-! ## A layer times a number -/

/-- A layer with what it writes multiplied by a number. -/
noncomputable def Layer.times (layer : Layer G) (value : ℝ) : Layer G where
  width := layer.width
  left := layer.left
  right := layer.right
  out j q := value * layer.out j q

lemma Layer.scores_times (layer : Layer G) (value : ℝ) (x c q : G) :
    (layer.times value).scores x c q = value * layer.scores x c q := by
  simp only [scores, unitScores, times, mul_sum]
  exact sum_congr rfl fun j _ => by ring

lemma Layer.IsReal.times {layer : Layer G} (real : layer.IsReal) (value : ℝ) :
    (layer.times value).IsReal := fun j x =>
  ⟨(real j x).1, (real j x).2.1, by simp [Layer.times, (real j x).2.2]⟩

lemma Layer.price_times_abs [Fintype G] (layer : Layer G) (value : ℝ) :
    (layer.times value).price = |value| * layer.price := by
  have unit : ∀ j, size (fun q => (value : ℂ) * layer.out j q) = |value| * size (layer.out j) :=
    fun j => by
      simp only [size, norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_pow, ← mul_sum]
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (abs_nonneg _)]
  rw [price, price, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  exact (congrArg (size (layer.left j) * size (layer.right j) * ·) (unit j)).trans (by ring)

lemma Layer.price_times [Fintype G] (layer : Layer G) {value : ℝ} (nonneg : 0 ≤ value) :
    (layer.times value).price = value * layer.price := by
  rw [layer.price_times_abs, abs_of_nonneg nonneg]

/-- A layer that leads by `1` leads by `1` when its scores are multiplied by `1` or more. -/
lemma Layer.Leads.times [AddCommGroup G] {layer : Layer G} {seen : Finset (G × G)}
    (leads : layer.Leads seen) {value : ℝ} (one_le : 1 ≤ value) : (layer.times value).Leads seen :=
  fun pair member answer wrong => by
    have h := leads pair member answer wrong
    simp only [Layer.scores_times, Complex.re_ofReal_mul]
    nlinarith

lemma Layer.sum_lift_times [AddCommGroup G] [Fintype G] (layer : Layer G) (value : ℝ) :
    ∑ pair, (layer.times value).lift pair = value * ∑ pair, layer.lift pair := by
  rw [mul_sum]
  refine sum_congr rfl fun pair _ => ?_
  rw [lift, lift, ← Complex.re_ofReal_mul]
  simp only [centered, scores_times, ← mul_sum]
  ring_nf

/-- The lift of an answer whose label, less its mean, the scores are a multiple of. -/
lemma Layer.lift_of_scores [AddCommGroup G] [Fintype G] [DecidableEq G] {layer : Layer G}
    {pair : G × G} {gain : ℝ} (value : ∀ q, layer.scores pair.1 pair.2 q =
      gain * centered (Pi.single (pair.1 + pair.2) 1) q) :
    layer.lift pair = gain * (1 - 1 / (Fintype.card G : ℝ)) := by
  have same : centered (layer.scores pair.1 pair.2) (pair.1 + pair.2) =
      gain * centered (Pi.single (pair.1 + pair.2) 1) (pair.1 + pair.2) := by
    rw [centered, sum_congr rfl fun q _ => value q, ← mul_sum, sum_centered, value]
    simp
  rw [Layer.lift, same, Complex.re_ofReal_mul, re_centered_single, ite_eq_left rfl]

/-- What such lifts sum to, when the scores are the same multiple at each pair. -/
lemma Layer.sum_lift_of_scores [AddCommGroup G] [Fintype G] [DecidableEq G] {layer : Layer G}
    {gain : ℝ} (value : ∀ x c q, layer.scores x c q = gain * centered (Pi.single (x + c) 1) q) :
    ∑ pair, layer.lift pair =
      (Fintype.card G : ℝ) ^ 2 * (gain * (1 - 1 / (Fintype.card G : ℝ))) := by
  rw [sum_congr rfl fun pair _ => Layer.lift_of_scores (value pair.1 pair.2), sum_const, card_univ,
    Fintype.card_prod, nsmul_eq_mul]
  push_cast
  ring

/-! ## A mix of two layers -/

/-- A part of the second layer beside the rest of the first. -/
noncomputable def Layer.mix (first second : Layer G) (part : ℝ) : Layer G :=
  (first.times (1 - part)).less (second.times (-part))

lemma Layer.scores_mix (first second : Layer G) (part : ℝ) (x c q : G) :
    (first.mix second part).scores x c q =
      ((1 - part : ℝ) : ℂ) * first.scores x c q + (part : ℂ) * second.scores x c q := by
  rw [mix, scores_less, scores_times, scores_times]
  push_cast
  ring

lemma Layer.IsReal.mix {first second : Layer G} (first_real : first.IsReal)
    (second_real : second.IsReal) (part : ℝ) : (first.mix second part).IsReal :=
  (first_real.times _).less (second_real.times _)

lemma Layer.price_mix [Fintype G] (first second : Layer G) {part : ℝ} (nonneg : 0 ≤ part)
    (le_one : part ≤ 1) :
    (first.mix second part).price = (1 - part) * first.price + part * second.price := by
  rw [mix, price_less, price_times _ (sub_nonneg.mpr le_one), price_times_abs, abs_neg,
    abs_of_nonneg nonneg]

variable [AddCommGroup G]

lemma Layer.lift_mix [Fintype G] (first second : Layer G) (part : ℝ) (pair : G × G) :
    (first.mix second part).lift pair = (1 - part) * first.lift pair + part * second.lift pair := by
  have value : centered ((first.mix second part).scores pair.1 pair.2) (pair.1 + pair.2) =
      ((1 - part : ℝ) : ℂ) * centered (first.scores pair.1 pair.2) (pair.1 + pair.2) +
        (part : ℂ) * centered (second.scores pair.1 pair.2) (pair.1 + pair.2) := by
    simp only [centered, scores_mix, sum_add_distrib, ← mul_sum]
    ring
  rw [lift, value, Complex.add_re, Complex.re_ofReal_mul, Complex.re_ofReal_mul]
  rfl

lemma Layer.sum_lift_mix [Fintype G] (first second : Layer G) (part : ℝ) :
    ∑ pair, (first.mix second part).lift pair =
      (1 - part) * ∑ pair, first.lift pair + part * ∑ pair, second.lift pair := by
  simp only [lift_mix, sum_add_distrib, ← mul_sum]

lemma Layer.Leads.mix {first second : Layer G} {seen : Finset (G × G)}
    (first_leads : first.Leads seen) (second_leads : second.Leads seen) {part : ℝ}
    (nonneg : 0 ≤ part) (le_one : part ≤ 1) : (first.mix second part).Leads seen :=
  fun pair member answer wrong => by
    have near := first_leads pair member answer wrong
    have far := second_leads pair member answer wrong
    simp only [Layer.scores_mix, Complex.add_re, Complex.re_ofReal_mul]
    nlinarith

/-- **Between a layer and a cheaper one that has more height**, some mix of the two has any height
between and is cheaper than the first. The price is linear along the mixes, and so is the height:
nothing more is behind it. -/
theorem exists_mix_of_height [Fintype G] {first second : Layer G} {seen : Finset (G × G)}
    (first_leads : first.Leads seen) (second_leads : second.Leads seen)
    (dearer : second.price < first.price) {sum : ℝ} (above : ∑ pair, first.lift pair < sum)
    (below : sum ≤ ∑ pair, second.lift pair) : ∃ part, 0 < part ∧ part ≤ 1 ∧
      (first.mix second part).Leads seen ∧ ∑ pair, (first.mix second part).lift pair = sum ∧
        (first.mix second part).price < first.price := by
  have wide : 0 < ∑ pair, second.lift pair - ∑ pair, first.lift pair := by linarith
  have positive : 0 < (sum - ∑ pair, first.lift pair) /
      (∑ pair, second.lift pair - ∑ pair, first.lift pair) := div_pos (by linarith) wide
  have le_one : (sum - ∑ pair, first.lift pair) /
      (∑ pair, second.lift pair - ∑ pair, first.lift pair) ≤ 1 :=
    (div_le_one wide).mpr (by linarith)
  refine ⟨_, positive, le_one, first_leads.mix second_leads positive.le le_one, ?_, ?_⟩
  · rw [Layer.sum_lift_mix]
    field_simp
    ring
  · rw [Layer.price_mix _ _ positive.le le_one]
    nlinarith

/-- The witness: modulo 5, from the table of all pairs, with one unit for each, to twice the clock.
Both lead by `1`, and the second is cheaper and has twice the height. -/
example : ∃ part, 0 < part ∧ part ≤ 1 ∧ ∑ pair, ((tableLayer (univ : Finset (ZMod 5 × ZMod 5))).mix
    ((clockLayer univ).times 2) part).lift pair = 30 := by
  have some : 0 < √(1 - 1 / 5 : ℝ) := Real.sqrt_pos.mpr (by norm_num)
  have root : √(5 : ℝ) < 3 * √(1 - 1 / 5) := by
    rw [Real.sqrt_lt' (by positivity), mul_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  obtain ⟨part, positive, le_one, -, sum, -⟩ := exists_mix_of_height
    (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5)))
    (Layer.Leads.times (fun pair _ => leads_clockLayer univ pair (by simp)) one_le_two)
    (by
      rw [Layer.price_times _ zero_le_two, price_clockLayer, price_tableLayer]
      simp only [card_univ, Fintype.card_prod, ZMod.card]
      push_cast
      linarith) (sum := 30)
    (by
      rw [Layer.sum_lift_of_scores (gain := 1) fun x c q => by simp [scores_tableLayer], ZMod.card]
      norm_num)
    (by
      rw [Layer.sum_lift_of_scores (gain := 2) fun x c q => by
        rw [Layer.scores_times, scores_clockLayer_univ], ZMod.card]
      norm_num)
  exact ⟨part, positive, le_one, sum⟩

end Transformer.TwoBases.TablePrice
