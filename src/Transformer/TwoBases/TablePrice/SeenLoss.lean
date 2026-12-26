module

public import Transformer.Grokking.FlatSpectrum.Training.JointGradient
public import Transformer.TwoBases.TablePrice.HeightAbove
public import Transformer.TwoBases.TablePrice.PairWeightsLimit
public import Transformer.TwoBases.TablePrice.RecordedLeast

/-!
# With a hidden pair no clock is best for the loss on the seen pairs plus the price

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper". Training weighs the cross-entropy of the seen pairs against a decay, not a price against a
lead of `1`. Here the decay is a number times the price of a layer of product units with real
weights, not the plain weight decay.

* `exists_better_than_clock`: when some pair is hidden and some pair is seen, no layer whose scores
  are the labels times a positive number is best for this sum, whatever the decay is.

If one were best, no unit would gain more in the loss than it costs. What a unit gains is what it
gets out of the seen pairs, all with one weight. Such weights prove less than the price of the clock
(`pair_weights_below_clock`), so it would cost more than it gains, and a smaller clock would be
better. What the best layer is, and whether it is right at the hidden pairs, is not said.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.Grokking.Geometry (probability)
open Transformer.Grokking.FlatSpectrum.Training (hasDerivAt_crossEntropy_of)
open Transformer.Landscape.Neural (crossEntropy)
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The cross-entropy of the real parts of the scores, summed over the seen pairs. -/
noncomputable def seenLoss (seen : Finset (G × G)) (scores : G → G → G → ℂ) : ℝ :=
  ∑ pair ∈ seen, crossEntropy (fun q => (scores pair.1 pair.2 q).re) (pair.1 + pair.2)

/-- The chance that a clock of this gain leaves to each wrong candidate. -/
noncomputable def wrongChance (G : Type*) [Fintype G] (gain : ℝ) : ℝ :=
  (Real.exp gain + (Fintype.card G - 1))⁻¹

omit [AddCommGroup G] in
lemma wrongChance_pos [Nonempty G] (gain : ℝ) : 0 < wrongChance G gain := by
  have card_ge : (1 : ℝ) ≤ Fintype.card G := by exact_mod_cast Fintype.card_pos
  exact inv_pos.mpr (by linarith [Real.exp_pos gain])

variable [DecidableEq G]

omit [AddCommGroup G] in
/-- The slope of the cross-entropy at the scores of a clock. -/
lemma sum_probability_sub (gain : ℝ) (answer : G) (rate : G → ℝ) :
    ∑ q, probability (fun q => gain * ((if q = answer then 1 else 0) - 1 / (Fintype.card G : ℝ)))
      q * rate q - rate answer =
        -(wrongChance G gain * (Fintype.card G * rate answer - ∑ q, rate q)) := by
  have power : ∀ q, Real.exp (gain * ((if q = answer then 1 else 0) - 1 / (Fintype.card G : ℝ))) =
      Real.exp (-(gain / Fintype.card G)) * (1 + if q = answer then Real.exp gain - 1 else 0) :=
    fun q => by
      split_ifs
      · rw [add_sub_cancel, ← Real.exp_add]
        ring_nf
      · ring_nf
  have total : ∑ q, Real.exp (gain * ((if q = answer then 1 else 0) - 1 / (Fintype.card G : ℝ))) =
      Real.exp (-(gain / Fintype.card G)) * (Real.exp gain + (Fintype.card G - 1)) := by
    simp only [power, ← mul_sum, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one,
      sum_ite_eq', mem_univ, ite_true]
    ring
  have : Nonempty G := ⟨answer⟩
  have positive : 0 < Real.exp gain + (Fintype.card G - 1) := inv_pos.mp (wrongChance_pos gain)
  have each : ∀ q, probability
      (fun q => gain * ((if q = answer then 1 else 0) - 1 / (Fintype.card G : ℝ))) q * rate q =
        wrongChance G gain * (rate q + if q = answer then (Real.exp gain - 1) * rate q else 0) :=
    fun q => by
      rw [probability, total, power, mul_div_mul_left _ _ (Real.exp_pos _).ne', wrongChance]
      split_ifs <;> ring
  rw [sum_congr rfl fun q _ => each q, ← mul_sum, sum_add_distrib, sum_ite_eq',
    ite_eq_left (mem_univ answer), wrongChance]
  field_simp
  ring

/-- **What a small change of the scores of a clock does to the loss**: it falls by the lifts that
the change gives the seen answers, all with one weight. -/
lemma hasDerivAt_seenLoss (seen : Finset (G × G)) {clock : G → G → G → ℂ} {gain : ℝ}
    (label : ∀ x c q, clock x c q = gain * centered (Pi.single (x + c) 1) q) (change : Layer G) :
    HasDerivAt (fun step : ℝ => seenLoss seen fun x c q => clock x c q + step * change.scores x c q)
      (-(wrongChance G gain * Fintype.card G * ∑ pair ∈ seen, change.lift pair)) 0 := by
  have pairs : ∀ pair ∈ seen, HasDerivAt (fun step : ℝ => crossEntropy
      (fun q => (clock pair.1 pair.2 q + step * change.scores pair.1 pair.2 q).re)
        (pair.1 + pair.2)) (-(wrongChance G gain * (Fintype.card G * change.lift pair))) 0 :=
    fun pair _ => by
      have line : ∀ q, HasDerivAt
          (fun step : ℝ => (clock pair.1 pair.2 q + step * change.scores pair.1 pair.2 q).re)
            (change.scores pair.1 pair.2 q).re 0 := fun q => by
        simp only [Complex.add_re, Complex.re_ofReal_mul]
        exact (((hasDerivAt_id (0 : ℝ)).mul_const (change.scores pair.1 pair.2 q).re).const_add
          (clock pair.1 pair.2 q).re).congr_deriv (one_mul _)
      refine (hasDerivAt_crossEntropy_of line (pair.1 + pair.2)).congr_deriv ?_
      have start : (fun q => (clock pair.1 pair.2 q + ((0 : ℝ) : ℂ) *
          change.scores pair.1 pair.2 q).re) = fun q =>
            gain * ((if q = pair.1 + pair.2 then 1 else 0) - 1 / (Fintype.card G : ℝ)) := by
        funext q
        rw [Complex.ofReal_zero, zero_mul, add_zero, label, Complex.re_ofReal_mul,
          re_centered_single]
      rw [start, sum_probability_sub, Layer.lift, centered, Complex.sub_re,
        Complex.div_natCast_re, Complex.re_sum]
      have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
      field_simp
  refine (HasDerivAt.fun_sum pairs).congr_deriv ?_
  rw [sum_neg_distrib, ← mul_sum, ← mul_sum, mul_assoc]

/-- What is no less than at `0` on one side has no negative slope there. -/
lemma slope_nonneg {function : ℝ → ℝ} {slope : ℝ} (derived : HasDerivAt function slope 0)
    (least : ∀ step, 0 < step → step ≤ 1 → function 0 ≤ function step) : 0 ≤ slope := by
  refine ge_of_tendsto derived.tendsto_slope_zero_right ?_
  filter_upwards [Ioc_mem_nhdsGT zero_lt_one] with step member
  rw [zero_add, smul_eq_mul]
  exact mul_nonneg (inv_nonneg.mpr member.1.le) (sub_nonneg.mpr (least step member.1 member.2))

/-- **When some pair is hidden no clock is best for the loss on the seen pairs plus the price.** The
layers have real weights, the group has odd order, and some pair is seen. The scores of the clock
are the labels less their mean, times a positive number. For every positive `decay` some other layer
with real weights has a smaller sum of the cross-entropy of the seen pairs and `decay` times its
price, which is not the plain weight decay.

It is not said that the better layer is wrong at a hidden pair, nor how much better it is. The
scores zero are left out, and with a large `decay` they may be the best. -/
theorem exists_better_than_clock [Nontrivial G] (odd : Odd (Fintype.card G))
    {seen : Finset (G × G)} (nonempty : seen.Nonempty) {hidden : G × G} (outside : hidden ∉ seen)
    {decay gain : ℝ} (decay_pos : 0 < decay) (gain_pos : 0 < gain) {clock : Layer G}
    (real : clock.IsReal)
    (label : ∀ x c q, clock.scores x c q = gain * centered (Pi.single (x + c) 1) q) :
    ∃ layer : Layer G, layer.IsReal ∧ seenLoss seen layer.scores + decay * layer.price <
      seenLoss seen clock.scores + decay * clock.price := by
  by_contra! best
  set worth := wrongChance G gain * Fintype.card G
  have worth_pos : 0 < worth := mul_pos (wrongChance_pos gain) (by exact_mod_cast Fintype.card_pos)
  have gains : ∀ (change : Layer G) (cost : ℝ), (∀ step : ℝ, 0 < step → step ≤ 1 →
      ∃ layer : Layer G, layer.IsReal ∧ layer.price = clock.price + step * cost ∧
        ∀ x c q, layer.scores x c q = clock.scores x c q + step * change.scores x c q) →
      worth * ∑ pair ∈ seen, change.lift pair ≤ decay * cost := fun change cost reach => by
    have slope := slope_nonneg ((hasDerivAt_seenLoss seen label change).add
      ((hasDerivAt_id (0 : ℝ)).mul_const (decay * cost))) fun step positive small => by
        obtain ⟨layer, layer_real, price, scores⟩ := reach step positive small
        have h := best layer layer_real
        have same : layer.scores = fun x c q => clock.scores x c q + step * change.scores x c q :=
          funext fun x => funext fun c => funext fun q => scores x c q
        rw [same, price] at h
        simp only [Pi.add_apply, id, Complex.ofReal_zero, zero_mul, add_zero]
        linarith
    linarith
  have units : ∀ left right out : G → ℂ, (∀ x, (left x).im = 0) → (∀ x, (right x).im = 0) →
      (∀ x, (out x).im = 0) → (weighedPairing (fun pair => if pair ∈ seen then worth else 0)
        left right (centered out)).re ≤ decay * (size left * size right * size out) :=
    fun left right out left_real right_real out_real => by
      set unit : Layer G := .ofUnits (k := Unit) (fun _ => left) (fun _ => right) fun _ => out
      have unit_real : unit.IsReal := fun _ x => ⟨left_real x, right_real x, out_real x⟩
      have price : unit.price = size left * size right * size out := by
        rw [Layer.price_ofUnits, univ_unique, sum_singleton]
      rw [re_weighedPairing_eq_sum_lift, ← price]
      simp only [ite_mul, zero_mul, sum_ite_mem, univ_inter, ← mul_sum]
      refine gains unit unit.price fun step positive _ => ⟨clock.less (unit.times (-step)),
        real.less (unit_real.times _), ?_, fun x c q => ?_⟩
      · rw [Layer.price_less, Layer.price_times_abs, abs_neg, abs_of_pos positive]
      · rw [Layer.scores_less, Layer.scores_times]
        push_cast
        ring
  have smaller := gains (clock.times (-1)) (-clock.price) fun step positive small =>
    ⟨clock.times (1 - step), real.times _, by rw [Layer.price_times _ (by linarith)]; ring,
      fun x c q => by
        rw [Layer.scores_times, Layer.scores_times]
        push_cast
        ring⟩
  rw [sum_congr rfl fun pair _ => Layer.lift_of_scores (gain := -gain) fun q => by
    rw [Layer.scores_times, label]
    push_cast
    ring, sum_const, nsmul_eq_mul] at smaller
  obtain ⟨some, member⟩ := nonempty
  have less := pair_weights_below_clock odd units (first := some) (second := hidden)
    (by rw [ite_eq_left member, ite_eq_right outside]; exact worth_pos.ne')
  rw [sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul] at less
  have whole : gain * (realClockLayer G).price ≤ clock.price := by
    refine (le_of_eq ?_).trans (real.price_ge_of_sum_lift odd (Layer.sum_lift_of_scores label))
    rw [price_realClockLayer odd]
    field_simp
  linarith [mul_lt_mul_of_pos_left less gain_pos, mul_le_mul_of_nonneg_left whole decay_pos.le]

/-- The witness: the split of seed 4, the clock with real weights and any decay above zero. -/
example (decay : ℝ) (positive : 0 < decay) :
    let sum := fun layer : Layer (ZMod 97) =>
      seenLoss (recordedSeen 4) layer.scores + decay * layer.price
    ∃ layer : Layer (ZMod 97), layer.IsReal ∧ sum layer < sum (realClockLayer (ZMod 97)) := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  obtain ⟨hidden, outside⟩ := exists_notMem_of_card_compl (recorded_spread 4).1 (by norm_num)
  exact exists_better_than_clock odd_card
    (card_pos.mp (by rw [recorded_card]; norm_num)) outside positive one_pos
      isReal_realClockLayer fun x c q => by rw [scores_realClockLayer, Complex.ofReal_one, one_mul]

end Transformer.TwoBases.TablePrice
