module

public import Transformer.TwoBases.LeadsByDecay.QuietUnits

/-!
# What a recorded run sees: with quiet units the least weight decay is that of a clock

Source: `experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole* and § *Weight decay and the
hidden pairs*. The hidden pairs are the 500 of a recorded seed, and the layer has to lead by `1` at the other 8909.
Which layer has the least weight decay then is open. This file has the answer when no unit is loud, measured by the
product of its three sizes.

* `le_decay_of_loudest`: when no unit has a larger product than `loudest`, the weight decay is at least
  `3 · 96 · √97 / loudest ^ (1/3)`.
* `isLeast_decay_of_quiet`: **among the layers whose units have products of at most `√97 = 9.85` the least weight
  decay is `288 · 97 ^ (1/3) = 1323.3`**, and the clock of all waves but the constant one, all equally loud, has it.
* `lead_eq_one_of_quiet`: **and each layer of this kind with this weight decay leads by exactly `1` at all pairs, the
  500 hidden ones included.**
* `exists_loud_unit`: a layer with half of this has a unit seven times as loud.

**What it does not say.** Anything of the layer of least weight decay of all. That one has louder units: the clock of
eight waves of `TablePrice.EightWaves` has at most `689.6`, with products of `153.9`. Few loud units are cheaper than
many quiet ones, and for them the question stays open. That the units of a trained network are quiet is not said
either. Its weights are real; for these the bound holds, and that a layer attains it is not said.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.TwoBases.HiddenPairs
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {seen : Finset (ZMod 97 × ZMod 97)} {seed : ℕ} {layer : Layer (ZMod 97)}

/-- **What a layer pays for leads at what a recorded run sees, if no unit is louder than `loudest`**, by the product of
its three sizes. The weights are complex and the width is any. `evenlyHidden_of_recorded` has the hypothesis for the
ten recorded seeds. -/
theorem le_decay_of_loudest (even : EvenlyHidden seen) (leads : layer.Leads seen) {loudest : ℝ}
    (nonneg : 0 ≤ loudest) (quiet : ∀ unit, layer.unitPrice unit ≤ loudest) :
    3 * (√97 * 96) ≤ loudest ^ (1 / 3 : ℝ) * layer.decay := by
  obtain ⟨weight, balanced, positive, steady⟩ := exists_balanced_of_evenlyHidden even
  refine (congrArg (3 * ·) root_mul_card).symm.le.trans (le_decay_of_balanced balanced (fun x c => ?_)
    (by norm_num) (by norm_num) steady leads nonneg quiet)
  by_cases member : (x, c) ∈ seen
  · exact (positive x c member).le
  · rw [balanced.hidden x c member]

/-- The number for units of at most `√97`. -/
lemma root_ninetySeven : (√97 : ℝ) ^ (1 / 3 : ℝ) * (288 * (97 : ℝ) ^ (1 / 3 : ℝ)) = 3 * (√97 * 96) := by
  have root : (√97 : ℝ) ^ (1 / 3 : ℝ) * (97 : ℝ) ^ (1 / 3 : ℝ) = √97 := by
    rw [← Real.mul_rpow (Real.sqrt_nonneg _) (by norm_num)]
    nth_rw 2 [← Real.mul_self_sqrt (show (0 : ℝ) ≤ 97 by norm_num)]
    rw [← mul_assoc, ← pow_three', ← Real.rpow_natCast, ← Real.rpow_mul (Real.sqrt_nonneg _)]
    norm_num
  linear_combination 288 * root

/-- That clock modulo 97. -/
lemma exists_quiet_clock_ninetySeven : ∃ clock : Layer (ZMod 97), clock.Leads univ ∧
    (∀ unit, clock.unitPrice unit ≤ √97) ∧ clock.decay = 288 * (97 : ℝ) ^ (1 / 3 : ℝ) := by
  obtain ⟨clock, -, leads, price, decay⟩ := exists_quiet_clock (ZMod 97)
  rw [ZMod.card] at price decay
  exact ⟨clock, leads, fun unit => (price unit).le.trans_eq (by norm_num), decay.trans (by norm_num)⟩

/-- **Among the layers of quiet units a clock is the cheapest for what a recorded run sees.** The layers have complex
weights, lead by `1` at the 8909 pairs that the seed leaves, and no unit has a product of its three sizes above
`√97`. The least weight decay is `288 · 97 ^ (1/3) = 1323.3`. Layers with louder units can have about half of it. -/
theorem isLeast_decay_of_quiet (recorded : seed < 10) : IsLeast (Layer.decay '' {layer : Layer (ZMod 97) |
    layer.Leads (drawnPairs seed)ᶜ ∧ ∀ unit, layer.unitPrice unit ≤ √97}) (288 * (97 : ℝ) ^ (1 / 3 : ℝ)) := by
  constructor
  · obtain ⟨clock, leads, quiet, decay⟩ := exists_quiet_clock_ninetySeven
    exact ⟨clock, ⟨leads_of_subset leads (subset_univ _), quiet⟩, decay⟩
  · rintro _ ⟨layer, ⟨leads, quiet⟩, rfl⟩
    have bound := le_decay_of_loudest (evenlyHidden_of_recorded recorded) leads (Real.sqrt_nonneg _) quiet
    rw [← root_ninetySeven] at bound
    exact le_of_mul_le_mul_left bound (Real.rpow_pos_of_pos (Real.sqrt_pos.mpr (by norm_num)) _)

/-- **And it is right at the 500 hidden pairs**: each layer of such units with this weight decay that leads by `1` at
the seen pairs leads by exactly `1` at every pair. Without the bound on the units this is not shown. -/
theorem lead_eq_one_of_quiet (recorded : seed < 10) (leads : layer.Leads (drawnPairs seed)ᶜ)
    (quiet : ∀ unit, layer.unitPrice unit ≤ √97) (least : layer.decay ≤ 288 * (97 : ℝ) ^ (1 / 3 : ℝ))
    (x c : ZMod 97) {q : ZMod 97} (wrong : q ≠ x + c) :
    (layer.scores x c (x + c)).re - (layer.scores x c q).re = 1 := by
  have price := price_le_of_loudest (Real.sqrt_nonneg _) quiet
  have cost : layer.price ≤ 1 * (√97 * 96) := by
    have scaled := mul_le_mul_of_nonneg_left least (Real.rpow_nonneg (Real.sqrt_nonneg (97 : ℝ)) (1 / 3 : ℝ))
    rw [root_ninetySeven] at scaled
    linarith
  exact (Complex.sub_re _ _).symm.trans (lead_eq_of_recorded recorded (one_le_lead leads) cost x c wrong)

/-- **A layer that is as cheap as the clock of eight waves has a loud unit**, if it leads by `1` at what a recorded run
sees: some product of three sizes is above `69`, seven times that of the units above. -/
theorem exists_loud_unit (recorded : seed < 10) (leads : layer.Leads (drawnPairs seed)ᶜ)
    (cheap : layer.decay ≤ 689.6) : ∃ unit, 69 < layer.unitPrice unit := by
  by_contra! quiet
  have bound := le_decay_of_loudest (evenlyHidden_of_recorded recorded) leads (by norm_num) quiet
  have root : (69 : ℝ) ^ (1 / 3 : ℝ) ≤ 4.102 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by norm_num) ?_
    rw [rpow_third_cube (by norm_num)]
    norm_num
  have many : 9.8488 ≤ √(97 : ℝ) := Real.le_sqrt_of_sq_le (by norm_num)
  nlinarith [mul_le_mul root cheap (decay_nonneg layer) (by norm_num)]

/-! The witnesses, for the seed `3`: the clock of all waves but the constant one, and that of the eight waves. -/

example (x c q : ZMod 97) (wrong : q ≠ x + c) : ∃ clock : Layer (ZMod 97),
    (clock.scores x c (x + c)).re - (clock.scores x c q).re = 1 := by
  obtain ⟨clock, leads, quiet, decay⟩ := exists_quiet_clock_ninetySeven
  exact ⟨clock, lead_eq_one_of_quiet (seed := 3) (by norm_num) (leads_of_subset leads (subset_univ _)) quiet decay.le x c wrong⟩

example : ∃ (clock : Layer (ZMod 97)) (unit : Fin clock.width), 69 < clock.unitPrice unit := by
  obtain ⟨clock, -, leads, decay⟩ := exists_clock_of_eightWaves
  exact ⟨clock, exists_loud_unit (seed := 3) (by norm_num) (leads_of_subset leads (subset_univ _))
    (by linarith [rootSum_eightWaveLayer])⟩

end Transformer.TwoBases.LeadsByDecay
