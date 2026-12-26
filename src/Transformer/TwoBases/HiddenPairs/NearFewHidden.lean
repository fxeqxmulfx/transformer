module

public import Transformer.TwoBases.HiddenPairs.FiveHundred
public import Transformer.TwoBases.HiddenPairs.Readable

/-!
# With a small decay the hidden pairs are answered

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units, carried from the least layer to layers near it. Here `least = |G| ^ (3/2)`.

At most a tenth of each row, column and answer is hidden:

* `norm_error_le_of_few_hidden`: a layer that fits the seen pairs has at every hidden pair and every
  candidate an error of at most `240 (cost - least)`.
* `norm_error_le_of_few_hidden_of_decay`: a layer that is no worse than the clock for half the misfit
  plus `decay` times the cost has there an error of at most `240 · decay · |G|`.
* `lead_pos_of_few_hidden_of_decay`: **so with a positive `decay` and `480 · decay · |G| < 1` it answers every
  hidden pair.**

Five hundred evenly hidden pairs modulo 97 (`EvenlyHidden`): the same with `3400` in the place of
`240` (`readable_of_evenlyHidden`, `lead_pos_of_evenlyHidden_of_decay`).

**What it promises.** The hidden pairs are answered by the loss of the seen ones and a small decay on
the cost, whatever the number of units, once the sum of the two is as small as the clock makes it.
**What it does not.** It does not say that training gets there. The decay is on the products of the
sizes, and not the one of Capri-Milli. The numbers `240` and `3400` are what the proof gives and not the
best ones.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {k : Type*} [Fintype k]

section General

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {left right out : k → G → ℂ} {pair : G × G}

/-- **Near the least cost the hidden pairs are nearly right**, with at most a tenth of each line
hidden. -/
theorem norm_error_le_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (outside : pair ∉ seen) (fits : FitsSeen seen left right out) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤
      240 * (cost left right out - (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) :=
  norm_error_le_of_readable (by norm_num) outside (readable_of_few_hidden few outside) fits candidate

/-- **With a small decay the hidden pairs are nearly right**, with at most a tenth of each line
hidden. -/
theorem norm_error_le_of_few_hidden_of_decay
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (outside : pair ∉ seen) {decay : ℝ} (decay_pos : 0 < decay)
    (objective : misfit seen left right out / 2 + decay * cost left right out ≤
      decay * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤ 240 * decay * Fintype.card G :=
  norm_error_le_of_readable_of_decay (by norm_num) outside (readable_of_few_hidden few outside)
    decay_pos objective candidate

/-- **A small decay answers the hidden pairs.** At most a tenth of each row, each column and each answer
is hidden, `decay` is positive, and `480 · decay · |G| < 1`. A layer with any number of units for which half the misfit of
the seen pairs plus `decay` times the cost is no more than for the clock puts the right answer of every
hidden pair before every other candidate. -/
theorem lead_pos_of_few_hidden_of_decay
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (outside : pair ∉ seen) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_small : 480 * decay * Fintype.card G < 1)
    (objective : misfit seen left right out / 2 + decay * cost left right out ≤
      decay * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) {candidate : G}
    (wrong : candidate ≠ pair.1 + pair.2) :
    0 < lead left right out pair.1 pair.2 candidate :=
  lead_pos_of_norm_error_lt (fun candidate => (norm_error_le_of_few_hidden_of_decay few outside
    decay_pos objective candidate).trans_lt (by linarith)) wrong

end General

variable {seen : Finset (ZMod 97 × ZMod 97)} {left right out : k → ZMod 97 → ℂ}
  {pair : ZMod 97 × ZMod 97}

/-- With 500 evenly hidden pairs the seen ones can read every hidden one. -/
theorem readable_of_evenlyHidden (even : EvenlyHidden seen) (outside : pair ∉ seen) :
    Readable seen pair 3400 := by
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_evenlyHidden even
  obtain ⟨trade, traded, short⟩ := exists_trade even.most (by rw [ZMod.card]; norm_num) outside
  rw [ZMod.card] at short
  have reach_eq : √(433 / 9700) ^ 2 * (97 : ℝ) = 433 / 100 := by
    rw [Real.sq_sqrt (by norm_num)]
    norm_num
  refine ⟨weight, trade, 4136 / 10000, √(433 / 9700), balanced, traded, by norm_num,
    Real.sqrt_nonneg _, steadyTogether_of_lines steady fun direction line => ?_, ?_⟩
  · refine (short direction line).trans ?_
    rw [ZMod.card, Nat.cast_ofNat, reach_eq]
    norm_num
  · have product : √(97 : ℝ) / 3400 * √(433 / 9700) = √(433 / 100) / 3400 := by
      rw [div_mul_eq_mul_div, ← Real.sqrt_mul (by norm_num)]
      norm_num
    have root : √(433 / 100 : ℝ) ≤ 20809 / 10000 :=
      Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
    have := Real.sqrt_nonneg (433 / 100 : ℝ)
    rw [ZMod.card, Nat.cast_ofNat, product]
    nlinarith

/-- **A small decay answers 500 evenly hidden pairs modulo 97**, when `0 < decay ≤ 1 / 700000`. -/
theorem lead_pos_of_evenlyHidden_of_decay (even : EvenlyHidden seen) (outside : pair ∉ seen)
    {decay : ℝ} (decay_pos : 0 < decay) (decay_small : decay ≤ 1 / 700000)
    (objective : misfit seen left right out / 2 + decay * cost left right out ≤
      decay * (97 : ℝ) ^ (3 / 2 : ℝ)) {candidate : ZMod 97} (wrong : candidate ≠ pair.1 + pair.2) :
    0 < lead left right out pair.1 pair.2 candidate := by
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  refine lead_pos_of_norm_error_lt (fun candidate => (norm_error_le_of_readable_of_decay
    (by norm_num) outside (readable_of_evenlyHidden even outside) decay_pos (count ▸ objective)
    candidate).trans_lt ?_) wrong
  rw [← count]
  linarith

/-! The witnesses: the clock, with the pair `(0, 0)` modulo 11 hidden. -/

example := norm_error_le_of_few_hidden few_hidden_eleven (pair := (0, 0)) (by simp)
  (fitsSeen_of_fitsLabels fitsLabels_clock _)

example (candidate : ZMod 11) (wrong : candidate ≠ 0 + 0) := lead_pos_of_few_hidden_of_decay
  few_hidden_eleven (pair := (0, 0)) (by simp) (decay := 1 / 6000) (by norm_num)
  (by rw [ZMod.card]; norm_num) (objective_clock _ _).le wrong

end Transformer.TwoBases.HiddenPairs
