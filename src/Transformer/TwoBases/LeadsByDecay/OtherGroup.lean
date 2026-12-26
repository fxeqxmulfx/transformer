module

public import Transformer.TwoBases.LeadsByDecay.Seven

/-!
# With complex weights too: twelve pairs of 49 hidden, and adding modulo 8 is cheaper

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. `SevenWrong` has real
weights and one hidden pair. With complex weights the search of `experiments/capri_milli_convergence` never found
a layer cheaper than the clock with one pair hidden. With more it did, and this file has one that can be read.

Write the residues modulo 7 as `-3, …, 3`. A pair has a *carry* when the sum of its two numbers is not one of
these. There are 12 such pairs. Without a carry the sum modulo 7 is the sum modulo 8. So when just the pairs with
a carry are hidden, what is seen does not tell the two groups apart, and modulo 8 two waves do what takes three
modulo 7: the waves `1` and `3` together are `1` at the distance `0`, `-1` at `4` and `0` elsewhere.

* `exists_layer_of_placed_waves`: for places of the residues in another group, a layer with waves of that group.
* `exists_cheaper_of_carry`: **two complex units lead by `1` at the 37 pairs without a carry with the weight decay
  `21 · 2 ^ (1/3) = 26.46`, less than any clock modulo 7, which has at least `27.33`. At no pair with a carry does
  the right answer lead: a wrong one is ahead by `1` at 6 of them and ties with it at the other 6.**

**What it does not say.** That it is the layer of least weight decay for these pairs. The search found one of
`26.277`, with the same leads at the hidden pairs to three digits. A quarter of all pairs is hidden here, and not
at random. The runs hide a twentieth at random, and for that nothing like this was found. Nothing is said of
modulo 97.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- **A layer with the waves of another group.** Each element of `G` has a place in `H`, and the layer scores the
candidates by the distance of the places in `H`. Its weight decay has the order of `G` in it, not that of `H`. -/
theorem exists_layer_of_placed_waves {G H ι : Type*} [Fintype G] [AddCommGroup H] [Finite H] [Fintype ι]
    (place : G → H) (waves : ι → AddChar H ℂ) {factor : ℝ} (nonneg : 0 ≤ factor) : ∃ layer : Layer G,
      (∀ x c q, (layer.scores x c q).re = factor * ∑ i, (waves i (place q - place x - place c)).re) ∧
      layer.decay = 3 * (Fintype.card ι * (√(Fintype.card G : ℝ) ^ 3 * factor) ^ (2 / 3 : ℝ)) := by
  set start : Layer G := .ofUnits (k := ι) (fun i x => conj (waves i (place x)))
    (fun i c => conj (waves i (place c))) fun i q => (factor : ℂ) * waves i (place q) with start_def
  obtain ⟨layer, same, -, -, decay⟩ := start.exists_balanced
  refine ⟨layer, fun x c q => ?_, decay.trans ?_⟩
  · rw [same, start_def, Layer.scores_ofUnits, ← Complex.re_sum, ← Complex.re_ofReal_mul, mul_sum]
    refine congrArg Complex.re (sum_congr rfl fun i _ => ?_)
    rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
      AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
    ring
  · have unit (i : ι) : size (fun x => conj (waves i (place x))) * size (fun c => conj (waves i (place c))) *
        size (fun q => (factor : ℂ) * waves i (place q)) = √(Fintype.card G : ℝ) ^ 3 * factor := by
      have plain : size (fun x => conj (waves i (place x))) = √(Fintype.card G : ℝ) := by simp [size]
      have written : size (fun q => (factor : ℂ) * waves i (place q)) = factor * √(Fintype.card G : ℝ) := by
        rw [Layer.smul_size _ nonneg]
        simp [size]
      rw [plain, written]
      ring
    rw [start_def, Layer.rootSum_ofUnits, sum_congr rfl fun i _ => congrArg (· ^ (2 / 3 : ℝ)) (unit i),
      sum_const, card_univ, nsmul_eq_mul]

/-- The places modulo 8 of the residues modulo 7, those of `0, 1, 2, 3, -3, -2, -1`. -/
def digit : ZMod 7 → ZMod 8 := ![0, 1, 2, 3, -3, -2, -1]

/-- The pairs whose sum is the same modulo 8. -/
def withoutCarry : Finset (ZMod 7 × ZMod 7) := {pair | digit (pair.1 + pair.2) = digit pair.1 + digit pair.2}

lemma card_compl_withoutCarry : #withoutCarryᶜ = 12 := by decide

/-- What the two waves write, by the distance modulo 8. -/
def eightScore (distance : ZMod 8) : ℤ := if distance = 0 then 1 else if distance = 4 then -1 else 0

/-- **The waves `1` and `3` modulo 8 together.** -/
lemma half_sum_waves (distance : ZMod 8) : (1 / 2 : ℝ) * ∑ i : Fin 2,
    (ZMod.stdAddChar.mulShift (![1, 3] i : ZMod 8) distance : ℂ).re = eightScore distance := by
  have half : (ZMod.stdAddChar (4 : ZMod 8) : ℂ) = -1 := by
    have square : (ZMod.stdAddChar (4 : ZMod 8) : ℂ) * ZMod.stdAddChar (4 : ZMod 8) = 1 := by
      rw [← AddChar.map_add_eq_mul, show (4 : ZMod 8) + 4 = 0 by decide, AddChar.map_zero_eq_one]
    refine (mul_self_eq_one_iff.mp square).resolve_left fun one => ?_
    exact absurd (ZMod.injective_stdAddChar (one.trans (AddChar.map_zero_eq_one _).symm)) (by decide)
  have quarter : (ZMod.stdAddChar (2 : ZMod 8) : ℂ).re = 0 := by
    have square : (ZMod.stdAddChar (2 : ZMod 8) : ℂ) * ZMod.stdAddChar (2 : ZMod 8) = -1 := by
      rw [← AddChar.map_add_eq_mul, show (2 : ZMod 8) + 2 = 4 by decide, half]
    have one := Complex.normSq_eq_norm_sq (ZMod.stdAddChar (2 : ZMod 8))
    rw [AddChar.norm_apply, one_pow, Complex.normSq_apply] at one
    have real := congrArg Complex.re square
    rw [Complex.mul_re, Complex.neg_re, Complex.one_re] at real
    exact mul_self_eq_zero.mp (by linarith)
  have opposite (step : ZMod 8) : (ZMod.stdAddChar (-step) : ℂ).re = (ZMod.stdAddChar step : ℂ).re := by
    rw [AddChar.map_neg_eq_conj, Complex.conj_re]
  have across (step : ZMod 8) : (ZMod.stdAddChar (step + 4) : ℂ).re = -(ZMod.stdAddChar step : ℂ).re := by
    rw [AddChar.map_add_eq_mul, half, mul_neg_one, Complex.neg_re]
  rw [Fin.sum_univ_two]
  simp only [AddChar.mulShift_apply, Matrix.cons_val_zero, Matrix.cons_val_one, one_mul]
  have cases : distance = 0 ∨ distance = 4 ∨ distance = 2 ∨ distance = -2 ∨ 3 * distance = -distance + 4 := by
    revert distance
    decide
  rcases cases with rfl | rfl | rfl | rfl | odd
  · simp [eightScore]
    norm_num
  · rw [show (3 : ZMod 8) * 4 = 4 by decide, half, eightScore]
    norm_num [show (4 : ZMod 8) ≠ 0 by decide]
  · rw [show (3 : ZMod 8) * 2 = -2 by decide, opposite, quarter, eightScore]
    norm_num [show (2 : ZMod 8) ≠ 0 by decide, show (2 : ZMod 8) ≠ 4 by decide]
  · rw [show (3 : ZMod 8) * -2 = 2 by decide, opposite, quarter, eightScore]
    norm_num [show (-2 : ZMod 8) ≠ 0 by decide, show (-2 : ZMod 8) ≠ 4 by decide]
  · have none : eightScore distance = 0 := by
      revert distance
      decide
    rw [odd, across, opposite, none]
    norm_num

/-- The score of a candidate at a pair, by the places modulo 8. -/
def carryScore (pair : ZMod 7 × ZMod 7) (answer : ZMod 7) : ℤ :=
  eightScore (digit answer - digit pair.1 - digit pair.2)

/-- The pairs at which a wrong answer is ahead. -/
def missedPairs : Finset (ZMod 7 × ZMod 7) :=
  {pair | ∃ answer, carryScore pair (pair.1 + pair.2) + 1 ≤ carryScore pair answer}

/-- **Adding modulo 8 is cheaper, and wrong where the two groups differ.** Modulo 7 with the 12 pairs hidden that
have a carry, some layer with complex weights leads by `1` at the 37 seen pairs, has the weight decay
`21 · 2 ^ (1/3) = 26.46`, less than every clock that leads there, and at each hidden pair some wrong answer has at
least the score of the right one, at 6 of them by `1` more. That the layer of least weight decay is wrong at a
hidden pair is not said. -/
theorem exists_cheaper_of_carry : ∃ layer : Layer (ZMod 7), layer.Leads withoutCarry ∧
    layer.decay = 21 * (2 : ℝ) ^ (1 / 3 : ℝ) ∧
    (∀ clock : Layer (ZMod 7), clock.IsClock → clock.Leads withoutCarry → layer.decay < clock.decay) ∧
    (∀ pair ∉ withoutCarry, ∃ answer, answer ≠ pair.1 + pair.2 ∧
      (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re ≤ (layer.scores pair.1 pair.2 answer).re) ∧
    missedPairs ⊆ withoutCarryᶜ ∧ #missedPairs = 6 ∧ ∀ pair ∈ missedPairs, ∃ answer,
      (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re + 1 ≤ (layer.scores pair.1 pair.2 answer).re := by
  obtain ⟨layer, scores, decay⟩ := exists_layer_of_placed_waves digit
    (fun i : Fin 2 => ZMod.stdAddChar.mulShift (![1, 3] i : ZMod 8)) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
  have value (pair : ZMod 7 × ZMod 7) (answer : ZMod 7) :
      (layer.scores pair.1 pair.2 answer).re = carryScore pair answer :=
    (scores _ _ _).trans (half_sum_waves _)
  have cost : layer.decay = 21 * (2 : ℝ) ^ (1 / 3 : ℝ) := by
    rw [decay]
    refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
    have square : √(7 : ℝ) ^ 2 = 7 := Real.sq_sqrt (by norm_num)
    rw [mul_pow, mul_pow, mul_pow, rpow_two_thirds_cube (by positivity), rpow_third_cube (by norm_num),
      Fintype.card_fin, ZMod.card, mul_pow, ← pow_mul, pow_mul' _ 3 2]
    push_cast
    rw [square]
    norm_num
  refine ⟨layer, fun pair seen answer wrong => ?_, cost, fun clock is_clock leads => ?_,
    fun pair hidden => ?_, by decide +kernel, by decide +kernel, fun pair missed => ?_⟩
  · have table : ∀ pair ∈ withoutCarry, ∀ answer, answer ≠ pair.1 + pair.2 →
        carryScore pair answer + 1 ≤ carryScore pair (pair.1 + pair.2) := by decide +kernel
    rw [value, value]
    exact_mod_cast table pair seen answer wrong
  · refine lt_of_lt_of_le ?_ (isLeast_decay_seven.2
      ⟨clock, is_clock.leads_univ (seen := withoutCarry) ⟨(0, 0), by decide⟩ leads, rfl⟩)
    rw [cost]
    refine lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_
    rw [mul_pow, mul_pow, rpow_third_cube (by norm_num), rpow_third_cube (by norm_num)]
    norm_num
  · have table : ∀ pair ∉ withoutCarry, ∃ answer, answer ≠ pair.1 + pair.2 ∧
        carryScore pair (pair.1 + pair.2) ≤ carryScore pair answer := by decide +kernel
    obtain ⟨answer, wrong, ahead⟩ := table pair hidden
    refine ⟨answer, wrong, ?_⟩
    rw [value, value]
    exact_mod_cast ahead
  · obtain ⟨answer, ahead⟩ := (mem_filter.mp missed).2
    refine ⟨answer, ?_⟩
    rw [value, value]
    exact_mod_cast ahead

end Transformer.TwoBases.LeadsByDecay
