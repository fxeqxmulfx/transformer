module

public import Transformer.TwoBases.TwoRoads.FreeDivisions

/-!
# Beside a memory of whole divisions one sine can be steeper than the uncut Legendre unit

Source: `experiments/capri_milli_convergence/tracks/roads.md`: "That the table of divisions is made
from the memory of triples stays a guess."

`Memory` has a memory that leaves the same share everywhere, and both gains shrink by it. Here the
memory knows whole divisions `a / b`, with every `c`, and leaves the set `free` of the divisions to
the two roads. Let it leave `count` of the 96 divisions of each nonzero quotient.

* `legendre_pull_free`: the unit of the Legendre symbol has the pull `count / 96 · √9312`.
* `sine_pull_free`: the unit of one sine, with its table cut to the free divisions, has the pull
  `√(count / 96) · √4656`. A table can gather all its size at the free places.
* `sine_steeper_iff`: so the sine is the steeper one of these two units if and only if less than
  half of the divisions are free.

**What this does not say.** It does not say that such a memory favours the other road. The Legendre
unit here keeps the rows that it has without a memory. In the example below the free divisions are
those by 24 denominators, and there a unit of the common road with its row of `b` cut to these 24 is
again `√2` times as steep as the sine (`CutRows`). Whether some set of free divisions favours the
other road over every unit of the common one is open. And the memory of the runs is of single
triples, drawn at random: it holds no whole divisions.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (card_units missed)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {free : Finset Pair} {count : ℕ}

/-- **Beside a memory of whole divisions the Legendre symbol loses what the memory knows**: of its
pull `√9312` the share `count / 96` is left. -/
theorem legendre_pull_free (even : ∀ quotient ≠ 0,
      #(free.filter fun pair => pair.1 / (pair.2 : ZMod 97) = quotient) = count) (here : k) :
    ⟪leftScores (allButFree free), commonScores (legendreWeights here)⟫_ℝ =
      count / 96 * √9312 := by
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 96 by norm_num)
  have total : ∑ quotient, differenceSum legendreSums quotient = 0 := by
    simp only [differenceSum_legendre, ← mul_sum, sum_legendre, mul_zero]
  have pull := sum_free_eq free (fun pair => legendreNumerator pair.1 * legendreDenominator pair.2)
    (by rw [differenceSum_legendre, legendre_zero, mul_zero]) total
  rw [commonScores_legendreWeights, inner_leftScores]
  refine pull.trans ?_
  have term (pair : Pair) : legendreNumerator pair.1 * legendreDenominator pair.2 *
      differenceSum legendreSums (pair.1 / (pair.2 : ZMod 97)) =
        97 / (96 * √9312) * legendre (pair.1 / (pair.2 : ZMod 97)) ^ 2 := by
    have whole : legendre pair.1 = legendre (pair.1 / (pair.2 : ZMod 97)) * legendre pair.2 := by
      rw [← legendre_mul, div_mul_cancel₀ _ pair.2.ne_zero]
    have square := legendre_sq (pair.2 : ZMod 97)
    rw [ite_eq_right pair.2.ne_zero] at square
    rw [differenceSum_legendre, legendreNumerator, legendreDenominator, div_mul_div_comm, root,
      whole]
    calc _ = 97 / (96 * √9312) * legendre (pair.1 / (pair.2 : ZMod 97)) ^ 2 *
          legendre pair.2 ^ 2 := by ring
      _ = _ := by rw [square, mul_one]
  rw [sum_congr rfl fun pair _ => term pair, ← mul_sum,
    sum_free_quotient even (function := fun quotient => legendre quotient ^ 2)
      (by rw [legendre_zero]; norm_num), sum_legendre_sq]
  field_simp
  rw [Real.sq_sqrt (by norm_num)]
  ring

/-- The table of the free divisions: the sine of the quotient there and `0` elsewhere. -/
noncomputable def freeDivisions (wave : ZMod 97) (free : Finset Pair) (count : ℕ) (pair : Pair) :
    ℝ :=
  (if pair ∈ free then sine wave (pair.1 / (pair.2 : ZMod 97)) else 0) / √(count * (97 / 2))

/-- It has the size `1`. -/
lemma realSize_freeDivisions (wave_ne : wave ≠ 0) (count_pos : 0 < count)
    (even : ∀ quotient ≠ 0,
      #(free.filter fun pair => pair.1 / (pair.2 : ZMod 97) = quotient) = count) :
    realSize (freeDivisions wave free count) = 1 := by
  refine realSize_div (by positivity) ?_
  simp only [ite_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
  rw [sum_ite_mem, univ_inter, sum_free_quotient even
    (function := fun quotient => sine wave quotient ^ 2) (by rw [sine_zero]; norm_num),
      sum_sine_sq wave_ne]

/-- **Beside a memory of whole divisions the sine loses less**: with its table cut to the free
divisions it has the pull `√(count / 96) · √4656`. -/
theorem sine_pull_free (wave_ne : wave ≠ 0) (count_pos : 0 < count) (even : ∀ quotient ≠ 0,
      #(free.filter fun pair => pair.1 / (pair.2 : ZMod 97) = quotient) = count) (here : l) :
    ⟪leftScores (allButFree free), otherScores (oneUnit here (freeDivisions wave free count)
      (cosineSummand wave) (sineCandidate wave))⟫_ℝ = √(count / 96) * √4656 := by
  have total : ∑ quotient, differenceSum (fun pair : ZMod 97 × ZMod 97 =>
      cosineSummand wave pair.1 * sineCandidate wave pair.2) quotient = 0 := by
    simp only [differenceSum_sine wave_ne, sum_sine wave_ne]
  have pull := sum_free_eq free (freeDivisions wave free count)
    (by rw [differenceSum_sine wave_ne, sine_zero]) total
  have scores : otherScores (oneUnit here (freeDivisions wave free count) (cosineSummand wave)
      (sineCandidate wave)) = product otherCut (freeDivisions wave free count) (cosineSummand wave)
        (sineCandidate wave) := roadScores_oneUnit _ _ _ _ _
  have same : ∑ question, allButFree free question * ∑ candidate, missed question candidate *
      product otherCut (freeDivisions wave free count) (cosineSummand wave) (sineCandidate wave)
        (question, candidate) = ∑ question, allButFree free question * ∑ candidate,
          missed question candidate * (freeDivisions wave free count question.1 *
            (cosineSummand wave question.2 * sineCandidate wave candidate)) := by
    refine sum_congr rfl fun question _ => congrArg _ (sum_congr rfl fun candidate _ => ?_)
    exact congrArg _ (mul_assoc _ _ _)
  rw [scores, inner_leftScores, same]
  refine pull.trans ?_
  have term (pair : Pair) (member : pair ∈ free) : freeDivisions wave free count pair *
      differenceSum (fun pair : ZMod 97 × ZMod 97 => cosineSummand wave pair.1 *
        sineCandidate wave pair.2) (pair.1 / (pair.2 : ZMod 97)) =
          (√(count * (97 / 2)))⁻¹ * sine wave (pair.1 / (pair.2 : ZMod 97)) ^ 2 := by
    rw [differenceSum_sine wave_ne, freeDivisions, ite_eq_left member]
    ring
  rw [sum_congr rfl term, ← mul_sum, sum_free_quotient even
    (function := fun quotient => sine wave quotient ^ 2) (by rw [sine_zero]; norm_num),
      sum_sine_sq wave_ne, ← Real.sqrt_mul (by positivity),
      show (count : ℝ) / 96 * 4656 = count * (97 / 2) by ring, inv_mul_eq_div]
  exact Real.div_sqrt

/-- **The sine is the steeper of the two if and only if fewer than 48 of the 96 divisions of each
quotient are free.** -/
theorem sine_steeper_iff (count_pos : 0 < count) :
    (count : ℝ) / 96 * √9312 < √(count / 96) * √4656 ↔ count < 48 := by
  have positive : (0 : ℝ) < count := Nat.cast_pos.2 count_pos
  rw [← Real.sqrt_mul (by positivity), Real.lt_sqrt (by positivity), mul_pow,
    Real.sq_sqrt (by norm_num), ← Nat.cast_lt (α := ℝ)]
  constructor <;> intro below
  · have := lt_of_mul_lt_mul_left (a := (count : ℝ)) (b := count) (c := 48) (by linarith)
      positive.le
    exact_mod_cast this
  · have := mul_lt_mul_of_pos_left below positive
    rw [Nat.cast_ofNat] at this
    linarith

/-- A set of denominators gives a set of divisions with as many for every quotient. -/
lemma count_free (denominators : Finset (ZMod 97)ˣ) (quotient : ZMod 97) :
    #((univ ×ˢ denominators : Finset Pair).filter fun pair =>
      pair.1 / (pair.2 : ZMod 97) = quotient) = #denominators := by
  refine card_bij' (fun pair _ => pair.2)
    (fun denominator _ => (quotient * denominator, denominator))
    (fun pair member => (mem_product.1 (mem_filter.1 member).1).2) (fun denominator member => ?_)
    (fun pair member => ?_) (fun _ _ => rfl)
  · refine mem_filter.2 ⟨mem_product.2 ⟨mem_univ _, member⟩, ?_⟩
    exact mul_div_cancel_right₀ _ denominator.ne_zero
  · refine Prod.ext ?_ rfl
    change quotient * (pair.2 : ZMod 97) = pair.1
    rw [← (mem_filter.1 member).2, div_mul_cancel₀ _ pair.2.ne_zero]

/-- A memory of the divisions by 72 of the 96 denominators: a quarter of the pull of the uncut
Legendre unit is left and half of that of the sine, which is the steeper one of these two. A unit of
the common road with a cut row is steeper than both, see the example of `CutRows`. -/
example : ∃ free : Finset Pair,
    ⟪leftScores (allButFree free), commonScores (legendreWeights (0 : Fin 2))⟫_ℝ = √9312 / 4 ∧
      ⟪leftScores (allButFree free), otherScores (oneUnit (0 : Fin 2) (freeDivisions 4 free 24)
        (cosineSummand 4) (sineCandidate 4))⟫_ℝ = √4656 / 2 ∧ √9312 / 4 < √4656 / 2 := by
  obtain ⟨denominators, -, size⟩ := exists_subset_card_eq
    (show 24 ≤ #(univ : Finset (ZMod 97)ˣ) by rw [card_univ, card_units]; norm_num)
  have even : ∀ quotient ≠ 0, #((univ ×ˢ denominators : Finset Pair).filter fun pair =>
      pair.1 / (pair.2 : ZMod 97) = quotient) = 24 := fun quotient _ => by
    rw [count_free, size]
  have half : √((24 : ℕ) / 96 : ℝ) = 1 / 2 := by
    rw [show ((24 : ℕ) / 96 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have steeper := (sine_steeper_iff (count := 24) (by norm_num)).2 (by norm_num)
  have common := legendre_pull_free even (0 : Fin 2)
  have other := sine_pull_free (wave := 4) (by decide) (by norm_num) even (0 : Fin 2)
  rw [half] at steeper other
  exact ⟨_, common.trans (by push_cast; ring), other.trans (by ring), by
    push_cast at steeper
    linarith⟩

end Transformer.TwoBases.TwoRoads
