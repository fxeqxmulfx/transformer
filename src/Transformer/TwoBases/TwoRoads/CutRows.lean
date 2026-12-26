module

public import Transformer.TwoBases.TwoRoads.DivisionMemory
public import Transformer.TwoBases.TwoRoads.RaceStarts

/-!
# The common road can cut its rows too: beside a memory of whole divisions it stays `√2` steeper

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the memory of the runs and the table
of the divisions. `DivisionMemory` compares two units beside a memory that knows whole divisions,
the uncut unit of the Legendre symbol and a sine whose table is cut to the free divisions. The sine
is the steeper one if less than half of the divisions are free.

That is not yet a comparison of the two roads. Let the free divisions be those by a set of `count`
denominators, as in the example there. Then the row of `b` can be cut to this set as well as a table
can be, and `cut_pull_free` has the pull of the Legendre unit with such a row:
`√(count / 96) · √9312`. That is `√2` times the pull of the sine, for every such set.

**What this does not say.** For other sets of free divisions, which no row of `b` finds, nothing is
shown here about which road is the steeper one. This is open.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair fact97)
open Transformer.TwoBases.Standstill (card_units)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {denominators : Finset (ZMod 97)ˣ}

/-- The row of `b` that reads the Legendre symbol at a set of denominators and is `0` elsewhere. -/
noncomputable def cutDenominator (denominators : Finset (ZMod 97)ˣ) (number : (ZMod 97)ˣ) : ℝ :=
  (if number ∈ denominators then legendre number else 0) / √(#denominators)

/-- It has the size `1`. -/
lemma realSize_cutDenominator (some_free : denominators.Nonempty) :
    realSize (cutDenominator denominators) = 1 := by
  refine realSize_div (Nat.cast_pos.2 some_free.card_pos) ?_
  simp only [ite_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
  rw [sum_ite_mem, univ_inter]
  have one (number : (ZMod 97)ˣ) (_ : number ∈ denominators) : legendre number ^ 2 = 1 := by
    rw [legendre_sq, ite_eq_right number.ne_zero]
  rw [sum_congr rfl one, sum_const, nsmul_one]

/-- **Beside a memory of all divisions but those by a set of denominators the Legendre unit with its
row of `b` cut to this set** has the pull `√(count / 96) · √9312`, with `count` denominators in the
set. -/
theorem cut_pull_free (some_free : denominators.Nonempty) (here : k) :
    ⟪leftScores (allButFree (univ ×ˢ denominators : Finset Pair)), commonScores (oneUnit here
      legendreNumerator (cutDenominator denominators) legendreSums)⟫_ℝ =
        √(#denominators / 96) * √9312 := by
  have count_pos : (0 : ℝ) < #denominators := Nat.cast_pos.2 some_free.card_pos
  have total : ∑ quotient, differenceSum legendreSums quotient = 0 := by
    simp only [differenceSum_legendre, ← mul_sum, sum_legendre, mul_zero]
  have pull := sum_free_eq (univ ×ˢ denominators : Finset Pair)
    (fun pair => legendreNumerator pair.1 * cutDenominator denominators pair.2)
    (by rw [differenceSum_legendre, legendre_zero, mul_zero]) total
  have scores : commonScores (oneUnit here legendreNumerator (cutDenominator denominators)
      legendreSums) = product commonCut legendreNumerator (cutDenominator denominators)
        legendreSums := roadScores_oneUnit _ _ _ _ _
  rw [scores, inner_leftScores]
  refine pull.trans ?_
  have term (pair : Pair) (member : pair ∈ (univ ×ˢ denominators : Finset Pair)) :
      legendreNumerator pair.1 * cutDenominator denominators pair.2 *
        differenceSum legendreSums (pair.1 / (pair.2 : ZMod 97)) =
          97 / (√96 * √(#denominators) * √9312) *
            legendre (pair.1 / (pair.2 : ZMod 97)) ^ 2 := by
    have whole : legendre pair.1 = legendre (pair.1 / (pair.2 : ZMod 97)) * legendre pair.2 := by
      rw [← legendre_mul, div_mul_cancel₀ _ pair.2.ne_zero]
    have square := legendre_sq (pair.2 : ZMod 97)
    rw [ite_eq_right pair.2.ne_zero] at square
    rw [differenceSum_legendre, legendreNumerator, cutDenominator,
      ite_eq_left (mem_product.1 member).2, whole]
    linear_combination (97 / (√96 * √(#denominators) * √9312) *
      legendre (pair.1 / (pair.2 : ZMod 97)) ^ 2) * square
  rw [sum_congr rfl term, ← mul_sum, sum_free_quotient (count := #denominators)
    (fun quotient _ => count_free _ quotient) (function := fun quotient => legendre quotient ^ 2)
      (by rw [legendre_zero]; norm_num), sum_legendre_sq, Real.sqrt_div (by positivity)]
  have root : 0 < √(#denominators : ℝ) := Real.sqrt_pos.2 count_pos
  field_simp
  rw [Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
  ring

/-- **For every such memory the common road has a unit that is `√2` times as steep as the sine that
is cut to the free divisions.** All their parts have the size `1`. -/
theorem cut_legendre_steeper (wave_ne : wave ≠ 0) (some_free : denominators.Nonempty) (here : k)
    (there : l) : ⟪leftScores (allButFree (univ ×ˢ denominators : Finset Pair)), commonScores
      (oneUnit here legendreNumerator (cutDenominator denominators) legendreSums)⟫_ℝ =
    √2 * ⟪leftScores (allButFree (univ ×ˢ denominators : Finset Pair)), otherScores (oneUnit there
      (freeDivisions wave (univ ×ˢ denominators) #denominators) (cosineSummand wave)
        (sineCandidate wave))⟫_ℝ := by
  have root : √9312 = √2 * √4656 := by
    rw [← Real.sqrt_mul (by norm_num)]
    norm_num
  rw [cut_pull_free some_free, sine_pull_free wave_ne some_free.card_pos
    fun quotient _ => count_free _ quotient, root]
  ring

/-- The example of `DivisionMemory` again: the divisions by 24 of the 96 denominators are free. The
uncut Legendre unit has a quarter of its pull and the cut sine half of its own, so the sine is the
steeper of these two. The Legendre unit with a cut row has half of its pull too, and is the steepest
of the three. -/
example : ∃ denominators : Finset (ZMod 97)ˣ, #denominators = 24 ∧
    ⟪leftScores (allButFree (univ ×ˢ denominators : Finset Pair)),
      commonScores (legendreWeights (0 : Fin 2))⟫_ℝ = √9312 / 4 ∧
    ⟪leftScores (allButFree (univ ×ˢ denominators : Finset Pair)), otherScores (oneUnit (0 : Fin 2)
      (freeDivisions 4 (univ ×ˢ denominators) #denominators) (cosineSummand 4)
        (sineCandidate 4))⟫_ℝ = √4656 / 2 ∧
    ⟪leftScores (allButFree (univ ×ˢ denominators : Finset Pair)), commonScores (oneUnit
      (0 : Fin 2) legendreNumerator (cutDenominator denominators) legendreSums)⟫_ℝ = √9312 / 2 ∧
    √9312 / 4 < √4656 / 2 ∧ √4656 / 2 < √9312 / 2 := by
  obtain ⟨denominators, -, size⟩ := exists_subset_card_eq
    (show 24 ≤ #(univ : Finset (ZMod 97)ˣ) by rw [card_univ, card_units]; norm_num)
  have some_free : denominators.Nonempty := card_pos.1 (by omega)
  have half : √((24 : ℕ) / 96 : ℝ) = 1 / 2 := by
    rw [show ((24 : ℕ) / 96 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have uncut := legendre_pull_free (fun quotient _ => count_free denominators quotient) (0 : Fin 2)
  have sine := sine_pull_free (wave := 4) (by decide) some_free.card_pos
    (fun quotient _ => count_free denominators quotient) (0 : Fin 2)
  have cut := cut_pull_free some_free (0 : Fin 2)
  rw [size] at uncut
  rw [size, half] at sine cut
  have flat := sqrt_other_bounds
  have steep := sqrt_common_bounds
  norm_num at flat steep
  refine ⟨denominators, size, uncut.trans (by push_cast; ring), ?_, cut.trans (by ring),
    by linarith, by linarith⟩
  rw [size]
  exact sine.trans (by ring)

end Transformer.TwoBases.TwoRoads
