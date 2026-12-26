module

public import Transformer.TwoBases.TwoRoads.RaceStarts

/-!
# Equal starts from which both roads grow and both die, and the head start the other road needs

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the two roads out of the standstill.
The common road starts on the line of the Legendre symbol and the other on that of a sine, as in
`Race`. For every weight decay up to `100`:

* `equal_start_both_grow`: from the size `decay / 60` of both roads both grow.
* `equal_start_both_die`: from the size `decay / 100` of both roads both die.

`RaceStarts` has `decay / 80` between them, from which only the common road grows. So an equal start
does not decide for the common road by itself.

* `head_start_ge`: if the common road dies and the other one grows, then the other one has started
  at nearly `√2` times the size of the common one at least. That is needed and not enough: by
  `roads_by_themselves` two starts with one factor between them can both be below the rims, or both
  above.

**What this does not say.** All of this is on the two lines. A start in which only the rows of a
wave are planted, without a table of the divisions, is not on them.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {decay commonSize otherSize start start' : ℝ} {common : ℝ → CommonWeights k}
  {other : ℝ → OtherWeights l}

/-- A start at `decay / 60` is above both rims. -/
lemma above_rims (decay_pos : 0 < decay) (small : decay ≤ 100) :
    decay < √9312 * (decay / 60) - (decay / 60) ^ 4 ∧
      decay < √4656 * (decay / 60) - (decay / 60) ^ 4 := by
  have fourth := fourth_power_le decay_pos small (1 / 60)
  rw [mul_one_div] at fourth
  have steep := mul_lt_mul_of_pos_right sqrt_common_bounds.1 decay_pos
  have flat := mul_lt_mul_of_pos_right sqrt_other_bounds.1 decay_pos
  norm_num at fourth steep flat ⊢
  constructor <;> linarith

/-- **From the size `decay / 60` of both roads both grow** to their rest sizes. -/
theorem equal_start_both_grow (wave_ne : wave ≠ 0) (here : k) (there : l) (decay_pos : 0 < decay)
    (small : decay ≤ 100) (rests : IsRestSize √9312 decay commonSize)
    (rests' : IsRestSize √4656 decay otherSize)
    (flows : IsRoadsFlow (networkLoss decay) common other)
    (begins : common 0 = (decay / 60) • legendreWeights here)
    (begins' : other 0 = (decay / 60) • sineWeights wave there) :
    Tendsto common atTop (𝓝 (commonSize • legendreWeights here)) ∧
      Tendsto other atTop (𝓝 (otherSize • sineWeights wave there)) := by
  obtain ⟨above, above'⟩ := above_rims decay_pos small
  have ends := roads_by_themselves wave_ne here there rests rests' (by positivity)
    (rests.lt_of_grows above).le (by positivity) (rests'.lt_of_grows above').le flows begins begins'
  exact ⟨ends.1.1 above, ends.2.1 above'⟩

/-- **From the size `decay / 100` of both roads both die.** -/
theorem equal_start_both_die (wave_ne : wave ≠ 0) (here : k) (there : l) (decay_pos : 0 < decay)
    (small : decay ≤ 100) (flows : IsRoadsFlow (networkLoss decay) common other)
    (begins : common 0 = (decay / 100) • legendreWeights here)
    (begins' : other 0 = (decay / 100) • sineWeights wave there) :
    Tendsto common atTop (𝓝 0) ∧ Tendsto other atTop (𝓝 0) := by
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests decay_pos.le small
  have steep := mul_lt_mul_of_pos_right sqrt_common_bounds.2 decay_pos
  have flat := mul_lt_mul_of_pos_right sqrt_other_bounds.2 decay_pos
  have below : √9312 * (decay / 100) < decay := by linarith
  have below' : √4656 * (decay / 100) < decay := by linarith
  have ends := roads_by_themselves wave_ne here there rests rests' (by positivity)
    (rests.lt_of_dies (by positivity) below).le (by positivity)
    (rests'.lt_of_dies (by positivity) below').le flows begins begins'
  exact ⟨ends.1.2 below, ends.2.2 below'⟩

/-- **The head start that the other road needs**, on these two lines: if the common road dies and
the other one grows, the other has started at `√2` times the size of the common one at least, less
`start ^ 4 / √4656`, which is small for a small start. -/
theorem head_start_ge (wave_ne : wave ≠ 0) (here : k) (there : l)
    (rests : IsRestSize √9312 decay commonSize) (rests' : IsRestSize √4656 decay otherSize)
    (start_pos : 0 < start) (start_le : start ≤ commonSize) (start_pos' : 0 < start')
    (start_le' : start' ≤ otherSize) (flows : IsRoadsFlow (networkLoss decay) common other)
    (begins : common 0 = start • legendreWeights here)
    (begins' : other 0 = start' • sineWeights wave there) (dies : Tendsto common atTop (𝓝 0))
    (grows : Tendsto other atTop (𝓝 (otherSize • sineWeights wave there))) :
    √2 * start - start ^ 4 / √4656 ≤ start' := by
  have ends := roads_by_themselves wave_ne here there rests rests' start_pos start_le start_pos'
    start_le' flows begins begins'
  have long : (legendreWeights here : CommonWeights k) ≠ 0 := fun zero => by
    simpa [zero] using norm_sq_legendreWeights here
  have long' : (sineWeights wave there : OtherWeights l) ≠ 0 := fun zero => by
    simpa [zero] using norm_sq_sineWeights wave_ne there
  have low : √9312 * start - start ^ 4 ≤ decay := by
    by_contra above
    exact smul_ne_zero rests.1.ne' long
      (tendsto_nhds_unique (ends.1.1 (not_le.1 above)) dies)
  have high : decay ≤ √4656 * start' := by
    by_contra below
    exact smul_ne_zero rests'.1.ne' long'
      (tendsto_nhds_unique grows (ends.2.2 (not_le.1 below)))
  have root : √9312 = √4656 * √2 := by
    rw [← Real.sqrt_mul (by norm_num)]
    norm_num
  have positive : 0 < √4656 := by positivity
  refine le_of_mul_le_mul_left ?_ positive
  rw [mul_sub, mul_div_cancel₀ _ positive.ne', ← mul_assoc, ← root]
  exact low.trans high

/-- A flow of which `head_start_ge` speaks, at the decay `1`: from `1 / 100` the common road dies
and from `1 / 50` the other one grows. -/
example : ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3)),
    IsRoadsFlow (networkLoss 1) common other ∧ common 0 = (1 / 100 : ℝ) • legendreWeights 0 ∧
      other 0 = (1 / 50 : ℝ) • sineWeights 4 0 ∧
        √2 * (1 / 100) - (1 / 100) ^ 4 / √4656 ≤ (1 / 50 : ℝ) := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 1) (by norm_num) (by norm_num)
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  have start_le := (rests.lt_of_dies (start := 1 / 100) (by positivity) (by linarith)).le
  have start_le' := (rests'.lt_of_grows (start := 1 / 50) (by linarith)).le
  obtain ⟨path, path', zero, zero', -, -, flows⟩ := exists_lines_flow wave_ne (0 : Fin 2)
    (0 : Fin 3) rests rests' (start := 1 / 100) (start' := 1 / 50) (by norm_num) start_le
    (by norm_num) start_le'
  have ends := other_alone wave_ne 0 0 one_pos (by norm_num) rests' flows (by simp only [zero])
    (by simp only [zero'])
  exact ⟨_, _, flows, by simp only [zero], by simp only [zero'], head_start_ge wave_ne 0 0 rests
    rests' (by norm_num) start_le (by norm_num) start_le' flows (by simp only [zero])
      (by simp only [zero']) ends.1 ends.2⟩

/-- Two equal starts at the decay `1`: both roads grow from `1 / 60`, both die from `1 / 100`. The
start `1 / 80`, from which only the common road grows, is in `RaceStarts`. -/
example : (∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3))
      (size size' : ℝ), IsRoadsFlow (networkLoss 1) common other ∧ 0 < size ∧ 0 < size' ∧
        common 0 = (1 / 60 : ℝ) • legendreWeights 0 ∧ other 0 = (1 / 60 : ℝ) • sineWeights 4 0 ∧
          Tendsto common atTop (𝓝 (size • legendreWeights 0)) ∧
            Tendsto other atTop (𝓝 (size' • sineWeights 4 0))) ∧
    ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3)),
      IsRoadsFlow (networkLoss 1) common other ∧ common 0 = (1 / 100 : ℝ) • legendreWeights 0 ∧
        other 0 = (1 / 100 : ℝ) • sineWeights 4 0 ∧ Tendsto common atTop (𝓝 0) ∧
          Tendsto other atTop (𝓝 0) := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 1) (by norm_num) (by norm_num)
  obtain ⟨above, above'⟩ := above_rims one_pos (by norm_num)
  have steep := sqrt_common_bounds.2
  have flat := sqrt_other_bounds.2
  norm_num at steep flat
  constructor
  · obtain ⟨path, path', zero, zero', -, -, flows⟩ := exists_lines_flow wave_ne (0 : Fin 2)
      (0 : Fin 3) rests rests' (start := 1 / 60) (start' := 1 / 60) (by norm_num)
      (rests.lt_of_grows above).le (by norm_num) (rests'.lt_of_grows above').le
    exact ⟨_, _, size, size', flows, rests.1, rests'.1, by simp only [zero], by simp only [zero'],
      equal_start_both_grow wave_ne 0 0 one_pos (by norm_num) rests rests' flows
        (by simp only [zero]) (by simp only [zero'])⟩
  · obtain ⟨path, path', zero, zero', -, -, flows⟩ := exists_lines_flow wave_ne (0 : Fin 2)
      (0 : Fin 3) rests rests' (start := 1 / 100) (start' := 1 / 100) (by norm_num)
      (rests.lt_of_dies (by positivity) (by linarith)).le (by norm_num)
      (rests'.lt_of_dies (by positivity) (by linarith)).le
    exact ⟨_, _, flows, by simp only [zero], by simp only [zero'],
      equal_start_both_die wave_ne 0 0 one_pos (by norm_num) flows (by simp only [zero])
        (by simp only [zero'])⟩

end Transformer.TwoBases.TwoRoads
