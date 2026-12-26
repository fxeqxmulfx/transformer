module

public import Transformer.TwoBases.TwoRoads.Race

/-!
# There is an equal start, `decay / 80`, from which only the common road grows

Source: `experiments/capri_milli_convergence/tracks/roads.md`: 30 of 32 seeds take the common road.

With a weight decay a road grows only from above its rim. The rims are near `decay / √9312` and
`decay / √4656`, so that of the other road is `√2` times as high. On the two steepest lines:

* `exists_rests`: for every decay up to `100` both roads have a rest size.
* `common_alone`: with both roads at the size `decay / 80` the common one grows and the other dies.
* `other_alone`: with the common one at `decay / 100` and the other at `decay / 50` it is the other
  way round.

Neither road does anything to the other here: each is above or below its own rim. `EqualStarts` has
equal starts from which both grow and from which both die, and how large a head start the other road
needs.

**What this does not say.** The common road stands on the line of the Legendre symbol, which does
not divide. On the line of another character its rim would be that of a wave (`CosineCharacter`). In
the runs four waves planted in the first rows give the other road to 5 of 6 seeds, against 0 of 6.
Rows planted without a table are not on these lines and are not covered.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

lemma sqrt_common_bounds : 96.49 < √9312 ∧ √9312 < 96.5 :=
  ⟨Real.lt_sqrt_of_sq_lt (by norm_num), (Real.sqrt_lt' (by norm_num)).2 (by norm_num)⟩

lemma sqrt_other_bounds : 68.23 < √4656 ∧ √4656 < 68.24 :=
  ⟨Real.lt_sqrt_of_sq_lt (by norm_num), (Real.sqrt_lt' (by norm_num)).2 (by norm_num)⟩

/-- **For every decay up to `100` both roads have a rest size** on these lines. -/
theorem exists_rests {decay : ℝ} (decay_nonneg : 0 ≤ decay) (small : decay ≤ 100) :
    (∃ size, IsRestSize √9312 decay size) ∧ ∃ size, IsRestSize √4656 decay size := by
  have common := sqrt_common_bounds
  have other := sqrt_other_bounds
  constructor
  · exact exists_isRestSize (point := 2.9) (by norm_num) (by norm_num at common ⊢; linarith)
      decay_nonneg (by norm_num at common ⊢; linarith)
  · exact exists_isRestSize (point := 2.6) (by norm_num) (by norm_num at other ⊢; linarith)
      decay_nonneg (by norm_num at other ⊢; linarith)

/-- A start below the rim is below the rest size. -/
lemma IsRestSize.lt_of_dies {gain decay start top : ℝ} (rests : IsRestSize gain decay top)
    (gain_pos : 0 < gain) (below : gain * start < decay) : start < top := by
  refine lt_of_mul_lt_mul_left (below.trans ?_) gain_pos.le
  rw [← rests.2.1]
  linarith [pow_pos rests.1 4]

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {decay commonSize otherSize : ℝ} {common : ℝ → CommonWeights k} {other : ℝ → OtherWeights l}

/-- The fourth power of a small start is small beside the decay. -/
lemma fourth_power_le (decay_pos : 0 < decay) (small : decay ≤ 100) (part : ℝ) :
    (decay * part) ^ 4 ≤ decay * (1000000 * part ^ 4) := by
  have cube := pow_le_pow_left₀ decay_pos.le small 3
  calc (decay * part) ^ 4 = decay * (decay ^ 3 * part ^ 4) := by ring
    _ ≤ decay * (100 ^ 3 * part ^ 4) := by gcongr
    _ = _ := by norm_num

/-- **From the size `decay / 80` of both roads only the common one grows.** For every weight decay
up to `100`, with both roads at this size on their steepest lines, gradient flow brings the common
road to its rest size on the line of the Legendre symbol, and the other road to `0`. -/
theorem common_alone (wave_ne : wave ≠ 0) (here : k) (there : l) (decay_pos : 0 < decay)
    (small : decay ≤ 100) (rests : IsRestSize √9312 decay commonSize)
    (flows : IsRoadsFlow (networkLoss decay) common other)
    (begins : common 0 = (decay / 80) • legendreWeights here)
    (begins' : other 0 = (decay / 80) • sineWeights wave there) :
    Tendsto common atTop (𝓝 (commonSize • legendreWeights here)) ∧
      Tendsto other atTop (𝓝 0) := by
  obtain ⟨-, otherSize, rests'⟩ := exists_rests decay_pos.le small
  have steep := sqrt_common_bounds.1
  have flat := sqrt_other_bounds.2
  have above : decay < √9312 * (decay / 80) - (decay / 80) ^ 4 := by
    have fourth := fourth_power_le decay_pos small (1 / 80)
    rw [mul_one_div] at fourth
    have := mul_lt_mul_of_pos_right steep decay_pos
    norm_num at fourth this ⊢
    linarith
  have below : √4656 * (decay / 80) < decay := by
    have := mul_lt_mul_of_pos_right flat decay_pos
    norm_num at this ⊢
    linarith
  have ends := roads_by_themselves wave_ne here there rests rests' (by positivity)
    (rests.lt_of_grows above).le (by positivity) (rests'.lt_of_dies (by positivity) below).le flows
    begins begins'
  exact ⟨ends.1.1 above, ends.2.2 below⟩

/-- **From `decay / 50` of the other road and `decay / 100` of the common one only the other
grows**, to its rest size on the line of one wave with a table of the divisions. The common one
dies. -/
theorem other_alone (wave_ne : wave ≠ 0) (here : k) (there : l) (decay_pos : 0 < decay)
    (small : decay ≤ 100) (rests' : IsRestSize √4656 decay otherSize)
    (flows : IsRoadsFlow (networkLoss decay) common other)
    (begins : common 0 = (decay / 100) • legendreWeights here)
    (begins' : other 0 = (decay / 50) • sineWeights wave there) :
    Tendsto common atTop (𝓝 0) ∧ Tendsto other atTop (𝓝 (otherSize • sineWeights wave there)) := by
  obtain ⟨⟨commonSize, rests⟩, -⟩ := exists_rests decay_pos.le small
  have steep := sqrt_other_bounds.1
  have flat := sqrt_common_bounds.2
  have above : decay < √4656 * (decay / 50) - (decay / 50) ^ 4 := by
    have fourth := fourth_power_le decay_pos small (1 / 50)
    rw [mul_one_div] at fourth
    have := mul_lt_mul_of_pos_right steep decay_pos
    norm_num at fourth this ⊢
    linarith
  have below : √9312 * (decay / 100) < decay := by
    have := mul_lt_mul_of_pos_right flat decay_pos
    norm_num at this ⊢
    linarith
  have ends := roads_by_themselves wave_ne here there rests rests' (by positivity)
    (rests.lt_of_dies (by positivity) below).le (by positivity) (rests'.lt_of_grows above).le flows
    begins begins'
  exact ⟨ends.1.2 below, ends.2.1 above⟩

/-- Such a flow, with the decay `1`: the common road grows, and the other one, no smaller at the
start, dies. -/
example : ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3)) (size : ℝ),
    IsRoadsFlow (networkLoss 1) common other ∧ 0 < size ∧ ‖common 0‖ = ‖other 0‖ ∧
      Tendsto common atTop (𝓝 (size • legendreWeights 0)) ∧ Tendsto other atTop (𝓝 0) := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 1) (by norm_num) (by norm_num)
  have common := sqrt_common_bounds
  have other := sqrt_other_bounds
  obtain ⟨path, path', begins, begins', -, -, flows⟩ := exists_lines_flow wave_ne (0 : Fin 2)
    (0 : Fin 3) rests rests' (start := 1 / 80) (start' := 1 / 80) (by norm_num)
    (rests.lt_of_grows (by norm_num at common ⊢; linarith)).le (by norm_num)
    (rests'.lt_of_dies (by positivity) (by norm_num at other ⊢; linarith)).le
  refine ⟨_, _, size, flows, rests.1, ?_, common_alone wave_ne 0 0 one_pos (by norm_num) rests flows
    (by simp only [begins]) (by simp only [begins'])⟩
  have long (weight : ℝ) (square : weight ^ 2 = 3) (nonneg : 0 ≤ weight) : weight = √3 := by
    rw [← square, Real.sqrt_sq nonneg]
  simp only [begins, begins', norm_smul,
    long _ (norm_sq_legendreWeights (0 : Fin 2)) (norm_nonneg _),
    long _ (norm_sq_sineWeights wave_ne (0 : Fin 3)) (norm_nonneg _)]

end Transformer.TwoBases.TwoRoads
