module

public import Transformer.TwoBases.TwoRoads.EqualStarts
public import Transformer.TwoBases.TwoRoads.Memory

/-!
# An even memory can cost the other road its growth, and never helps it

Source: `experiments/capri_milli_convergence/tracks/roads.md`: with the triples known by rote
exchanged for others 0 of 12 runs add by a rule, on the same triples 12 of 12 do. So in the runs the
memory helps the other road.

Here the memory has learnt the same share of what is missing at every question (`Memory`). Both
gains shrink by one factor, and with a weight decay both rims rise by it.

* `above_rim_of_even`: a start that is above a rim beside such a memory is above it without one.
* `even_memory_costs_other`: at the start `decay / 60` of both roads, from which both grow without a
  memory (`equal_start_both_grow`), a memory that leaves `4 / 5` everywhere lets the common road
  grow and the other one die. This is for every weight decay up to `90`.

That is the opposite of what the runs show, so a memory that only takes away an even share is no
model of theirs.

**What this does not say.** Both roads start on their steepest lines and the memory stands still. It
says nothing of a memory with weights of its own that shares a table with a road.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

/-- **An even memory lifts no road over its rim**: what is above the rim beside it is above the rim
without it. -/
lemma above_rim_of_even {gain decay start share : ℝ} (gain_nonneg : 0 ≤ gain)
    (start_nonneg : 0 ≤ start) (share_le : share ≤ 1)
    (above : decay < share * gain * start - start ^ 4) : decay < gain * start - start ^ 4 := by
  have := mul_le_mul_of_nonneg_right share_le (mul_nonneg gain_nonneg start_nonneg)
  linarith

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {decay : ℝ} {common : ℝ → CommonWeights k} {other : ℝ → OtherWeights l}

/-- Both lines have a rest size beside a memory that leaves `4 / 5` everywhere. -/
lemma exists_rests_even (decay_nonneg : 0 ≤ decay) (small : decay ≤ 90) :
    (∃ size, IsRestSize (4 / 5 * √9312) decay size) ∧
      ∃ size, IsRestSize (4 / 5 * √4656) decay size := by
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  constructor
  · exact exists_isRestSize (point := 2.7) (by norm_num) (by norm_num; linarith) decay_nonneg
      (by norm_num; linarith)
  · exact exists_isRestSize (point := 2.4) (by norm_num) (by norm_num; linarith) decay_nonneg
      (by norm_num; linarith)

/-- At the start `decay / 60`, beside a memory that leaves `4 / 5` everywhere, the common road is
above its rim and the other one below. -/
lemma even_rims (decay_pos : 0 < decay) (small : decay ≤ 90) :
    decay < 4 / 5 * √9312 * (decay / 60) - (decay / 60) ^ 4 ∧
      4 / 5 * √4656 * (decay / 60) < decay := by
  have fourth := fourth_power_le decay_pos (small.trans (by norm_num)) (1 / 60)
  rw [mul_one_div] at fourth
  have steep := mul_lt_mul_of_pos_right sqrt_common_bounds.1 decay_pos
  have flat := mul_lt_mul_of_pos_right sqrt_other_bounds.2 decay_pos
  norm_num at fourth steep flat ⊢
  constructor <;> linarith

/-- **An even memory can cost the other road its growth while the common one still grows.** Both
roads start at the size `decay / 60` on their steepest lines, and the memory leaves `4 / 5` of what
is missing at every question. The common road grows to a rest size on its line and the other one
dies. Without the memory both grow from there, `equal_start_both_grow`. -/
theorem even_memory_costs_other (wave_ne : wave ≠ 0) (here : k) (there : l) (decay_pos : 0 < decay)
    (small : decay ≤ 90) (flows : IsRoadsFlow (roadsLoss commonScores otherScores
      (leftScores fun _ => 4 / 5) decay) common other)
    (begins : common 0 = (decay / 60) • legendreWeights here)
    (begins' : other 0 = (decay / 60) • sineWeights wave there) :
    (∃ size : ℝ, 0 < size ∧ Tendsto common atTop (𝓝 (size • legendreWeights here))) ∧
      Tendsto other atTop (𝓝 0) := by
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests_even decay_pos.le small
  obtain ⟨above, below⟩ := even_rims decay_pos small
  have ends := ends_on_lines (line_common_even (by norm_num) here)
    (line_other_even wave_ne (by norm_num) there) wave_ne (by positivity) (by positivity) rests
    rests' (by positivity) (rests.lt_of_grows above).le (by positivity)
    (rests'.lt_of_dies (by positivity) below).le flows begins begins'
  exact ⟨⟨size, rests.1, ends.1.1 above⟩, ends.2.2 below⟩

/-- One start and one decay, `1 / 60` and `1`. Without a memory both roads grow. Beside a memory
that leaves `4 / 5` everywhere the common road still grows and the other one dies. -/
example : (∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3))
      (size size' : ℝ), IsRoadsFlow (roadsLoss commonScores otherScores missedScores 1) common
        other ∧ 0 < size ∧ 0 < size' ∧ common 0 = (1 / 60 : ℝ) • legendreWeights 0 ∧
          other 0 = (1 / 60 : ℝ) • sineWeights 4 0 ∧
            Tendsto common atTop (𝓝 (size • legendreWeights 0)) ∧
              Tendsto other atTop (𝓝 (size' • sineWeights 4 0))) ∧
    ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3)) (size : ℝ),
      IsRoadsFlow (roadsLoss commonScores otherScores (leftScores fun _ => 4 / 5) 1) common other ∧
        0 < size ∧ common 0 = (1 / 60 : ℝ) • legendreWeights 0 ∧
          other 0 = (1 / 60 : ℝ) • sineWeights 4 0 ∧
            Tendsto common atTop (𝓝 (size • legendreWeights 0)) ∧ Tendsto other atTop (𝓝 0) := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  constructor
  · obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 1) (by norm_num) (by norm_num)
    obtain ⟨above, above'⟩ := above_rims one_pos (by norm_num)
    obtain ⟨path, path', zero, zero', -, -, flows⟩ := exists_lines_flow wave_ne (0 : Fin 2)
      (0 : Fin 3) rests rests' (start := 1 / 60) (start' := 1 / 60) (by norm_num)
      (rests.lt_of_grows above).le (by norm_num) (rests'.lt_of_grows above').le
    refine ⟨_, _, size, size', networkLoss_eq (k := Fin 2) (l := Fin 3) 1 ▸ flows, rests.1,
      rests'.1, by simp only [zero], by simp only [zero'], equal_start_both_grow wave_ne 0 0 one_pos
        (by norm_num) rests rests' flows (by simp only [zero]) (by simp only [zero'])⟩
  · obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests_even (decay := 1) (by norm_num)
      (by norm_num)
    obtain ⟨above, below⟩ := even_rims one_pos (by norm_num)
    obtain ⟨path, path', zero, zero', -, -, flows⟩ := exists_flow_on_lines
      (line_common_even (by norm_num) (0 : Fin 2)) (line_other_even wave_ne (by norm_num)
        (0 : Fin 3)) wave_ne rests rests' (start := 1 / 60) (start' := 1 / 60) (by norm_num)
      (rests.lt_of_grows above).le (by norm_num) (rests'.lt_of_dies (by positivity) below).le
    obtain ⟨⟨top, positive, grows⟩, dies⟩ := even_memory_costs_other wave_ne (0 : Fin 2)
      (0 : Fin 3) one_pos (by norm_num) flows (by simp only [zero]) (by simp only [zero'])
    exact ⟨_, _, top, flows, positive, by simp only [zero], by simp only [zero'], grows, dies⟩

end Transformer.TwoBases.TwoRoads
