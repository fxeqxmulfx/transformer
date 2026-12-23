module

public import Transformer.CapriMilli.V3.Training
public import Transformer.Grokking.Protocol.AdamConvergence.RegionRoom

/-!
# Capri-Milli v3: the room that a wall without holes leaves

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the angles of
LeRoPE; `experiments/capri_milli_v2/capri_milli_v2.cu`, `Layout`, which v3 shares, for the offsets,
which are not decayed. The theorems are not in the source.

`RightAnswers` promises right answers without a second case when the energy has a wall without
holes: on the whole frontier of a region, or, for the whole table, wherever an offset or a gain is
`bound`. Such a wall leaves little room. The offset of a band can go down as far as one likes, the
penalties do not see it, and all it does is turn this band less. So a wall without holes is above
any point of its region by at most what turning one band less adds to the mean loss
(`barrier_sub_energy_le_offset`, `barrier_sub_energy_le_offset_bound`), and this holds for every
band.

The last band of the trained shape turns by less than `1 / 2500` radian at the three positions of
the task when its offset is at most `0` (`turnAngle_last_band_lt`), as it is at the initial points
that `RightAnswers` asks for. So the wall can be above such a point only by what turning the last
band less than that adds to the mean loss, and where this adds nothing there is no such wall.

No theorem here bounds this. `experiments/capri_milli_conditions` measures it in FP64 on three
trained networks, with this offset put to `0` and then lowered to `-50`: the mean loss over all
triples changes by `1.8 · 10⁻¹²`, `2.1 · 10⁻¹⁰` and `-2.4 · 10⁻¹²`, from `7.4 · 10⁻⁶`, `4.2 · 10⁻⁵`
and `1.9 · 10⁻⁵`. Their other offsets and gains are trained, so they are not initial points.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {activationBound eps decay : ℝ}

/-- **A wall on the whole frontier is no higher above the region than one offset can raise the
loss.** Let the energy be at least `barrier` on the whole frontier of a compact region. Then for
each point of the region and each band some offset of this band alone, at most the point's own,
raises the mean loss by at least `barrier` minus the energy of the point. -/
theorem barrier_sub_energy_le_offset {seen : Finset Question}
    {region : Set (EuclideanSpace ℝ (Coordinate (divisionShape shape)))}
    (compact : IsCompact region) {barrier : ℝ}
    (wall : ∀ point ∈ frontier region,
      barrier ≤ energy (meanLoss activationBound seen) decays eps decay point)
    {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))} (member : witness ∈ region)
    (band : Band (divisionShape shape).toShape) :
    ∃ offset ≤ witness (.offset band),
      barrier - energy (meanLoss activationBound seen) decays eps decay witness ≤
        meanLoss activationBound seen (withCoordinate witness (.offset band) offset) -
          meanLoss activationBound seen witness :=
  barrier_sub_energy_le compact wall member (coordinate := .offset band) Bool.false_ne_true

/-- **The same for the faces of the whole table.** Let the energy be at least `barrier` at every
point of the decay box where an offset or a gain is `bound` in absolute value and the others are at
most `bound`, as `exists_starts_endsRight_or_escapesRight_of_energy_lt` needs with
`barrier = log 2 / 903264` to exclude an escape. Then for a point of the box whose offsets and gains
are at most `bound`, the offset `-bound` of any one band alone raises the mean loss by at least
`barrier` minus the energy of the point. -/
theorem barrier_sub_energy_le_offset_bound {seen : Finset Question} {barrier bound : ℝ}
    (bound_nonneg : 0 ≤ bound)
    (faces : ∀ point : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
      (∀ i, decays i → decay * |point i| < 1) → (∀ i, ¬ decays i → |point i| ≤ bound) →
        (∃ i, ¬ decays i ∧ |point i| = bound) →
          barrier ≤ energy (meanLoss activationBound seen) decays eps decay point)
    {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (inside : ∀ i, decays i → decay * |witness i| < 1)
    (free_le : ∀ i, ¬ decays i → |witness i| ≤ bound)
    (band : Band (divisionShape shape).toShape) :
    barrier - energy (meanLoss activationBound seen) decays eps decay witness ≤
      meanLoss activationBound seen (withCoordinate witness (.offset band) (-bound)) -
        meanLoss activationBound seen witness := by
  have free : ¬ decays (Coordinate.offset band : Coordinate (divisionShape shape)) :=
    Bool.false_ne_true
  have size : |(-bound : ℝ)| = bound := by rw [abs_neg, abs_of_nonneg bound_nonneg]
  rw [← energy_withCoordinate (eps := eps) (decay := decay) free]
  refine sub_le_sub_right (faces _ (fun other decayed => ?_) (fun other free_other => ?_)
    ⟨_, free, by rw [withCoordinate_same, size]⟩) _
  · rw [withCoordinate_of_ne _ fun same => free (by rwa [same] at decayed)]
    exact inside other decayed
  · by_cases same : other = .offset band
    · rw [same, withCoordinate_same, size]
    · rw [withCoordinate_of_ne _ same]
      exact free_le other free_other

/-- **The last band turns by less than `1 / 2500` radian** at the three positions of the task, in
the trained shape and with an offset of at most `0`. The angle is
`position · 10000 ^ (-30 / 32) · exp offset`, at most `3.6 · 10⁻⁴`. -/
theorem turnAngle_last_band_lt {weights : Weights trainedShape} {position : ℕ}
    (position_le : position ≤ 2) (offset_nonpos : weights (.offset (15 : Fin 16)) ≤ 0) :
    0 ≤ turnAngle weights position (15 : Fin 16) ∧
      turnAngle weights position (15 : Fin 16) < 1 / 2500 := by
  have frequency : (10000 : ℝ) ^ (-2 * (((15 : Fin 16) : ℕ) : ℝ) / (trainedShape.headWidth : ℕ)) <
      1 / 5000 := by
    have exponent : -2 * (((15 : Fin 16) : ℕ) : ℝ) / (trainedShape.headWidth : ℕ) = -(15 / 16) := by
      change -2 * ((15 : ℕ) : ℝ) / ((32 : ℕ) : ℝ) = _
      norm_num
    rw [exponent]
    refine lt_of_pow_lt_pow_left₀ 16 (by norm_num) ?_
    rw [← Real.rpow_mul_natCast (by norm_num),
      show -(15 / 16 : ℝ) * (16 : ℕ) = (-15 : ℤ) by norm_num, Real.rpow_intCast]
    norm_num
  have turn_le : (position : ℝ) ≤ 2 := by exact_mod_cast position_le
  have shrinks : Real.exp (weights (.offset (15 : Fin 16))) ≤ 1 :=
    Real.exp_le_one_iff.2 offset_nonpos
  refine ⟨by unfold turnAngle; positivity, ?_⟩
  calc turnAngle weights position (15 : Fin 16)
      ≤ position * (10000 : ℝ) ^ (-2 * (((15 : Fin 16) : ℕ) : ℝ) / (trainedShape.headWidth : ℕ)) :=
        mul_le_of_le_one_right (by positivity) shrinks
    _ ≤ 2 * (10000 : ℝ) ^ (-2 * (((15 : Fin 16) : ℕ) : ℝ) / (trainedShape.headWidth : ℕ)) := by
        gcongr
    _ < 1 / 2500 := by linarith

/-! The witnesses. A wall of the height `0` is on the frontier of every compact region of the decay
box, as the energy is not negative there; the region here is the ball of radius `1` at decay
`1 / 100`. -/

/-- In the open box of the decay the energy of a mean loss is not negative. -/
theorem energy_meanLoss_nonneg {seen : Finset Question} (eps_nonneg : 0 ≤ eps)
    (decay_pos : 0 < decay) {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (inside : ∀ i, decays i → decay * |point i| < 1) :
    0 ≤ energy (meanLoss activationBound seen) decays eps decay point := by
  have nonneg : 0 ≤ meanLoss activationBound seen point :=
    Landscape.Neural.meanCrossEntropy_nonneg _ _ _
  exact nonneg.trans (loss_le_energy eps_nonneg decay_pos inside)

example (band : Band trainedShape.toShape) :=
  barrier_sub_energy_le_offset (shape := trainedShape) (activationBound := 6) (eps := 1 / 10 ^ 8)
    (decay := 1 / 100) (seen := Finset.univ) (barrier := 0) (witness := 0)
    (isCompact_closedBall 0 1) (fun point on_frontier => energy_meanLoss_nonneg (by norm_num)
      (by norm_num) fun coordinate _ => by
        have small := (PiLp.norm_apply_le point coordinate).trans (mem_closedBall_zero_iff.1
          (Metric.isClosed_closedBall.frontier_subset on_frontier))
        rw [Real.norm_eq_abs] at small
        linarith) (Metric.mem_closedBall_self zero_le_one) band

example (band : Band trainedShape.toShape) :=
  barrier_sub_energy_le_offset_bound (shape := trainedShape) (activationBound := 6)
    (eps := 1 / 10 ^ 8) (decay := 1 / 100) (seen := Finset.univ) (barrier := 0) (bound := 2)
    (witness := 0) (by norm_num) (fun _ inside _ _ => energy_meanLoss_nonneg (by norm_num)
      (by norm_num) inside) (by simp) (by simp) band

example := turnAngle_last_band_lt (weights := 0) (position := 2) le_rfl le_rfl

end Transformer.CapriMilli.V3
