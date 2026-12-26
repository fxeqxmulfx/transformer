module

public import Transformer.TwoBases.TwoRoads.OneUnit
public import Transformer.TwoBases.TwoRoads.Size

/-!
# The bottom of the bowl in which a grown unit rests

Source: `experiments/capri_milli_convergence/tracks/roads.md`: is a half-learnt state a critical
point, a saddle or a minimum? A tool of `HalfLearnt`, for a road of any cut beside any second road.

`UnitBowl` puts two facts together that are proved here.

* `bowl_floor`: a unit alone, for a mean size of its parts, takes no more off the loss than
  `floorAt` says, and near the rest size this is least there.
* `norm_beside_le`: everything beside the unit at work, the other units of its road and the whole
  second road, moves the scores by at most the third power of its size, for it is made of products
  of three small parts. The weight decay on it is a second power, so near `0` the decay wins.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset InnerProductSpace Topology
open Transformer.TwoBases.Standstill (mul_three_le partMean)

/-- What one unit of the mean size `size` takes off the loss at most, with its weight decay. -/
noncomputable def floorAt (gain decay size : ℝ) : ℝ :=
  1 / 2 * size ^ 6 - gain * size ^ 3 + 3 / 2 * decay * size ^ 2

/-- **Near the rest size no other size is lower.** -/
lemma bowl_floor {gain decay top : ℝ} (rests : IsRestSize gain decay top) :
    ∀ᶠ size in 𝓝 top, floorAt gain decay top ≤ floorAt gain decay size := by
  have steady : ContinuousAt (fun size : ℝ => 1 / 2 * (size + top) ^ 2 *
      (size ^ 2 + 2 * top ^ 2) - gain * (size + top / 2)) top := by fun_prop
  have positive : 0 < 1 / 2 * (top + top) ^ 2 * (top ^ 2 + 2 * top ^ 2) -
      gain * (top + top / 2) := by
    have := mul_pos rests.1 (sub_pos.2 rests.2.2)
    nlinarith
  filter_upwards [steady.eventually (lt_mem_nhds positive)] with size above
  have := mul_nonneg (sq_nonneg (size - top)) above.le
  rw [floorAt, floorAt, ← rests.2.1]
  linarith

/-- **From a floor to a local minimum.** Let a loss be at least the floor of a size that is at its
rest size somewhere, plus a square times half the decay less something that is `0` there. Then it
has a local minimum there. -/
lemma isLocalMin_of_floor {Space : Type*} [TopologicalSpace Space]
    {loss size far square : Space → ℝ} {point : Space} {gain decay top base : ℝ}
    (rests : IsRestSize gain decay top) (decay_pos : 0 < decay) (size_steady : Continuous size)
    (far_steady : Continuous far) (square_steady : Continuous square) (size_eq : size point = top)
    (square_eq : square point = 0)
    (square_nonneg : ∀ place, 0 ≤ square place) (far_nonneg : ∀ place, 0 ≤ far place)
    (above : ∀ place, size place ^ 3 ≤ gain → base + floorAt gain decay (size place) +
      square place * (decay / 2 - far place * √(square place)) ≤ loss place)
    (value : loss point = base + floorAt gain decay top) : IsLocalMin loss point := by
  have room : top ^ 3 < gain := by
    have product := rests.2.1.symm ▸ decay_pos
    linarith [(mul_pos_iff_of_pos_left rests.1).1 product]
  have near := size_steady.tendsto point
  have near_side := square_steady.sqrt.tendsto point
  rw [size_eq] at near
  simp only [square_eq, Real.sqrt_zero] at near_side
  have bound_pos : 0 < far point + 1 := by linarith [far_nonneg point]
  filter_upwards [(near.pow 3).eventually (gt_mem_nhds room), near.eventually (bowl_floor rests),
    (far_steady.tendsto point).eventually (gt_mem_nhds (lt_add_one _)),
    near_side.eventually (gt_mem_nhds (div_pos decay_pos (mul_pos two_pos bound_pos)))]
    with place inside floor close small
  refine value.le.trans (le_trans ?_ (above place inside.le))
  have product := mul_le_mul close.le small.le (Real.sqrt_nonneg _) bound_pos.le
  have half : (far point + 1) * (decay / (2 * (far point + 1))) = decay / 2 := by
    field_simp
  have more := mul_nonneg (square_nonneg place) (sub_nonneg.2 (product.trans half.le))
  linarith

variable {unit place first second third Other : Type*} [Fintype place]
  [Fintype first] [Fintype second] [Fintype third] [NormedAddCommGroup Other]
  {cut : place ≃ first × second × third}

/-- The square of the size of one unit. -/
noncomputable def unitSquare (weights : RoadWeights unit first second third) (here : unit) : ℝ :=
  realSize (firstPart weights here) ^ 2 + realSize (secondPart weights here) ^ 2 +
    realSize (thirdPart weights here) ^ 2

/-- The scores of one unit. -/
def unitScores (cut : place ≃ first × second × third)
    (weights : RoadWeights unit first second third) (here : unit) : EuclideanSpace ℝ place :=
  product cut (firstPart weights here) (secondPart weights here) (thirdPart weights here)

lemma unitSquare_nonneg (weights : RoadWeights unit first second third) (here : unit) :
    0 ≤ unitSquare weights here := by
  unfold unitSquare
  positivity

lemma norm_unitScores_le (weights : RoadWeights unit first second third) (here : unit) :
    ‖unitScores cut weights here‖ ≤ √(unitSquare weights here / 3) ^ 3 := by
  rw [unitScores, norm_product]
  exact mul_three_le (realSize_nonneg _) (realSize_nonneg _) (realSize_nonneg _)

variable [Fintype unit]

/-- The square of all weights but those of the unit at work. -/
noncomputable def besideSquare (weights : RoadWeights unit first second third) (other : Other)
    (here : unit) : ℝ := ‖weights‖ ^ 2 - unitSquare weights here + ‖other‖ ^ 2

/-- **All that is beside the unit at work moves the scores by a third power of its size.** -/
lemma norm_beside_le [DecidableEq unit] {two : Other → EuclideanSpace ℝ place}
    (cubic : ∀ other, ‖two other‖ ≤ ‖other‖ ^ 3)
    (weights : RoadWeights unit first second third) (other : Other) (here : unit) :
    0 ≤ besideSquare weights other here ∧
      ‖roadScores cut weights - unitScores cut weights here + two other‖ ≤
        √(besideSquare weights other here) ^ 3 := by
  have split : besideSquare weights other here =
      ∑ which ∈ univ.erase here, unitSquare weights which + ‖other‖ ^ 2 := by
    rw [besideSquare, norm_sq_weights, ← add_sum_erase univ _ (mem_univ here)]
    simp only [unitSquare]
    ring
  have rest_nonneg : 0 ≤ ∑ which ∈ univ.erase here, unitSquare weights which :=
    sum_nonneg fun which _ => unitSquare_nonneg weights which
  have nonneg : 0 ≤ besideSquare weights other here := by
    rw [split]
    positivity
  refine ⟨nonneg, ?_⟩
  have scores : roadScores cut weights - unitScores cut weights here =
      ∑ which ∈ univ.erase here, unitScores cut weights which := by
    rw [roadScores_eq_sum, ← add_sum_erase univ _ (mem_univ here)]
    simp only [unitScores]
    abel
  set whole := √(besideSquare weights other here)
  have cube {square size : ℝ} (size_nonneg : 0 ≤ size) (same : size ^ 2 = square)
      (below : square ≤ besideSquare weights other here) : size ^ 3 ≤ square * whole := by
    rw [pow_succ, same]
    refine mul_le_mul_of_nonneg_left (Real.le_sqrt_of_sq_le (same ▸ below)) (same ▸ sq_nonneg _)
  have single (which : unit) (member : which ∈ univ.erase here) :
      ‖unitScores cut weights which‖ ≤ unitSquare weights which * whole := by
    have square_nonneg := unitSquare_nonneg weights which
    refine (norm_unitScores_le weights which).trans ((pow_le_pow_left₀ (Real.sqrt_nonneg _)
      (Real.sqrt_le_sqrt (by linarith)) 3).trans (cube (Real.sqrt_nonneg _)
        (Real.sq_sqrt square_nonneg) ?_))
    rw [split]
    have := single_le_sum (fun which _ => unitSquare_nonneg weights which) member
    linarith [sq_nonneg ‖other‖]
  have last := (cubic other).trans (cube (norm_nonneg _) rfl (by rw [split]; linarith))
  calc _ ≤ ∑ which ∈ univ.erase here, unitSquare weights which * whole + ‖other‖ ^ 2 * whole := by
        rw [scores]
        exact (norm_add_le _ _).trans
          (add_le_add ((norm_sum_le _ _).trans (sum_le_sum single)) last)
    _ = besideSquare weights other here * whole := by rw [← sum_mul, ← add_mul, split]
    _ = whole ^ 3 := by
        rw [pow_succ, Real.sq_sqrt nonneg]

lemma continuous_weight {index : Type*} [Fintype index] (here : index) :
    Continuous fun weights : EuclideanSpace ℝ index => weights here :=
  (contDiff_euclidean.1 (contDiff_id (𝕜 := ℝ) (n := 0)) here).continuous

lemma continuous_unitSquare (here : unit) :
    Continuous fun weights : RoadWeights unit first second third => unitSquare weights here := by
  have read (spot : unit × (first ⊕ second ⊕ third)) :
      Continuous fun weights : RoadWeights unit first second third => weights spot ^ 2 :=
    (continuous_weight spot).pow 2
  simp only [unitSquare, sq_realSize]
  have one : Continuous fun weights : RoadWeights unit first second third =>
      ∑ spot, firstPart weights here spot ^ 2 := continuous_finsetSum _ fun _ _ => read _
  have two : Continuous fun weights : RoadWeights unit first second third =>
      ∑ spot, secondPart weights here spot ^ 2 := continuous_finsetSum _ fun _ _ => read _
  have three : Continuous fun weights : RoadWeights unit first second third =>
      ∑ spot, thirdPart weights here spot ^ 2 := continuous_finsetSum _ fun _ _ => read _
  exact (one.fun_add two).fun_add three

lemma continuous_unitScores (cut : place ≃ first × second × third) (here : unit) :
    Continuous fun weights : RoadWeights unit first second third =>
      unitScores cut weights here := by
  have read (spot : unit × (first ⊕ second ⊕ third)) :
      Continuous fun weights : RoadWeights unit first second third => weights spot :=
    continuous_weight spot
  exact (contDiff_euclidean.2 fun spot => contDiff_zero.2
    (((read _).mul (read _)).mul (read _)) : ContDiff ℝ 0 _).continuous

end Transformer.TwoBases.TwoRoads
