module

public import Transformer.TwoBases.TwoRoads.Bowl

/-!
# A unit at its rest size is a local minimum of the whole network

Source: `experiments/capri_milli_convergence/tracks/roads.md`: is a half-learnt state a critical
point, a saddle or a minimum? A tool of `HalfLearnt`, for a road of any cut beside any second road.

`isLocalMin_unit`: let no product of the road hold more than `gain` for its size of what is left to
learn, and let one unit hold so much, at the rest size of a positive weight decay. All other units
of the road and the whole second road are `0`. Then no small change of all weights together lowers
the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset InnerProductSpace Topology

variable {unit place first second third Other : Type*} [Fintype unit]
  [Fintype place] [Fintype first] [Fintype second] [Fintype third] [NormedAddCommGroup Other]
  {cut : place ≃ first × second × third} {rest : EuclideanSpace ℝ place} {gain decay top : ℝ}
  {two : Other → EuclideanSpace ℝ place}

/-- **The loss of the network is at least the floor of the unit at work**, and more for what is
beside it, as long as the unit is not past the size at which it would fit its line. -/
lemma roadsLoss_ge [DecidableEq unit]
    (single : ∀ one two three, ⟪rest, product cut one two three⟫_ℝ ≤
      gain * (realSize one * realSize two * realSize three))
    (cubic : ∀ other, ‖two other‖ ≤ ‖other‖ ^ 3) (weights : RoadWeights unit first second third)
    (other : Other) (here : unit) (inside : √(unitSquare weights here / 3) ^ 3 ≤ gain) :
    1 / 2 * ‖rest‖ ^ 2 + floorAt gain decay √(unitSquare weights here / 3) +
        besideSquare weights other here * (decay / 2 -
          ‖unitScores cut weights here - rest‖ * √(besideSquare weights other here)) ≤
      roadsLoss (roadScores cut) two rest decay weights other := by
  obtain ⟨beside_nonneg, beside⟩ := norm_beside_le (cut := cut) cubic weights other here
  set scores := unitScores cut weights here with scores_eq
  set more := roadScores cut weights - scores + two other with more_eq
  set size := √(unitSquare weights here / 3) with size_eq
  set side := besideSquare weights other here with side_eq
  have square : size ^ 2 = unitSquare weights here / 3 :=
    Real.sq_sqrt (div_nonneg (unitSquare_nonneg _ _) (by norm_num))
  have short : ‖scores‖ ≤ size ^ 3 := norm_unitScores_le weights here
  have held : ⟪rest, scores⟫_ℝ ≤ gain * ‖scores‖ := by
    rw [scores_eq, unitScores, norm_product]
    exact single _ _ _
  have whole : roadsLoss (roadScores cut) two rest decay weights other =
      1 / 2 * ‖scores - rest + more‖ ^ 2 + decay / 2 * (3 * size ^ 2 + side) := by
    rw [roadsLoss, side_eq, besideSquare, square, more_eq]
    congr 2
    · congr 2
      abel
    · ring
  have cross : -(‖scores - rest‖ * ‖more‖) ≤ ⟪scores - rest, more⟫_ℝ :=
    (neg_le_neg (abs_real_inner_le_norm _ _)).trans (neg_abs_le _)
  have expand := norm_add_sq_real (scores - rest) more
  have inner : ‖scores - rest‖ ^ 2 = ‖scores‖ ^ 2 - 2 * ⟪rest, scores⟫_ℝ + ‖rest‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_comm]
  have far := mul_le_mul_of_nonneg_left beside (norm_nonneg (scores - rest))
  have cube : √side ^ 3 = side * √side := by
    rw [pow_succ, Real.sq_sqrt beside_nonneg]
  rw [cube] at far
  have floor : 1 / 2 * size ^ 6 - gain * size ^ 3 ≤ 1 / 2 * ‖scores‖ ^ 2 - gain * ‖scores‖ := by
    have := mul_nonneg (sub_nonneg.2 short)
      (by linarith : 0 ≤ gain - (size ^ 3 + ‖scores‖) / 2)
    linarith
  rw [whole, floorAt]
  linarith [sq_nonneg ‖more‖]

variable {one : first → ℝ} {between : second → ℝ} {three : third → ℝ}

lemma sq_realSize_smul {index : Type*} [Fintype index] {part : index → ℝ} (one : realSize part = 1)
    (size : ℝ) : realSize (fun spot => size * part spot) ^ 2 = size ^ 2 := by
  have square := sq_realSize part
  rw [one] at square
  simp only [sq_realSize, mul_pow, ← mul_sum, ← square, one_pow, mul_one]

omit [Fintype unit] in
lemma unitSquare_smul_oneUnit [DecidableEq unit] (one_size : realSize one = 1)
    (two_size : realSize between = 1)
    (three_size : realSize three = 1) (here : unit) (size : ℝ) :
    unitSquare (size • oneUnit here one between three) here = 3 * size ^ 2 := by
  have first_part : firstPart (size • oneUnit here one between three) here =
      fun spot => size * one spot := by
    funext spot
    change size * (if here = here then one spot else 0) = _
    rw [ite_eq_left rfl]
  have second_part : secondPart (size • oneUnit here one between three) here =
      fun spot => size * between spot := by
    funext spot
    change size * (if here = here then between spot else 0) = _
    rw [ite_eq_left rfl]
  have third_part : thirdPart (size • oneUnit here one between three) here =
      fun spot => size * three spot := by
    funext spot
    change size * (if here = here then three spot else 0) = _
    rw [ite_eq_left rfl]
  rw [unitSquare, first_part, second_part, third_part, sq_realSize_smul one_size,
    sq_realSize_smul two_size, sq_realSize_smul three_size]
  ring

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

lemma continuous_besideSquare (here : unit) : Continuous
    fun place : RoadWeights unit first second third × Other =>
      besideSquare place.1 place.2 here := by
  have one : Continuous fun place : RoadWeights unit first second third × Other =>
      ‖place.1‖ ^ 2 := continuous_fst.norm.pow 2
  have two : Continuous fun place : RoadWeights unit first second third × Other =>
      unitSquare place.1 here := (continuous_unitSquare here).comp continuous_fst
  have three : Continuous fun place : RoadWeights unit first second third × Other =>
      ‖place.2‖ ^ 2 := continuous_snd.norm.pow 2
  unfold besideSquare
  exact (one.fun_sub two).fun_add three

lemma continuous_meanSize (here : unit) : Continuous
    fun place : RoadWeights unit first second third × Other => √(unitSquare place.1 here / 3) := by
  have one : Continuous fun place : RoadWeights unit first second third × Other =>
      unitSquare place.1 here := (continuous_unitSquare here).comp continuous_fst
  exact (one.div_const 3).sqrt

lemma continuous_far (cut : place ≃ first × second × third) (rest : EuclideanSpace ℝ place)
    (here : unit) : Continuous fun place : RoadWeights unit first second third × Other =>
      ‖unitScores cut place.1 here - rest‖ := by
  have one : Continuous fun place : RoadWeights unit first second third × Other =>
      unitScores cut place.1 here := (continuous_unitScores cut here).comp continuous_fst
  exact (one.sub continuous_const).norm

/-- The loss with one unit at work. -/
lemma roadsLoss_unit [DecidableEq unit] (holds : ⟪rest, product cut one between three⟫_ℝ = gain)
    (one_size : realSize one = 1) (two_size : realSize between = 1)
    (three_size : realSize three = 1) (here : unit) (cubic : ∀ other, ‖two other‖ ≤ ‖other‖ ^ 3) :
    roadsLoss (roadScores cut) two rest decay (top • oneUnit here one between three) 0 =
      1 / 2 * ‖rest‖ ^ 2 + floorAt gain decay top := by
  have nothing : two 0 = 0 := norm_le_zero_iff.1 ((cubic 0).trans (by simp))
  have size : ‖product cut one between three‖ = 1 := by
    rw [norm_product, one_size, two_size, three_size]
    norm_num
  have long : ‖oneUnit here one between three‖ ^ 2 = 3 := by
    rw [norm_sq_oneUnit, one_size, two_size, three_size]
    norm_num
  rw [roadsLoss, nothing, add_zero, roadScores_smul, roadScores_oneUnit,
    norm_sub_sq_real, real_inner_smul_left, real_inner_comm, holds, norm_smul, norm_smul, mul_pow,
    mul_pow, size, long, norm_zero, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs, floorAt]
  ring

/-- **A unit at its rest size is a local minimum of the whole network**, with a positive weight
decay. The unit holds as much of what is left to learn as a product of its size can. All the other
units of the road and the whole second road, whose scores are at most the third power of its size,
are `0`. -/
theorem isLocalMin_unit [DecidableEq unit]
    (single : ∀ one two three, ⟪rest, product cut one two three⟫_ℝ ≤
      gain * (realSize one * realSize two * realSize three))
    (holds : ⟪rest, product cut one between three⟫_ℝ = gain) (one_size : realSize one = 1)
    (two_size : realSize between = 1) (three_size : realSize three = 1) (here : unit)
    (rests : IsRestSize gain decay top) (decay_pos : 0 < decay)
    (cubic : ∀ other, ‖two other‖ ≤ ‖other‖ ^ 3) :
    IsLocalMin (fun place : RoadWeights unit first second third × Other =>
      roadsLoss (roadScores cut) two rest decay place.1 place.2)
        (top • oneUnit here one between three, 0) := by
  have nonneg (place : RoadWeights unit first second third × Other) :
      0 ≤ besideSquare place.1 place.2 here :=
    (norm_beside_le (cut := cut) cubic place.1 place.2 here).1
  have floor (place : RoadWeights unit first second third × Other)
      (inside : √(unitSquare place.1 here / 3) ^ 3 ≤ gain) :
      1 / 2 * ‖rest‖ ^ 2 + floorAt gain decay √(unitSquare place.1 here / 3) +
        besideSquare place.1 place.2 here * (decay / 2 -
          ‖unitScores cut place.1 here - rest‖ * √(besideSquare place.1 place.2 here)) ≤
      roadsLoss (roadScores cut) two rest decay place.1 place.2 :=
    roadsLoss_ge single cubic place.1 place.2 here inside
  have size : √(unitSquare (top • oneUnit here one between three) here / 3) = top := by
    rw [unitSquare_smul_oneUnit one_size two_size three_size,
      mul_div_cancel_left₀ _ (by norm_num), Real.sqrt_sq rests.1.le]
  have none : besideSquare (top • oneUnit here one between three) (0 : Other) here = 0 := by
    rw [besideSquare, unitSquare_smul_oneUnit one_size two_size three_size, norm_smul,
      mul_pow, norm_sq_oneUnit, one_size, two_size, three_size, norm_zero, Real.norm_eq_abs, sq_abs]
    ring
  exact isLocalMin_of_floor rests decay_pos (continuous_meanSize here)
    (continuous_far cut rest here) (continuous_besideSquare here) size none nonneg
    (fun _ => norm_nonneg _) floor (roadsLoss_unit holds one_size two_size three_size here cubic)

end Transformer.TwoBases.TwoRoads
