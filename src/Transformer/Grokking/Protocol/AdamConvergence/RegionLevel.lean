module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionStays

/-!
# The weights below a level of the energy are a walled region

Source: `review/flat_spectrum.md`, items WD13 and WD17, for the penalty
`h(t) = -|t| - log(1 - decay · |t|) / decay` and the energy `loss + ε Σ h`. The penalty grows
without bound towards the border `decay · |t| = 1` of the box: `h(t) ≤ height` gives
`decay · |t| ≤ 1 - exp(-(decay · height + 1))` (`decay_mul_abs_le_of_adamPenalty_le`). So for a loss
that is bounded below, the points of the box with an energy of at most `barrier` have their
decayed coordinates in a smaller closed box.

`levelRegion` is the set of these points whose undecayed coordinates are at most `bound`. It is
compact (`isCompact_levelRegion`), and on its frontier the energy is at least `barrier` or an
undecayed coordinate has reached `bound` (`mem_frontier_levelRegion`). If the energy is at least
`barrier` wherever an undecayed coordinate reaches `bound`, the energy on the whole frontier is at
least `barrier` (`le_energy_of_mem_frontier_levelRegion`): the set is a region as
`partialAdamW_converges_in_region` asks for. When every coordinate is decayed the hypothesis on
`bound` is void, and every level of the energy gives such a region.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology
open Transformer.Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_lower)

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {decays : ι → Bool}
  {eps decay bound barrier floor : ℝ}

/-- **A bounded penalty keeps the coordinate away from the border of the box.** -/
theorem decay_mul_abs_le_of_adamPenalty_le (decay_pos : 0 < decay) {entry height : ℝ}
    (inside : decay * |entry| < 1) (low : adamPenalty decay entry ≤ height) :
    decay * |entry| ≤ 1 - Real.exp (-(decay * height + 1)) := by
  have scaled := mul_le_mul_of_nonneg_left low decay_pos.le
  rw [adamPenalty, mul_sub, mul_div_cancel₀ _ decay_pos.ne'] at scaled
  have logarithm : -(decay * height + 1) ≤ Real.log (1 - decay * |entry|) := by linarith
  linarith [(Real.le_log_iff_exp_le (by linarith)).1 logarithm]

/-- The weights in the open box of the decay whose undecayed coordinates are at most `bound` and
whose energy is at most `barrier`. -/
def levelRegion (loss : EuclideanSpace ℝ ι → ℝ) (decays : ι → Bool) (eps decay bound barrier : ℝ) :
    Set (EuclideanSpace ℝ ι) :=
  {point | (∀ i, decays i → decay * |point i| < 1) ∧ (∀ i, ¬ decays i → |point i| ≤ bound) ∧
    energy loss decays eps decay point ≤ barrier}

/-- **Below a level of the energy the decayed coordinates are in a smaller closed box**, when the
loss is at least `floor`. -/
theorem decay_mul_abs_le_of_mem_levelRegion (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (floor_le : ∀ point, floor ≤ loss point) {point : EuclideanSpace ℝ ι}
    (member : point ∈ levelRegion loss decays eps decay bound barrier) {coordinate : ι}
    (decayed : decays coordinate) : decay * |point coordinate| ≤
      1 - Real.exp (-(decay * ((barrier - floor) / eps) + 1)) := by
  obtain ⟨inside, -, low⟩ := member
  refine decay_mul_abs_le_of_adamPenalty_le decay_pos (inside coordinate decayed) ?_
  have each : ∀ other ∈ Finset.univ,
      0 ≤ if decays other then adamPenalty decay (point other) else 0 := fun other _ => by
    split_ifs with holds
    · exact le_trans (by positivity) (adamPenalty_lower decay_pos (inside other holds))
    · exact le_rfl
  have single := Finset.single_le_sum each (Finset.mem_univ coordinate)
  rw [ite_eq_left decayed] at single
  have total : eps * ∑ i, (if decays i then adamPenalty decay (point i) else 0) ≤
      barrier - floor := by
    have := floor_le point
    unfold energy at low
    linarith
  exact single.trans ((le_div_iff₀' eps_pos).2 total)

/-- **The weights below a level of the energy are a compact set.** -/
theorem isCompact_levelRegion (continuous : Continuous loss) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (floor_le : ∀ point, floor ≤ loss point) (decays : ι → Bool)
    (bound barrier : ℝ) : IsCompact (levelRegion loss decays eps decay bound barrier) := by
  set shrink := 1 - Real.exp (-(decay * ((barrier - floor) / eps) + 1)) with shrink_def
  have shrink_lt : shrink < 1 := sub_lt_self 1 (Real.exp_pos _)
  set box := coordinateBox (partialRadii decays (shrink / decay) bound)
  have box_inside : ∀ point ∈ box, ∀ i, decays i → decay * |point i| < 1 := fun point member =>
    decay_mul_abs_lt_of_mem decay_pos.le (by rwa [mul_div_cancel₀ _ decay_pos.ne']) member
  have same : levelRegion loss decays eps decay bound barrier =
      box ∩ {point | energy loss decays eps decay point ≤ barrier} := by
    ext point
    refine ⟨fun member => ⟨fun coordinate => ?_, member.2.2⟩, fun ⟨member, low⟩ =>
      ⟨box_inside point member, fun coordinate free => ?_, low⟩⟩
    · unfold partialRadii
      split_ifs with decayed
      · exact (le_div_iff₀' decay_pos).2
          (decay_mul_abs_le_of_mem_levelRegion eps_pos decay_pos floor_le member decayed)
      · exact member.2.1 coordinate decayed
    · simpa [partialRadii, free] using member coordinate
  rw [same]
  exact (isCompact_coordinateBox _).of_isClosed_subset
    (ContinuousOn.preimage_isClosed_of_isClosed (fun point member => (continuousAt_energy
      continuous.continuousAt eps decay_pos (box_inside point member)).continuousWithinAt)
        (isCompact_coordinateBox _).isClosed isClosed_Iic) Set.inter_subset_left

/-- The points strictly inside the box and strictly below `bound` and the level are interior. -/
theorem mem_interior_levelRegion (continuous : Continuous loss) (decay_pos : 0 < decay)
    {point : EuclideanSpace ℝ ι} (inside : ∀ i, decays i → decay * |point i| < 1)
    (free_lt : ∀ i, ¬ decays i → |point i| < bound)
    (below : energy loss decays eps decay point < barrier) :
    point ∈ interior (levelRegion loss decays eps decay bound barrier) := by
  have position (coordinate : ι) : Continuous fun other : EuclideanSpace ℝ ι =>
    |other coordinate| := (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).abs
  refine mem_interior_iff_mem_nhds.2 ?_
  filter_upwards [eventually_all.2 fun coordinate => eventually_all.2 fun decayed =>
      ((continuous_const.mul (position coordinate)).continuousAt.eventually_lt_const
        (inside coordinate decayed)),
    eventually_all.2 fun coordinate => eventually_all.2 fun free =>
      ((position coordinate).continuousAt.eventually_lt_const (free_lt coordinate free)),
    (continuousAt_energy continuous.continuousAt eps decay_pos inside).eventually_lt_const
      below] with nearby near_box near_free near_level
  exact ⟨near_box, fun coordinate free => (near_free coordinate free).le, near_level.le⟩

/-- **The frontier of the weights below a level is at the level or at the bound** of an undecayed
coordinate. -/
theorem mem_frontier_levelRegion (continuous : Continuous loss) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (floor_le : ∀ point, floor ≤ loss point) {point : EuclideanSpace ℝ ι}
    (member : point ∈ frontier (levelRegion loss decays eps decay bound barrier)) :
    barrier ≤ energy loss decays eps decay point ∨ ∃ i, ¬ decays i ∧ bound ≤ |point i| := by
  have closed := (isCompact_levelRegion continuous eps_pos decay_pos floor_le decays bound
    barrier).isClosed
  by_contra! lower
  exact member.2 (mem_interior_levelRegion continuous decay_pos (closed.frontier_subset member).1
    lower.2 lower.1)

/-- **The frontier of the weights below a level is at the level**, when the energy is at least the
level wherever an undecayed coordinate reaches `bound`. -/
theorem le_energy_of_mem_frontier_levelRegion (continuous : Continuous loss) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (floor_le : ∀ point, floor ≤ loss point)
    (faces : ∀ point : EuclideanSpace ℝ ι, (∀ i, decays i → decay * |point i| < 1) →
      (∀ i, ¬ decays i → |point i| ≤ bound) → (∃ i, ¬ decays i ∧ |point i| = bound) →
        barrier ≤ energy loss decays eps decay point) {point : EuclideanSpace ℝ ι}
    (member : point ∈ frontier (levelRegion loss decays eps decay bound barrier)) :
    barrier ≤ energy loss decays eps decay point := by
  obtain ⟨inside, free_le, -⟩ :=
    (isCompact_levelRegion continuous eps_pos decay_pos floor_le decays bound
      barrier).isClosed.frontier_subset member
  exact (mem_frontier_levelRegion continuous eps_pos decay_pos floor_le member).elim id
    fun ⟨coordinate, free, reached⟩ => faces point inside free_le
      ⟨coordinate, free, (free_le coordinate free).antisymm reached⟩

/-! The witness: the loss `‖x‖² / 2`, which is at least `0`, on two coordinates with `ε = 1`, of
which the first has the decay `1` and the second the bound `2`. Where the second is `2` or `-2` the
energy is at least `2`. The point `0` has the energy `0`. -/

/-- With the bound `2` on the undecayed coordinates the energy of `‖x‖² / 2` has the wall `2`. -/
lemma two_le_energy_half_mul_norm_sq {point : EuclideanSpace ℝ ι}
    (inside : ∀ i, decays i → 1 * |point i| < 1) (reaches : ∃ i, ¬ decays i ∧ |point i| = 2) :
    2 ≤ energy (fun point => 1 / 2 * ‖point‖ ^ 2) decays 1 1 point := by
  obtain ⟨coordinate, -, size⟩ := reaches
  refine le_trans ?_ (loss_le_energy zero_le_one one_pos inside)
  have large := PiLp.norm_apply_le point coordinate
  rw [Real.norm_eq_abs, size] at large
  nlinarith

example := decay_mul_abs_le_of_adamPenalty_le (decay := 1) (entry := 0) (height := 0) one_pos
  (by norm_num) (by norm_num [adamPenalty])

example := decay_mul_abs_le_of_mem_levelRegion (ι := Fin 2) (floor := 0) (eps := 1) (decay := 1)
  (loss := fun point => 1 / 2 * ‖point‖ ^ 2) (decays := fun index => index = 0) (bound := 2)
  (barrier := 2) (point := 0) (coordinate := 0) one_pos one_pos (fun _ => by positivity)
  ⟨by simp, by simp, by norm_num [energy, adamPenalty]⟩ (by simp)

example := isCompact_levelRegion (ι := Fin 2) (floor := 0) (eps := 1) (decay := 1)
  (loss := fun point => 1 / 2 * ‖point‖ ^ 2) (by fun_prop) one_pos one_pos
  (fun _ => by positivity) (fun index => index = 0) 2 2

example := mem_interior_levelRegion (ι := Fin 2) (eps := 1) (decay := 1) (bound := 2)
  (barrier := 2) (loss := fun point => 1 / 2 * ‖point‖ ^ 2) (decays := fun index => index = 0)
  (by fun_prop) one_pos (point := 0) (by simp) (by simp) (by norm_num [energy, adamPenalty])

example (point : EuclideanSpace ℝ (Fin 2)) := mem_frontier_levelRegion (floor := 0)
  (eps := 1) (decay := 1) (loss := fun point => 1 / 2 * ‖point‖ ^ 2) (by fun_prop) one_pos one_pos
  (fun _ => by positivity) (decays := fun index => index = 0) (bound := 2) (barrier := 2)
  (point := point)

example (point : EuclideanSpace ℝ (Fin 2)) := le_energy_of_mem_frontier_levelRegion (floor := 0)
  (eps := 1) (decay := 1) (loss := fun point => 1 / 2 * ‖point‖ ^ 2) (by fun_prop) one_pos one_pos
  (fun _ => by positivity) (decays := fun index => index = 0) (bound := 2) (barrier := 2)
  (fun _ inside _ reaches => two_le_energy_half_mul_norm_sq inside reaches) (point := point)

end Transformer.Grokking.Protocol.AdamConvergence
