module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionLevel
public import Transformer.Grokking.Protocol.AdamConvergence.RegionWall

/-!
# How high a complete wall of the energy can be

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `Layout`, which
`experiments/capri_milli_v3` shares, for the coordinates that the decay leaves alone;
`review/flat_spectrum.md`, items WD13 and WD17, for the energy. The theorems are not in the source.

A compact region is bounded, so a line on which one coordinate alone goes down leaves it, and it
does so at a point of the frontier (`exists_withCoordinate_mem_frontier`). If the decay leaves this
coordinate alone, the penalties do not change on the line, only the loss (`energy_withCoordinate`).
So a wall of the energy on the whole frontier is above a point of the region by at most what that
one coordinate can add to the loss (`barrier_sub_energy_le`). This is a necessary condition for a
wall without holes, such as `partialAdamW_converges_in_region` asks for: every undecayed coordinate
must be able to raise the loss to the height of the wall when it alone goes down from there.

It says nothing of a wall with holes (`partialAdamW_converges_or_escapes`), and it does not say how
much the loss can change.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Grokking.FlatSpectrum.Training (adamPenalty)

variable {ι : Type*} [DecidableEq ι]

/-- The point with the number `value` at one coordinate. -/
def withCoordinate (point : EuclideanSpace ℝ ι) (coordinate : ι) (value : ℝ) :
    EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (Function.update (WithLp.ofLp point) coordinate value)

theorem withCoordinate_same (point : EuclideanSpace ℝ ι) (coordinate : ι) (value : ℝ) :
    withCoordinate point coordinate value coordinate = value :=
  Function.update_self _ _ _

theorem withCoordinate_of_ne (point : EuclideanSpace ℝ ι) {coordinate other : ι}
    (different : other ≠ coordinate) (value : ℝ) :
    withCoordinate point coordinate value other = point other :=
  Function.update_of_ne different _ _

/-- The points between a point and the one with another number at a coordinate have a number between
the two there. -/
theorem exists_withCoordinate_of_mem_segment {point between : EuclideanSpace ℝ ι} {coordinate : ι}
    {value : ℝ} (value_le : value ≤ point coordinate)
    (member : between ∈ segment ℝ point (withCoordinate point coordinate value)) :
    ∃ middle ≤ point coordinate, between = withCoordinate point coordinate middle := by
  obtain ⟨left, right, left_nonneg, right_nonneg, total, rfl⟩ := member
  refine ⟨left * point coordinate + right * value, ?_, PiLp.ext fun other => ?_⟩
  · calc left * point coordinate + right * value
        ≤ left * point coordinate + right * point coordinate := by gcongr
      _ = point coordinate := by rw [← add_mul, total, one_mul]
  · change left * point other + right * withCoordinate point coordinate value other = _
    by_cases same : other = coordinate
    · rw [same, withCoordinate_same, withCoordinate_same]
    · rw [withCoordinate_of_ne _ same, withCoordinate_of_ne _ same, ← add_mul, total, one_mul]

variable [Fintype ι]

/-- **When one coordinate goes down, the point leaves a compact region through its frontier.** -/
theorem exists_withCoordinate_mem_frontier {region : Set (EuclideanSpace ℝ ι)}
    (compact : IsCompact region) {point : EuclideanSpace ℝ ι} (member : point ∈ region)
    (coordinate : ι) :
    ∃ value ≤ point coordinate, withCoordinate point coordinate value ∈ frontier region := by
  obtain ⟨radius, bounded⟩ := compact.isBounded.exists_norm_le
  set far := min (point coordinate) (-(radius + 1))
  have outside : withCoordinate point coordinate far ∉ region := fun inside => by
    have large := (PiLp.norm_apply_le _ coordinate).trans (bounded _ inside)
    rw [withCoordinate_same, Real.norm_eq_abs] at large
    linarith [neg_le_abs far, min_le_right (point coordinate) (-(radius + 1))]
  obtain ⟨crossing, between, on_frontier⟩ := exists_mem_segment_frontier member outside
  obtain ⟨value, value_le, rfl⟩ :=
    exists_withCoordinate_of_mem_segment (min_le_left _ _) between
  exact ⟨value, value_le, on_frontier⟩

variable {loss : EuclideanSpace ℝ ι → ℝ} {decays : ι → Bool} {eps decay : ℝ}

/-- **An undecayed coordinate changes the energy by what it changes the loss.** -/
theorem energy_withCoordinate {coordinate : ι} (free : ¬ decays coordinate)
    (point : EuclideanSpace ℝ ι) (value : ℝ) :
    energy loss decays eps decay (withCoordinate point coordinate value) -
      energy loss decays eps decay point =
        loss (withCoordinate point coordinate value) - loss point := by
  have penalties : ∀ other, (if decays other then
      adamPenalty decay (withCoordinate point coordinate value other) else 0) =
        if decays other then adamPenalty decay (point other) else 0 := fun other => by
    split_ifs with decayed
    · rw [withCoordinate_of_ne _ fun same => free (by rwa [same] at decayed)]
    · rfl
  simp only [energy, penalties, add_sub_add_right_eq_sub]

/-- **A complete wall is no higher above a point of the region than one undecayed coordinate can
raise the loss.** Let the energy be at least `barrier` on the whole frontier of a compact region.
Then for each point of the region and each undecayed coordinate some value of this coordinate alone,
at most the point's own, raises the loss by at least `barrier` minus the energy of the point. -/
theorem barrier_sub_energy_le {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    {barrier : ℝ} (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point)
    {point : EuclideanSpace ℝ ι} (member : point ∈ region) {coordinate : ι}
    (free : ¬ decays coordinate) :
    ∃ value ≤ point coordinate, barrier - energy loss decays eps decay point ≤
      loss (withCoordinate point coordinate value) - loss point := by
  obtain ⟨value, value_le, on_frontier⟩ :=
    exists_withCoordinate_mem_frontier compact member coordinate
  refine ⟨value, value_le, ?_⟩
  rw [← energy_withCoordinate (eps := eps) (decay := decay) free]
  exact sub_le_sub_right (wall _ on_frontier) _

/-! The witnesses, on two coordinates of which the second is not decayed: the point `0`, and the
region of `RegionLevel` for the loss `‖x‖² / 2`, whose wall is `2`. -/

example := withCoordinate_of_ne (0 : EuclideanSpace ℝ (Fin 2)) (coordinate := 1) (other := 0)
  (by decide) 3

example := exists_withCoordinate_of_mem_segment (point := (0 : EuclideanSpace ℝ (Fin 2)))
  (between := 0) (coordinate := 1) (value := -1) (by norm_num) (left_mem_segment ℝ _ _)

example := exists_withCoordinate_mem_frontier
  (isCompact_closedBall (0 : EuclideanSpace ℝ (Fin 2)) 1) (Metric.mem_closedBall_self zero_le_one) 1

example := energy_withCoordinate (loss := fun point : EuclideanSpace ℝ (Fin 2) =>
  1 / 2 * ‖point‖ ^ 2) (decays := fun index => index = 0) (eps := 1) (decay := 1)
  (coordinate := 1) (by decide) 0 3

example := barrier_sub_energy_le (loss := fun point : EuclideanSpace ℝ (Fin 2) =>
    1 / 2 * ‖point‖ ^ 2) (decays := fun index => index = 0) (barrier := 2) (point := 0)
  (coordinate := 1) (isCompact_levelRegion (floor := 0) (eps := 1) (decay := 1) (by fun_prop)
    one_pos one_pos (fun _ => by positivity) (fun index => index = 0) 2 2)
  (fun _ member => le_energy_of_mem_frontier_levelRegion (floor := 0) (by fun_prop) one_pos one_pos
    (fun _ => by positivity) (fun _ inside _ reaches =>
      two_le_energy_half_mul_norm_sq inside reaches) member)
  ⟨by simp, by simp, by norm_num [energy, adamPenalty]⟩ (by decide)

end Transformer.Grokking.Protocol.AdamConvergence
