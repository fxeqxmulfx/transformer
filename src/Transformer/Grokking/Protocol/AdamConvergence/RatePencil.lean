module

public import Mathlib.Analysis.Normed.Module.FiniteDimension
public import Mathlib.Topology.Order.Compact
public import Mathlib.Analysis.Normed.Group.Bounded

/-!
# A mode of a symmetric matrix against weights that grow

Source: the Rayleigh quotient of a symmetric matrix `H` against a diagonal, here a diagonal that
depends on the speed `y` of a mode. A mode `d` of the linear part of AdamW that is multiplied by
`-y` or by `y` at every update satisfies `H d = weight y · d` in every coordinate, up to a sign,
with weights that do not depend on `H` (`RateLinear`). The scales of the coordinates differ, so no
change of coordinates diagonalizes the update for all `y` at once.

If `⟨H d, d⟩` exceeds `∑ weight 1 i · d i²` for some `d`, and the weights are continuous and grow
at least linearly, then `H d = weight y · d` for some `y > 1` and `d ≠ 0`
(`exists_mode_of_form_gt`): the largest `y` at which the form `⟨H d, d⟩ - ∑ weight y i · d i²` is
nonnegative somewhere on the unit sphere is attained, the form is nowhere positive there, and so
its zero is in the kernel.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Finset

variable {ι : Type*} [Fintype ι]

/-- The form `⟨H d, d⟩ - ∑ weight i · d i²`. -/
def pencilForm (derivative : (ι → ℝ) →L[ℝ] ι → ℝ) (weight direction : ι → ℝ) : ℝ :=
  ∑ i, derivative direction i * direction i - ∑ i, weight i * direction i ^ 2

variable {derivative : (ι → ℝ) →L[ℝ] ι → ℝ} {weight : ℝ → ι → ℝ}

lemma pencilForm_smul (weight direction : ι → ℝ) (factor : ℝ) :
    pencilForm derivative weight (factor • direction) =
      factor ^ 2 * pencilForm derivative weight direction := by
  simp only [pencilForm, map_smul, Pi.smul_apply, smul_eq_mul, mul_sub, mul_sum]
  congr 1 <;> exact sum_congr rfl fun i _ => by ring

/-- **The kernel of a form without positive values**: where the form is zero,
`H d = weight · d`. -/
lemma eq_of_pencilForm_eq_zero (symmetric : ∀ first second : ι → ℝ,
      ∑ i, derivative first i * second i = ∑ i, first i * derivative second i)
    {weight mode : ι → ℝ} (below : ∀ direction, pencilForm derivative weight direction ≤ 0)
    (zero : pencilForm derivative weight mode = 0) (i : ι) :
    derivative mode i = weight i * mode i := by
  classical
  have expand (time : ℝ) : pencilForm derivative weight (mode + time • Pi.single i 1) =
      pencilForm derivative weight mode + 2 * time * (derivative mode i - weight i * mode i) +
        time ^ 2 * pencilForm derivative weight (Pi.single i 1) := by
    have swap := symmetric mode (Pi.single i 1)
    have left : ∑ j, derivative mode j * (Pi.single i (1 : ℝ) : ι → ℝ) j = derivative mode i := by
      simp [Pi.single_apply]
    have middle : ∑ j, weight j * (mode j * (Pi.single i (1 : ℝ) : ι → ℝ) j) =
        weight i * mode i := by simp [Pi.single_apply]
    rw [left] at swap
    calc _ = pencilForm derivative weight mode +
          time * (∑ j, derivative mode j * (Pi.single i (1 : ℝ) : ι → ℝ) j +
            ∑ j, mode j * derivative (Pi.single i 1) j -
              2 * ∑ j, weight j * (mode j * (Pi.single i (1 : ℝ) : ι → ℝ) j)) +
          time ^ 2 * pencilForm derivative weight (Pi.single i 1) := by
          simp only [pencilForm, map_add, map_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
            mul_add, mul_sub, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
          exact sum_congr rfl fun j _ => by ring
      _ = _ := by
          rw [left, middle, ← swap]
          ring
  by_contra different
  set slope := derivative mode i - weight i * mode i
  have slope_ne : slope ≠ 0 := sub_ne_zero.2 different
  set bend := pencilForm derivative weight (Pi.single i 1)
  have bend_le : bend ≤ 0 := below _
  have value := below (mode + (slope / (1 - bend)) • Pi.single i 1)
  rw [expand, zero, zero_add] at value
  have room : 0 < 1 - bend := by linarith
  have positive : 0 < 2 * (slope / (1 - bend)) * slope + (slope / (1 - bend)) ^ 2 * bend := by
    have rewrite : 2 * (slope / (1 - bend)) * slope + (slope / (1 - bend)) ^ 2 * bend =
        slope ^ 2 * (2 - bend) / (1 - bend) ^ 2 := by
      field_simp
      ring
    rw [rewrite]
    have : 0 < 2 - bend := by linarith
    positivity
  linarith

/-- **A growing mode exists**: if `⟨H d, d⟩ > ∑ weight 1 i · d i²` for some `d`, with `H` symmetric
and weights that are continuous on `[1, ∞)` and at least `slope · (y - 1)`, then
`H d = weight y · d` for some `y > 1` and `d ≠ 0`. -/
theorem exists_mode_of_form_gt (symmetric : ∀ first second : ι → ℝ,
      ∑ i, derivative first i * second i = ∑ i, first i * derivative second i)
    (continuous : ∀ i, ContinuousOn (fun speed => weight speed i) (Set.Ici 1))
    {slope : ℝ} (slope_pos : 0 < slope)
    (grows : ∀ speed, 1 ≤ speed → ∀ i, slope * (speed - 1) ≤ weight speed i)
    {direction : ι → ℝ}
    (above : ∑ i, weight 1 i * direction i ^ 2 < ∑ i, derivative direction i * direction i) :
    ∃ speed > 1, ∃ mode ≠ (0 : ι → ℝ), ∀ i, derivative mode i = weight speed i * mode i := by
  set sphere : Set (ι → ℝ) := {point | ∑ i, point i ^ 2 = 1} with sphere_eq
  have sphere_closed : IsClosed sphere := isClosed_eq (by fun_prop) continuous_const
  have sphere_compact : IsCompact sphere := by
    refine (isCompact_closedBall (0 : ι → ℝ) 1).of_isClosed_subset sphere_closed
      fun point unit => ?_
    refine mem_closedBall_zero_iff.2 ((pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => ?_)
    rw [Real.norm_eq_abs, ← sq_le_one_iff_abs_le_one]
    exact (single_le_sum (f := fun j => point j ^ 2) (fun j _ => sq_nonneg _) (mem_univ i)).trans
      (le_of_eq unit)
  have scaled {weight point : ι → ℝ} (positive : 0 < pencilForm derivative weight point) :
      ∃ unit ∈ sphere, 0 < pencilForm derivative weight unit := by
    have size_pos : 0 < ∑ i, point i ^ 2 := by
      refine (sum_nonneg fun i _ => sq_nonneg (point i)).lt_of_ne fun zero => ?_
      have vanish : point = 0 := funext fun i =>
        pow_eq_zero_iff two_ne_zero |>.1 ((sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg _).1
          zero.symm i (mem_univ i))
      rw [vanish] at positive
      simp [pencilForm] at positive
    refine ⟨(√(∑ i, point i ^ 2))⁻¹ • point, ?_, ?_⟩
    · simp only [sphere_eq, Set.mem_ofPred_eq, Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_sum,
        inv_pow, Real.sq_sqrt size_pos.le]
      exact inv_mul_cancel₀ size_pos.ne'
    · rw [pencilForm_smul]
      positivity
  obtain ⟨bound, bounded⟩ := sphere_compact.exists_bound_of_continuousOn
    (f := fun point => ∑ i, derivative point i * point i) (by fun_prop)
  have speed_le {speed : ℝ} (fast : 1 ≤ speed) {unit : ι → ℝ} (member : unit ∈ sphere)
      (nonneg : 0 ≤ pencilForm derivative (weight speed) unit) : speed ≤ 1 + bound / slope := by
    have lower : slope * (speed - 1) ≤ ∑ i, weight speed i * unit i ^ 2 := by
      calc slope * (speed - 1) = ∑ i, slope * (speed - 1) * unit i ^ 2 := by
            rw [← mul_sum, show ∑ i, unit i ^ 2 = 1 from member, mul_one]
        _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (grows speed fast i) (sq_nonneg _)
    have upper := (le_abs_self _).trans (bounded unit member)
    rw [← sub_le_iff_le_add', le_div_iff₀ slope_pos]
    unfold pencilForm at nonneg
    linarith
  have joint : ContinuousOn (fun pair : ℝ × (ι → ℝ) => pencilForm derivative (weight pair.1) pair.2)
      (Set.Icc 1 (1 + bound / slope) ×ˢ sphere) := by
    unfold pencilForm
    refine ContinuousOn.sub (by fun_prop) (continuousOn_finsetSum _ fun i _ =>
      ContinuousOn.mul ((continuous i).comp continuousOn_fst fun pair member => member.1.1) ?_)
    fun_prop
  have closed := joint.preimage_isClosed_of_isClosed (isClosed_Icc.prod sphere_closed) isClosed_Ici
    (t := Set.Ici (0 : ℝ))
  have compact := (isCompact_Icc.prod sphere_compact).of_isClosed_subset closed
    Set.inter_subset_left
  obtain ⟨first, first_mem, first_pos⟩ := scaled (weight := weight 1) (point := direction)
    (sub_pos.2 above)
  obtain ⟨⟨speed, mode⟩, ⟨⟨⟨fast, slow⟩, unit⟩, nonneg⟩, largest⟩ := compact.exists_isMaxOn
    ⟨(1, first), ⟨⟨le_rfl, speed_le le_rfl first_mem first_pos.le⟩, first_mem⟩, first_pos.le⟩
    continuousOn_fst
  have below (point : ι → ℝ) : pencilForm derivative (weight speed) point ≤ 0 := by
    by_contra! positive
    obtain ⟨other, other_mem, other_pos⟩ := scaled positive
    have near : ContinuousWithinAt (fun value => pencilForm derivative (weight value) other)
        (Set.Ici 1) speed := by
      unfold pencilForm
      exact continuousWithinAt_const.sub (tendsto_finsetSum _ fun i _ =>
        ((continuous i speed fast).mul_const _))
    have right : Set.Ioi speed ⊆ Set.Ici 1 := fun value faster => fast.trans (le_of_lt faster)
    obtain ⟨value, still, faster⟩ := (((near.mono right).eventually (lt_mem_nhds other_pos)).and
      self_mem_nhdsWithin).exists
    have order : value ≤ speed := largest (a := (value, other))
      ⟨⟨⟨right faster, speed_le (right faster) other_mem still.le⟩, other_mem⟩, still.le⟩
    exact absurd (Set.mem_Ioi.1 faster) order.not_gt
  refine ⟨speed, fast.lt_of_ne fun same => ?_, mode, fun zero => ?_,
    eq_of_pencilForm_eq_zero symmetric below (le_antisymm (below mode) nonneg)⟩
  · change 1 = speed at same
    have := below first
    rw [← same] at this
    linarith
  · rw [zero] at unit
    simp [sphere_eq] at unit

/-! The witnesses: `H = 3` on one coordinate, with the weight `y`. Then `3 d = y d` at `y = 3`. -/

example := eq_of_pencilForm_eq_zero (derivative := (3 : ℝ) • .id ℝ (Unit → ℝ)) (weight := 3)
  (mode := 1) (fun first second => by simp; ring) (fun direction => by simp [pencilForm]; linarith)
  (by simp [pencilForm]) ()

example := exists_mode_of_form_gt (derivative := (3 : ℝ) • .id ℝ (Unit → ℝ))
  (weight := fun speed _ => speed) (slope := 1) (direction := 1)
  (fun first second => by simp; ring) (fun _ => continuousOn_id) one_pos
  (fun speed _ _ => by linarith) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
