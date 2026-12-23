module

public import Transformer.CapriMilli.V3.ExistsUnits

/-!
# Weights that answer: a feed-forward network as a staircase

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, the feed-forward write
`rms(Down · f(Up · row))`. In the limit of `ExistsUnits.lean` a unit is a switch. Units whose
thresholds stand between consecutive integers of a reading `m` form a staircase: if the column of
unit `u` is the difference of two consecutive desired values, the units below `m` add up to the
value at `m` (`sum_climb`). Since RMSNorm is onto the vectors of mean square below `1`, **a block
with `H` units writes in the limit any function of `m` that is zero before a start, free at the
next `H` integers and settled after them** (`tendsto_feedForwardWrite_staircase`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Channel Inner Layer Row rowEps)
open Landscape.Neural (dense meanSquare rmsNorm)

variable {shape : Shape}

/-- The first value, then the differences of consecutive values. -/
def climb {value : Type*} [Sub value] (values : ℕ → value) : ℕ → value
  | 0 => values 0
  | unit + 1 => values (unit + 1) - values unit

/-- **The steps up to `last` add up to the value there**, or to the last value that `count + 1`
units can reach. -/
theorem sum_climb (values : ℕ → ℝ) (last count : ℕ) :
    ∑ unit ∈ Finset.range (count + 1), (if unit ≤ last then climb values unit else 0) =
      values (min last count) := by
  induction count with
  | zero => simp [climb]
  | succ count step =>
    rw [Finset.sum_range_succ, step]
    by_cases reached : count + 1 ≤ last
    · rw [ite_eq_left reached, min_eq_right reached, min_eq_right (by omega), climb]
      ring
    · rw [ite_eq_right reached, add_zero, min_eq_left (by omega), min_eq_left (by omega)]

/-- The columns of `Down` for a staircase of desired writes that begins at `start`. -/
noncomputable def staircaseStep (activationBound : ℝ) (start : ℕ)
    (write : ℕ → Row shape.toShape ℝ) (unit : ℕ) : Row shape.toShape ℝ :=
  fun output => activationBound⁻¹ *
    climb (fun place => unnormalize rowEps (write (start + place)) output) unit

/-- **A block writes any staircase in the limit.** The hypotheses on `write`: every value has mean
square below `1`; it is zero at a reading before `start`; and at a reading past the last unit it has
the value of the last unit. -/
theorem tendsto_feedForwardWrite_staircase {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {weights : ℝ → Weights shape} {block : Layer shape.toShape}
    {probe : Inner shape.toShape → Row shape.toShape ℝ} {start place : ℕ}
    {write : ℕ → Row shape.toShape ℝ}
    (up_eq : ∀ scale input unit, weights scale (.up block input unit) = scale * probe unit input)
    (down_eq : ∀ scale unit output, weights scale (.down block unit output) =
      staircaseStep activationBound start write unit output)
    {rows : ℝ → Row shape.toShape ℝ} {limit : Row shape.toShape ℝ}
    (converges : Tendsto rows atTop (𝓝 limit))
    (apart : ∀ unit, dense (fun input output => probe output input) limit unit ≠ 0)
    (order : ∀ unit, 0 < dense (fun input output => probe output input) limit unit ↔
      start + unit ≤ place)
    (units : 0 < shape.projectedWidth) (below : ∀ other, meanSquare (write other) < 1)
    (before : place < start → write place = 0)
    (settled : start + shape.projectedWidth ≤ place →
      write (start + (shape.projectedWidth - 1)) = write place) :
    Tendsto (fun scale => feedForwardWrite activationBound (weights scale) block (rows scale)) atTop
      (𝓝 (write place)) := by
  convert tendsto_feedForwardWrite bound_pos up_eq down_eq converges apart using 2
  rw [← rmsNorm_unnormalize rowEps_pos (below place)]
  congr 1
  funext output
  simp only [order]
  have scaled (unit : Inner shape.toShape) :
      (if start + (unit : ℕ) ≤ place then activationBound else 0) *
        staircaseStep activationBound start write unit output =
      if start + (unit : ℕ) ≤ place then
        climb (fun place => unnormalize rowEps (write (start + place)) output) unit else 0 := by
    split_ifs
    · rw [staircaseStep, mul_inv_cancel_left₀ bound_pos.ne']
    · rw [zero_mul]
  rw [Finset.sum_congr rfl fun unit _ => scaled unit, Fin.sum_univ_eq_sum_range (fun unit =>
    if start + unit ≤ place then
      climb (fun place => unnormalize rowEps (write (start + place)) output) unit else 0)]
  rcases lt_or_ge place start with early | reached
  · rw [before early, unnormalize_zero, Finset.sum_eq_zero fun unit _ =>
      ite_eq_right (by omega), Pi.zero_apply]
  obtain ⟨last, rfl⟩ := Nat.exists_eq_add_of_le reached
  obtain ⟨count, count_eq⟩ := Nat.exists_eq_succ_of_ne_zero units.ne'
  rw [count_eq] at settled ⊢
  simp only [Nat.add_le_add_iff_left]
  rw [sum_climb]
  rcases le_or_gt last count with free | past
  · rw [min_eq_left free]
  · rw [min_eq_right past.le, ← settled (by omega), Nat.succ_sub_one]

/-! The witness: a shape with two channels and one unit. -/

/-- One block, one head of one band, one unit. -/
private def narrow : Shape := ⟨⟨2, 1, 1, 1, 3, some 1⟩, 1⟩

private theorem narrow_read (unit : Inner narrow.toShape) :
    dense (fun (_ : Channel narrow.toShape) (_ : Inner narrow.toShape) => (1 : ℝ)) 1 unit = 2 := by
  norm_num [dense, Fintype.sum_prod_type, narrow]

example := tendsto_feedForwardWrite_staircase (shape := narrow) (activationBound := 6)
  (by norm_num) (block := 0) (probe := fun _ _ => 1) (start := 0) (place := 0)
  (write := fun _ _ => 1 / 2)
  (weights := fun scale coordinate => match coordinate with
    | .up .. => scale * 1
    | .down _ unit output => staircaseStep 6 0 (fun _ _ => 1 / 2) unit output
    | _ => 1)
  (fun _ _ _ => rfl) (fun _ _ _ => rfl) (rows := fun _ => 1) tendsto_const_nhds
  (fun unit => by rw [narrow_read]; norm_num)
  (fun unit => by
    have only : (unit : ℕ) < 1 := unit.isLt
    rw [narrow_read]
    exact ⟨fun _ => by omega, fun _ => by norm_num⟩)
  (by decide) (fun _ => by norm_num [meanSquare]) (fun early => absurd early (by decide))
  (fun past => absurd past (by decide))

end Transformer.CapriMilli.V3
