module

public import Transformer.CapriMilli.V3.ExistsNorm

/-!
# Weights that answer: units as switches

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, the feed-forward write
`rms(Down · f(Up · row))` with `f(x) = c tanh(x / c) σ(x)`.

When the matrix `Up` is a fixed matrix times a scale, and the scale grows, each unit becomes a
switch: `f(scale · reading)` tends to `c` for a positive reading and to `0` for a negative one
(`tendsto_unit`), so the write tends to the write of a network of switches
(`tendsto_feedForwardWrite`). No bound on the size of the weights comes with this.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Channel Inner Layer Row rowEps)
open Landscape.Neural (dense rmsNorm)

theorem tanh_eq_sigmoid (value : ℝ) : Real.tanh value = 2 * Real.sigmoid (2 * value) - 1 := by
  have inverse : Real.exp value * Real.exp (-value) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have double : Real.exp (-(2 * value)) = Real.exp (-value) * Real.exp (-value) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have up := Real.exp_pos value
  have down := Real.exp_pos (-value)
  rw [Real.tanh_eq, Real.sigmoid_def, double]
  field_simp
  linear_combination (2 * Real.exp (-value)) * inverse

/-- `f(x) → c` for `x → ∞`. -/
theorem tendsto_boundedSilu_atTop {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    Tendsto (boundedSilu activationBound) atTop (𝓝 activationBound) := by
  have inner : Tendsto (fun value : ℝ => 2 * (value / activationBound)) atTop atTop :=
    (tendsto_id.atTop_div_const bound_pos).const_mul_atTop two_pos
  have limit := (((((Real.tendsto_sigmoid_atTop.comp inner).const_mul 2).sub_const 1).const_mul
    activationBound).mul Real.tendsto_sigmoid_atTop)
  rw [show activationBound * (2 * 1 - 1) * 1 = activationBound by ring] at limit
  exact limit.congr fun value => by rw [boundedSilu, tanh_eq_sigmoid]; rfl

/-- `f(x) → 0` for `x → -∞`. -/
theorem tendsto_boundedSilu_atBot {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    Tendsto (boundedSilu activationBound) atBot (𝓝 0) := by
  have inner : Tendsto (fun value : ℝ => 2 * (value / activationBound)) atBot atBot :=
    (tendsto_id.atBot_div_const bound_pos).const_mul_atBot two_pos
  have limit := (((((Real.tendsto_sigmoid_atBot.comp inner).const_mul 2).sub_const 1).const_mul
    activationBound).mul Real.tendsto_sigmoid_atBot)
  rw [mul_zero] at limit
  exact limit.congr fun value => by rw [boundedSilu, tanh_eq_sigmoid]; rfl

/-- **A unit becomes a switch.** The reading may move with the scale, as long as it converges to a
number other than `0`. -/
theorem tendsto_unit {activationBound : ℝ} (bound_pos : 0 < activationBound) {reading : ℝ → ℝ}
    {limit : ℝ} (converges : Tendsto reading atTop (𝓝 limit)) (apart : limit ≠ 0) :
    Tendsto (fun scale => boundedSilu activationBound (scale * reading scale)) atTop
      (𝓝 (if 0 < limit then activationBound else 0)) := by
  rcases lt_or_gt_of_ne apart with negative | positive
  · rw [ite_eq_right negative.not_gt]
    exact (tendsto_boundedSilu_atBot bound_pos).comp (tendsto_id.atTop_mul_neg negative converges)
  · rw [ite_eq_left positive]
    exact (tendsto_boundedSilu_atTop bound_pos).comp (tendsto_id.atTop_mul_pos positive converges)

variable {shape : Shape}

/-- **The feed-forward write tends to that of a network of switches**, when `Up` is `scale` times
fixed columns `probe` and the row converges to one that no probe reads as `0`. -/
theorem tendsto_feedForwardWrite {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {weights : ℝ → Weights shape} {block : Layer shape.toShape}
    {probe step : Inner shape.toShape → Row shape.toShape ℝ}
    (up_eq : ∀ scale input unit, weights scale (.up block input unit) = scale * probe unit input)
    (down_eq : ∀ scale unit output, weights scale (.down block unit output) = step unit output)
    {rows : ℝ → Row shape.toShape ℝ} {limit : Row shape.toShape ℝ}
    (converges : Tendsto rows atTop (𝓝 limit)) (apart : ∀ unit, dense (fun input output =>
      probe output input) limit unit ≠ 0) :
    Tendsto (fun scale => feedForwardWrite activationBound (weights scale) block (rows scale)) atTop
      (𝓝 (rmsNorm rowEps fun output => ∑ unit, (if 0 < dense (fun input output =>
        probe output input) limit unit then activationBound else 0) * step unit output)) := by
  unfold feedForwardWrite
  refine ((continuous_rmsNorm rowEps_pos).tendsto _).comp (tendsto_pi_nhds.2 fun output => ?_)
  refine tendsto_finsetSum _ fun unit _ => ?_
  simp only [down_eq, up_eq]
  refine Tendsto.mul_const _ ?_
  have reading : Tendsto (fun scale => dense (fun input output => probe output input) (rows scale)
      unit) atTop (𝓝 (dense (fun input output => probe output input) limit unit)) :=
    tendsto_finsetSum _ fun input _ =>
      ((tendsto_pi_nhds.1 converges input).mul_const _)
  refine (tendsto_unit bound_pos reading (apart unit)).congr fun scale => ?_
  congr 1
  simp only [dense, Finset.mul_sum]
  exact Finset.sum_congr rfl fun input _ => by ring

/-! The witnesses, at a shape with two channels and one unit. -/

example := tendsto_boundedSilu_atTop (activationBound := 6) (by norm_num)

example := tendsto_boundedSilu_atBot (activationBound := 6) (by norm_num)

example := tendsto_unit (activationBound := 6) (by norm_num) (reading := fun _ => 1)
  tendsto_const_nhds one_ne_zero

/-- One block, one head of one band, one unit. -/
private def single : Shape := ⟨⟨2, 1, 1, 1, 3, some 1⟩, 1⟩

example := tendsto_feedForwardWrite (shape := single) (activationBound := 6) (by norm_num)
  (block := 0) (probe := fun _ _ => 1) (step := 1)
  (weights := fun scale coordinate => match coordinate with | .up .. => scale * 1 | _ => 1)
  (fun _ _ _ => rfl) (fun _ _ _ => rfl) (rows := fun _ => 1) (limit := 1) tendsto_const_nhds
  fun unit => by norm_num [dense, Fintype.sum_prod_type, single]

end Transformer.CapriMilli.V3
