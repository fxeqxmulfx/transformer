module

public import Transformer.CapriMilli.V3.Activation
public import Transformer.CapriMilli.V3.ExistsNorm
public import Transformer.Landscape.Neural.Products

/-!
# Weights that answer with SiLU: units as hinges

Source: `experiments/capri_milli_mixed/src/model.rs`, the feed-forward write `rms(Down · f(Up · x))`
with `f(x) = x σ(x)`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`.

`ExistsUnits` makes a switch of a unit with the bounded SiLU: a large `Up` drives it to its bound.
SiLU has no bound. It differs from `max(x, 0)` by at most `1` (`abs_silu_sub_max_le`), so with `Up`
times a scale and `Down` over the same scale a unit becomes a hinge, `max(reading, 0)`
(`tendsto_silu_hinge`), and a block becomes a piecewise linear function of what it reads
(`tendsto_feedForwardWriteWith_silu`).

`ExistsHingeTable` has what a network of hinges can write.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Channel Inner Layer Row rowEps)
open Landscape.Neural (dense rmsNorm silu silu_sub_neg)

/-- **SiLU is within `1` of `max(x, 0)`.** -/
theorem abs_silu_sub_max_le (value : ℝ) : |silu value - max value 0| ≤ 1 := by
  have small (size : ℝ) (nonneg : 0 ≤ size) : |silu (-size)| ≤ 1 := by
    have grows := Real.add_one_le_exp size
    rw [silu, neg_neg, neg_div, abs_neg, abs_of_nonneg (by positivity)]
    exact (div_le_one (by positivity)).2 (by linarith)
  rcases le_total 0 value with nonneg | nonpos
  · rw [max_eq_left nonneg, show silu value - value = silu (-value) by
      linarith [silu_sub_neg value]]
    exact small value nonneg
  · have bounded := small (-value) (by linarith)
    rw [neg_neg] at bounded
    rwa [max_eq_right nonpos, sub_zero]

/-- **A unit becomes a hinge.** The reading may move with the scale, as long as it converges. -/
theorem tendsto_silu_hinge {reading : ℝ → ℝ} {limit : ℝ}
    (converges : Tendsto reading atTop (𝓝 limit)) :
    Tendsto (fun scale => silu (scale * reading scale) / scale) atTop (𝓝 (max limit 0)) := by
  have hinge : Tendsto (fun scale => max (reading scale) 0) atTop (𝓝 (max limit 0)) :=
    converges.max tendsto_const_nhds
  refine hinge.congr_dist (squeeze_zero' (Eventually.of_forall fun _ => dist_nonneg) ?_
    tendsto_inv_atTop_zero)
  filter_upwards [eventually_gt_atTop 0] with scale scale_pos
  have product : max (reading scale) 0 = max (scale * reading scale) 0 / scale := by
    rw [← mul_zero scale, ← mul_max_of_nonneg _ _ scale_pos.le, mul_zero,
      mul_div_cancel_left₀ _ scale_pos.ne']
  rw [dist_comm, Real.dist_eq, product, ← sub_div, abs_div, abs_of_pos scale_pos, inv_eq_one_div]
  exact div_le_div_of_nonneg_right (abs_silu_sub_max_le _) scale_pos.le

variable {shape : Shape}

/-- **The feed-forward write with SiLU tends to that of a network of hinges**, when `Up` is `scale`
times fixed columns `probe`, `Down` is fixed columns `step` over `scale`, and the row converges. -/
theorem tendsto_feedForwardWriteWith_silu {weights : ℝ → Weights shape}
    {block : Layer shape.toShape}
    {probe step : Inner shape.toShape → Row shape.toShape ℝ}
    (up_eq : ∀ scale input unit, weights scale (.up block input unit) = scale * probe unit input)
    (down_eq : ∀ scale unit output,
      weights scale (.down block unit output) = step unit output / scale)
    {rows : ℝ → Row shape.toShape ℝ} {limit : Row shape.toShape ℝ}
    (converges : Tendsto rows atTop (𝓝 limit)) :
    Tendsto (fun scale => feedForwardWriteWith silu (weights scale) block (rows scale)) atTop
      (𝓝 (rmsNorm rowEps fun output => ∑ unit, max (dense (fun input output =>
        probe output input) limit unit) 0 * step unit output)) := by
  unfold feedForwardWriteWith
  refine ((continuous_rmsNorm rowEps_pos).tendsto _).comp (tendsto_pi_nhds.2 fun output => ?_)
  refine tendsto_finsetSum _ fun unit _ => ?_
  have reading : Tendsto (fun scale => dense (fun input output => probe output input) (rows scale)
      unit) atTop (𝓝 (dense (fun input output => probe output input) limit unit)) :=
    tendsto_finsetSum _ fun input _ => (tendsto_pi_nhds.1 converges input).mul_const _
  refine ((tendsto_silu_hinge reading).mul_const _).congr fun scale => ?_
  have scaled : dense (fun input output => weights scale (.up block input output)) (rows scale)
      unit = scale * dense (fun input output => probe output input) (rows scale) unit := by
    simp only [dense, up_eq, Finset.mul_sum]
    exact Finset.sum_congr rfl fun input _ => by ring
  beta_reduce
  rw [down_eq, scaled]
  ring

/-! The witnesses, the last one at a shape with two channels and one unit. -/

example := abs_silu_sub_max_le 3

example := tendsto_silu_hinge (reading := fun _ => 1) tendsto_const_nhds

/-- One block, one head of one band, one unit. -/
private def single : Shape := ⟨⟨2, 1, 1, 1, 3, some 1⟩, 1⟩

example := tendsto_feedForwardWriteWith_silu (shape := single) (block := 0) (probe := fun _ _ => 1)
  (step := 1) (weights := fun scale coordinate => match coordinate with
    | .up .. => scale * 1
    | .down .. => 1 / scale
    | _ => 1)
  (fun _ _ _ => rfl) (fun _ _ _ => rfl) (rows := fun _ => 1) (limit := 1) tendsto_const_nhds

end Transformer.CapriMilli.V3
