module

public import Transformer.CapriMilli.Wide.JointDescent
public import Transformer.CapriMilli.Wide.JointRateNear
public import Transformer.CapriMilli.Wide.JointRateNetwork

/-!
# A much wider Capri-Milli at one learning rate: the networks and their good starts

`widened heads bands units`: one block and one pass of Capri-Milli v3 with any numbers of heads,
bands and feed-forward units, for `q = (a / b + c) mod 97`.

`RateStart` says what the proof needs of a start of a network with `m` units: for all weights within
`radius` of it the rows of the table are nearly orthogonal (`EvenNetwork`) and the features have a
gap of at least `√(share · m)`; the squares of the last matrix add up to at most `spread / m`; and
the offsets and gains are at most `1`. The four numbers do not depend on `m`.

`slope_of_near`: at every such point with a loss of middle size, the paced squares of the gradient
of the loss of all weights are at least `m` times a number without `m`, over
`offset + growth · time`, where `time` counts steps times the rate times `m`.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; plain gradient descent on the full table is chosen here.
-/

@[expose] public section

open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

/-- Capri-Milli v3 with one block, one pass and any numbers of heads, bands and units. -/
abbrev widened (heads bands units : ℕ+) : Shape := ⟨⟨97, heads, bands, 1, 3, some units⟩, 1⟩

/-- The scale of the writes with one block and one pass, `1 / √2`. -/
noncomputable def oneScale : ℝ := 1 / √(2 * (1 : ℕ) * (1 : ℕ))

theorem oneScale_pos : 0 < oneScale := by
  unfold oneScale
  positivity

theorem writeScale_widened (heads bands units : ℕ+) :
    writeScale (divisionShape (widened heads bands units)) = oneScale := rfl

theorem projectedWidth_widened (heads bands units : ℕ+) :
    (divisionShape (widened heads bands units)).projectedWidth = units := rfl

/-- The number of channels. -/
def channelsOf (heads bands : ℕ+) : ℕ := heads * (2 * bands)

theorem width_widened (heads bands units : ℕ+) :
    (divisionShape (widened heads bands units)).width = channelsOf heads bands := rfl

theorem channelsOf_pos (heads bands : ℕ+) : (0 : ℝ) < channelsOf heads bands := by
  exact_mod_cast Nat.mul_pos heads.pos (Nat.mul_pos two_pos bands.pos)

variable {heads bands units : ℕ+}

/-- What the proof needs of a start. -/
structure RateStart (activationBound size share radius spread : ℝ)
    (weights : Weights (divisionShape (widened heads bands units))) : Prop where
  near : ∀ other : Weights (divisionShape (widened heads bands units)),
    (∀ coordinate, |other coordinate - weights coordinate| ≤ radius) →
      EvenNetwork (shape := widened heads bands units) size activationBound other ∧
        HasGap √(share * (units : ℕ))
          (lastFeatures (shape := widened heads bands units) activationBound other)
  small : (units : ℕ) * ‖lastDown weights‖ ^ 2 ≤ spread
  undecayed : ∀ coordinate, ¬ decays coordinate → |weights coordinate| ≤ 1

/-- The divisor of the last write at the start, squared, up to the spread of the last matrix. -/
noncomputable def slopeOffset (activationBound spread channels : ℝ) : ℝ :=
  rowEps + 2 * activationBound ^ 2 * spread / channels

/-- How fast this may grow with the time. -/
noncomputable def slopeGrowth (activationBound level channels : ℝ) : ℝ :=
  4 * activationBound ^ 2 * level / channels

/-- The squared length of the gradient for one unit, up to the divisor. -/
noncomputable def slopeSpeed (size share loss : ℝ) : ℝ :=
  share * pullOf oneScale size loss ^ 2 / (8 * 903264 ^ 2)

/-- **The slope of the loss of all weights grows with the units**, whatever the paces of the weights
are, if that of `Down` is `1`. The point is reached from a start in the time `time` and is close to
it, and the decay is small. -/
theorem slope_of_near {activationBound size share radius spread level loss decay time : ℝ}
    (bound_pos : 0 < activationBound) (size_pos : 0 < size) (share_pos : 0 < share)
    (level_nonneg : 0 ≤ level) (spread_nonneg : 0 ≤ spread) (loss_pos : 0 < loss)
    (time_nonneg : 0 ≤ time) (decay_nonneg : 0 ≤ decay)
    (above : 96 * Real.exp (-restMargin oneScale size (channelsOf heads bands)) < loss)
    (below : 903264 * level < restMargin oneScale size (channelsOf heads bands))
    {start point : EuclideanSpace ℝ (Coordinate (divisionShape (widened heads bands units)))}
    (good : RateStart activationBound size share radius spread (WithLp.ofLp start))
    (near : ‖point - start‖ ≤ radius) (close : (units : ℕ) * ‖point - start‖ ^ 2 ≤ 2 * time * level)
    (large : loss ≤ meanLoss (shape := widened heads bands units) activationBound Finset.univ point)
    (small : meanLoss (shape := widened heads bands units) activationBound Finset.univ point ≤
      level)
    (light : 2 * decay * √(2 * spread + 4 * level * time) ≤ √share * pullOf oneScale size loss /
      (903264 * √(slopeOffset activationBound spread (channelsOf heads bands) +
        slopeGrowth activationBound level (channelsOf heads bands) * time)))
    {pace : Coordinate (divisionShape (widened heads bands units)) → ℝ}
    (own : ∀ entry, pace (lastEntry _ entry) = 1)
    (pace_nonneg : ∀ coordinate, 0 ≤ pace coordinate) :
    (units : ℕ) * slopeSpeed size share loss /
        (slopeOffset activationBound spread (channelsOf heads bands) +
          slopeGrowth activationBound level (channelsOf heads bands) * time) ≤
      pacedSquares pace (gradient (jointLoss (shape := widened heads bands units) activationBound
        decay) point) / 2 := by
  have channels := channelsOf_pos heads bands
  have eps_pos := rowEps_pos
  have count : (1 : ℝ) ≤ (units : ℕ) := by exact_mod_cast units.pos
  have pull_pos := pullOf_pos oneScale_pos size_pos loss_pos
  obtain ⟨even, has⟩ := good.near (WithLp.ofLp point) fun coordinate => by
    have := (PiLp.norm_apply_le (point - start) coordinate).trans near
    rwa [PiLp.sub_apply, Real.norm_eq_abs] at this
  set width := slopeOffset activationBound spread (channelsOf heads bands) +
    slopeGrowth activationBound level (channelsOf heads bands) * time with width_eq
  set spent := 2 * spread + 4 * level * time with spent_eq
  have spent_nonneg : 0 ≤ spent := by positivity
  have width_value : width = rowEps + activationBound ^ 2 * spent / channelsOf heads bands := by
    rw [width_eq, spent_eq, slopeOffset, slopeGrowth]
    ring
  have width_pos : 0 < width := by
    rw [width_value]
    positivity
  set down := ‖lastDown (WithLp.ofLp point)‖ with down_eq
  have down_nonneg : 0 ≤ down := norm_nonneg _
  have down_le : down ≤ ‖lastDown (WithLp.ofLp start)‖ + ‖point - start‖ := by
    have triangle := norm_add_le (lastDown (WithLp.ofLp start))
      (lastDown (WithLp.ofLp point) - lastDown (WithLp.ofLp start))
    rw [add_sub_cancel] at triangle
    exact triangle.trans (add_le_add_right (norm_lastDown_sub_le _ _) _)
  have down_spent : (units : ℕ) * down ^ 2 ≤ spent := by
    have square : down ^ 2 ≤ 2 * ‖lastDown (WithLp.ofLp start)‖ ^ 2 + 2 * ‖point - start‖ ^ 2 := by
      nlinarith [sq_nonneg (‖lastDown (WithLp.ofLp start)‖ - ‖point - start‖)]
    have scaled := mul_le_mul_of_nonneg_left square (zero_le_one.trans count)
    linarith [good.small]
  have slope := norm_gradient_lastStageLoss_ge (shape := widened heads bands units) rfl bound_pos
    decay_nonneg size_pos even (Real.sqrt_pos.2 (mul_pos share_pos (one_pos.trans_le count))) has
    loss_pos large above (lt_of_le_of_lt (by gcongr) below)
  change √(share * (units : ℕ)) * pullOf oneScale size loss / (903264 * √(rowEps +
    activationBound ^ 2 * (((units : ℕ) : ℝ) * down ^ 2) / channelsOf heads bands)) ≤
      _ + decay * down at slope
  set slopeSize := ‖gradient (lastStageLoss (shape := widened heads bands units) activationBound
    decay point) (lastDown (WithLp.ofLp point))‖ with slopeSize_eq
  have whole : slopeSize ^ 2 ≤ _ := sq_norm_gradient_lastStageLoss_le
    (shape := widened heads bands units) rfl activationBound decay own pace_nonneg point
  set single := √share * pullOf oneScale size loss / (903264 * √width) with single_eq
  have single_pos : 0 < single := by
    have := Real.sqrt_pos.2 width_pos
    have := Real.sqrt_pos.2 share_pos
    positivity
  have many : √(units : ℕ) * single ≤ slopeSize + decay * down := by
    have split : √(units : ℕ) * single =
        √share * √(units : ℕ) * pullOf oneScale size loss / (903264 * √width) := by
      rw [single_eq]
      ring
    refine le_trans ?_ slope
    rw [split, Real.sqrt_mul share_pos.le, width_value]
    gcongr
  have root_ge : 1 ≤ √((units : ℕ) : ℝ) := Real.one_le_sqrt.2 count
  have decayed : decay * down ≤ single / 2 := by
    have : down ≤ √spent := by
      refine Real.le_sqrt_of_sq_le (le_trans ?_ down_spent)
      nlinarith [sq_nonneg down]
    have := mul_le_mul_of_nonneg_left this decay_nonneg
    linarith
  have half : √(units : ℕ) * single / 2 ≤ slopeSize := by nlinarith
  have squares := pow_le_pow_left₀ (by positivity) half 2
  have value : (√((units : ℕ) : ℝ) * single / 2) ^ 2 =
      2 * ((units : ℕ) * slopeSpeed size share loss / width) := by
    rw [single_eq, slopeSpeed, div_pow, mul_pow, div_pow, mul_pow, mul_pow,
      Real.sq_sqrt (zero_le_one.trans count), Real.sq_sqrt share_pos.le, Real.sq_sqrt width_pos.le]
    field_simp
    norm_num
  linarith

/-- With `10 ^ 8` heads of `10 ^ 8` bands, rows of the squared length `1` and the level `1` the
numbers meet the hypothesis on the loss at the start. -/
theorem restMargin_witness :
    903264 * (1 : ℝ) < restMargin oneScale 1 (channelsOf 100000000 100000000) := by
  have scale : 7 / 10 ≤ oneScale := by
    rw [oneScale, le_div_iff₀ (by positivity)]
    have : √(2 * ((1 : ℕ) : ℝ) * ((1 : ℕ) : ℝ)) ≤ 10 / 7 := Real.sqrt_le_iff.2 (by norm_num)
    linarith
  have root : (100000000 : ℝ) ≤ √(channelsOf 100000000 100000000) := by
    refine Real.le_sqrt_of_sq_le ?_
    norm_num [channelsOf]
  rw [restMargin, Real.sqrt_one, one_mul]
  nlinarith [mul_le_mul scale root (by norm_num) oneScale_pos.le]

/-! `JointRateWitness.lean` applies `slope_of_near` to a random start. -/

end Transformer.CapriMilli.Wide
