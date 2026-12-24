module

public import Transformer.CapriMilli.V3.Division
public import Transformer.Grokking.Protocol.AdamConvergence.Box

/-!
# Capri-Milli v3: what AdamW decays, and the cap of the offsets' gradient

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `Layout::decayed`, `finish_backward` and
`adamw`, which v3 reuses. The weight decay acts on the first `decayed` numbers, the table and the
matrices; the offsets of LeRoPE and the gains of SSMax are not decayed (`decays`). Before the
update the gradient of the offsets, and of nothing else, is divided by `max 1 ‖offsets' gradient‖`
(`offsetCap`), so its norm is at most `1` after that (`sum_sq_capped_offsets_le_one`).

For AdamW the cap is a factor of each coordinate of the gradient (`offsetDamping`): it lies in
`(0, 1]`, is `1` on every decayed coordinate, and is locally Lipschitz in the parameters when the
loss is analytic (`locallyLipschitz_offsetDamping`). These are the hypotheses on the damping in
target T7, `partialAdamW_converges`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band)
open Grokking.Protocol.AdamConvergence (contDiff_gradient_of_analytic)

variable {shape : Shape}

/-- `i < decayed`: the table and the matrices are decayed, the offsets and the gains are not. -/
def decays : Coordinate shape → Bool
  | .offset _ | .gain _ _ => false
  | _ => true

/-- `cap = max(1, ‖gradient of the offsets‖)`. -/
noncomputable def offsetCap (slope : Coordinate shape → ℝ) : ℝ :=
  max 1 √(∑ band, slope (.offset band) ^ 2)

/-- The factor of each coordinate of the gradient: `1 / cap` for the offsets, `1` for the rest. -/
noncomputable def offsetDamping (slope : Coordinate shape → ℝ) : Coordinate shape → ℝ
  | .offset _ => (offsetCap slope)⁻¹
  | _ => 1

theorem one_le_offsetCap (slope : Coordinate shape → ℝ) : 1 ≤ offsetCap slope := le_max_left _ _

theorem offsetDamping_pos (slope : Coordinate shape → ℝ) (coordinate : Coordinate shape) :
    0 < offsetDamping slope coordinate := by
  have cap_pos := inv_pos.2 (one_pos.trans_le (one_le_offsetCap slope))
  cases coordinate <;> first | exact cap_pos | exact one_pos

theorem offsetDamping_le_one (slope : Coordinate shape → ℝ) (coordinate : Coordinate shape) :
    offsetDamping slope coordinate ≤ 1 := by
  have cap_le := inv_le_one_of_one_le₀ (one_le_offsetCap slope)
  cases coordinate <;> first | exact cap_le | exact le_rfl

theorem offsetDamping_of_decays (slope : Coordinate shape → ℝ) {coordinate : Coordinate shape}
    (decayed : decays coordinate) : offsetDamping slope coordinate = 1 := by
  cases coordinate <;> first | rfl | exact absurd decayed Bool.false_ne_true

/-- **The capped gradient of the offsets has norm at most `1`.** -/
theorem sum_sq_capped_offsets_le_one (slope : Coordinate shape → ℝ) :
    ∑ band, (offsetDamping slope (.offset band) * slope (.offset band)) ^ 2 ≤ 1 := by
  have cap_pos : 0 < offsetCap slope := one_pos.trans_le (one_le_offsetCap slope)
  have size : ∑ band, slope (.offset band) ^ 2 ≤ offsetCap slope ^ 2 :=
    (Real.sqrt_le_left cap_pos.le).1 (le_max_right _ _)
  simp only [offsetDamping, mul_pow, ← Finset.mul_sum, inv_pow]
  exact inv_mul_le_one_of_le₀ size (by positivity)

/-- The cap leaves a gradient alone whose offsets' part has norm at most `1`. -/
theorem offsetDamping_eq_one {slope : Coordinate shape → ℝ}
    (small : ∑ band, slope (.offset band) ^ 2 ≤ 1) (coordinate : Coordinate shape) :
    offsetDamping slope coordinate = 1 := by
  have cap : offsetCap slope = 1 := max_eq_left (Real.sqrt_le_one.2 small)
  cases coordinate <;> first | rfl | exact (congrArg _ cap).trans inv_one

/-- The part of the offsets, as a linear map. -/
noncomputable def offsetPart (shape : Shape) :
    EuclideanSpace ℝ (Coordinate shape) →L[ℝ] EuclideanSpace ℝ (Band shape.toShape) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun slope => WithLp.toLp 2 fun band => slope (.offset band)
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }

theorem offsetCap_eq_norm (slope : EuclideanSpace ℝ (Coordinate shape)) :
    offsetCap (WithLp.ofLp slope) = max 1 ‖offsetPart shape slope‖ := by
  simp only [offsetCap, EuclideanSpace.norm_eq, Real.norm_eq_abs, sq_abs]
  rfl

/-- The damping is a Lipschitz function of the gradient. -/
theorem lipschitzWith_offsetDamping (coordinate : Coordinate shape) :
    LipschitzWith ‖offsetPart shape‖₊ fun slope : EuclideanSpace ℝ (Coordinate shape) =>
      offsetDamping (WithLp.ofLp slope) coordinate := by
  have constant : LipschitzWith ‖offsetPart shape‖₊
      fun _ : EuclideanSpace ℝ (Coordinate shape) => (1 : ℝ) :=
    (LipschitzWith.const 1).weaken zero_le
  have capped : LipschitzWith ‖offsetPart shape‖₊
      fun slope : EuclideanSpace ℝ (Coordinate shape) => (offsetCap (WithLp.ofLp slope))⁻¹ := by
    refine LipschitzWith.of_dist_le_mul fun first second => ?_
    have cap_first := one_le_offsetCap (WithLp.ofLp first)
    have cap_second := one_le_offsetCap (WithLp.ofLp second)
    have norms : |offsetCap (WithLp.ofLp second) - offsetCap (WithLp.ofLp first)| ≤
        ‖offsetPart shape‖ * dist first second := by
      rw [offsetCap_eq_norm, offsetCap_eq_norm]
      calc _ ≤ |‖offsetPart shape second‖ - ‖offsetPart shape first‖| := by
            rw [max_comm 1, max_comm 1]
            exact abs_max_sub_max_le_abs _ _ _
        _ ≤ ‖offsetPart shape second - offsetPart shape first‖ := abs_norm_sub_norm_le _ _
        _ ≤ ‖offsetPart shape‖ * dist first second := by
            rw [← map_sub, dist_eq_norm']
            exact (offsetPart shape).le_opNorm _
    rw [Real.dist_eq, inv_sub_inv (by positivity) (by positivity), abs_div]
    refine (div_le_self (abs_nonneg _) ?_).trans norms
    rw [abs_of_pos (by positivity)]
    exact one_le_mul_of_one_le_of_one_le cap_first cap_second
  cases coordinate <;> first | exact capped | exact constant

/-- **The cap is locally Lipschitz in the parameters** for every analytic loss. -/
theorem locallyLipschitz_offsetDamping {loss : EuclideanSpace ℝ (Coordinate shape) → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (coordinate : Coordinate shape) :
    LocallyLipschitz fun point =>
      offsetDamping (WithLp.ofLp (gradient loss point)) coordinate :=
  (lipschitzWith_offsetDamping coordinate).locallyLipschitz.comp
    (contDiff_gradient_of_analytic analytic).locallyLipschitz

/-! The witnesses, at the trained shape. -/

example := offsetDamping_of_decays (shape := trainedShape) 0
  (coordinate := .table 0 (0, 0, 0)) rfl

example (coordinate : Coordinate trainedShape) :=
  offsetDamping_eq_one (slope := (0 : Coordinate trainedShape → ℝ)) (by simp) coordinate

example (coordinate : Coordinate trainedShape) :=
  locallyLipschitz_offsetDamping (loss := fun _ : EuclideanSpace ℝ (Coordinate trainedShape) => 1)
    (fun _ => analyticAt_const) coordinate

end Transformer.CapriMilli.V3
