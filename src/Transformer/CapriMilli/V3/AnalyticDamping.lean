module

public import Transformer.CapriMilli.V3.AnalyticLoss
public import Transformer.CapriMilli.V3.Training

/-!
# Capri-Milli v3: the cap of the offsets' gradient is a damping of the training loss

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `finish_backward`, which v3 reuses. Before
an update the gradient of the offsets is divided by `max 1 ‖offsets' gradient‖`, and no other
gradient changes. As a factor of the coordinates of the gradient (`offsetDamping`), at the gradient
of the program's own mean loss, this is a damping as `partialAdamW_converges` (target T7) needs it:
it is positive, at most `1`, equal to `1` on every coordinate that is not an offset, so on every
decayed one and on the gains, and locally Lipschitz in the parameters (`meanLoss_damping`).

The last property needs the loss: the factor is a Lipschitz function of the gradient
(`lipschitzWith_offsetDamping`), and the gradient is `C¹` because the loss is analytic
(`analyticAt_meanLoss`). T7 asks for no more than Lipschitz because `max 1 r` has a corner at
`r = 1`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence (dampedField)

variable {shape : Shape}

/-- The cap changes the gradient of the offsets only: the table, the matrices and the gains keep
the factor `1`. -/
theorem offsetDamping_of_ne_offset (slope : Coordinate shape → ℝ) {coordinate : Coordinate shape}
    (other : ∀ band, coordinate ≠ .offset band) : offsetDamping slope coordinate = 1 := by
  cases coordinate <;> first | rfl | exact absurd rfl (other _)

/-- **The cap is locally Lipschitz in the parameters of the network**, on every coordinate. -/
theorem locallyLipschitz_meanLoss_damping (activationBound : ℝ) (seen : Finset Question)
    (coordinate : Coordinate (divisionShape shape)) :
    LocallyLipschitz fun point => offsetDamping
      (WithLp.ofLp (gradient (meanLoss (shape := shape) activationBound seen) point)) coordinate :=
  locallyLipschitz_offsetDamping (analyticAt_meanLoss activationBound seen) coordinate

/-- **The program's field is the damped gradient of T7.** With `damping` the cap at the gradient of
the mean loss, `programField` is `dampedField`, and the damping has the properties that T7 asks for:
it is positive, at most `1`, equal to `1` on every coordinate that is not an offset and so on every
decayed one, and locally Lipschitz. -/
theorem meanLoss_damping (activationBound : ℝ) (seen : Finset Question) :
    let damping : EuclideanSpace ℝ (Coordinate (divisionShape shape)) →
        Coordinate (divisionShape shape) → ℝ := fun point =>
      offsetDamping (WithLp.ofLp (gradient (meanLoss activationBound seen) point))
    programField activationBound seen = dampedField (meanLoss activationBound seen) damping ∧
      (∀ point coordinate, 0 < damping point coordinate) ∧
      (∀ point coordinate, damping point coordinate ≤ 1) ∧
      (∀ point coordinate, (∀ band, coordinate ≠ .offset band) → damping point coordinate = 1) ∧
      (∀ point coordinate, decays coordinate → damping point coordinate = 1) ∧
      ∀ coordinate, LocallyLipschitz fun point => damping point coordinate :=
  ⟨rfl, fun _ => offsetDamping_pos _, fun _ => offsetDamping_le_one _,
    fun _ _ => offsetDamping_of_ne_offset _, fun _ _ => offsetDamping_of_decays _,
    locallyLipschitz_meanLoss_damping activationBound seen⟩

/-! The witnesses, at the trained shape. -/

example := offsetDamping_of_ne_offset (shape := trainedShape) 1 (coordinate := .gain 0 0) nofun

example (seen : Finset Question) := locallyLipschitz_meanLoss_damping (shape := trainedShape) 6 seen
  (.offset 0)

example (seen : Finset Question) := meanLoss_damping (shape := trainedShape) 6 seen

end Transformer.CapriMilli.V3
