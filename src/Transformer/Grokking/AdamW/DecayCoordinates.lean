module

public import Transformer.Grokking.AdamW.Rescaling

/-!
# Absorbing AdamW's decoupled decay into a changing scale

Source: `review/flat_spectrum.md`, *AdamW in coordinates that absorb decay*.
The conversion acts on the parameter and the two moment buffers while
preserving the clock. Native gradients use the scale before the update.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

/-- Adjust the stored gradient units while leaving the parameter and clock fixed. -/
noncomputable def ScalarState.scaleMoments (factor : ℝ) (s : ScalarState) : ScalarState :=
  { s with moment := factor * s.moment, variance := factor ^ 2 * s.variance }

/-- A step with decoupled decay at scale `c` is a step with zero explicit
decay in the moving coordinates. Its effective rate is the native rate
divided by the new scale `c'`. The newly inserted moments must be
converted from the old gradient units to those at `c'`. -/
theorem scalarNativeStep_decay_coordinates {c c' : ℝ} (hc : 0 < c) (hc' : 0 < c')
    (b1 b2 eps decay nativeRate rate g : ℝ) (s : ScalarState)
    (hRate : nativeRate = c' * rate) (hScale : c' = c * (1 - nativeRate * decay)) :
    scalarNativeStep b1 b2 eps decay nativeRate (s.rescale c) (g / c) =
      ((scalarNativeStep b1 b2 (c * eps) 0 rate s g).scaleMoments (c' / c)).rescale c' := by
  rw [scalarNativeStep_rescale hc]
  simp only [scalarNativeStep, ScalarState.rescale, ScalarState.scaleMoments,
    ScalarState.mk.injEq, mul_zero, sub_zero]
  refine ⟨?_, ?_, ?_, trivial⟩
  · have hd : 1 - nativeRate / c * (c * decay) = 1 - nativeRate * decay := by
      field_simp
    rw [hd]
    calc
      c * ((1 - nativeRate * decay) * s.parameter -
          nativeRate / c * nextBufferDirection b1 b2 (c * eps) s.moment s.variance g s.clock) =
        (c * (1 - nativeRate * decay)) * s.parameter -
          nativeRate * nextBufferDirection b1 b2 (c * eps) s.moment s.variance g s.clock := by
            field_simp
      _ = _ := by rw [← hScale, hRate]; ring
  · field_simp
  · field_simp

example :=
  scalarNativeStep_decay_coordinates (c := 1) (c' := 1 / 2) (by norm_num) (by norm_num)
    (9 / 10) (98 / 100) (1 / 100000000) (1 / 100) 50 100 2
    (⟨3, 1, 1, 2000⟩ : ScalarState) (by norm_num) (by norm_num)

end Transformer.Grokking.AdamW
