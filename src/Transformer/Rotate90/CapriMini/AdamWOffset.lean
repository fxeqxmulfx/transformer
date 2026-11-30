module

public import Transformer.Rotate90.CapriMini.AdamWBounds

/-!
# Signed offsets of a scalar AdamW update

Two updates at the same clock transport their parameter and moment
differences through one matrix. The change in their gradient enters all
three components through a single shared scalar.
-/

@[expose] public section

open Transformer.Grokking.AdamW

namespace Transformer.Rotate90.CapriMini

/-- The change in AdamW's parameter expressed through the changes in the
new moment buffers. Both evaluations share the bias-correction clock. -/
theorem scalar_step_parameter_secant (s s₀ : ScalarState)
    (b1 b2 eps decay rate g g₀ : ℝ) (hClock : s.clock = s₀.clock) (heps : 0 < eps)
    (hActual : 0 ≤ (b2 * s.variance + (1 - b2) * g ^ 2) / (1 - b2 ^ (s.clock + 1)))
    (hReference : 0 ≤ (b2 * s₀.variance + (1 - b2) * g₀ ^ 2) / (1 - b2 ^ (s.clock + 1)))
    (hRoots : 0 <
      Real.sqrt ((b2 * s.variance + (1 - b2) * g ^ 2) / (1 - b2 ^ (s.clock + 1))) +
      Real.sqrt ((b2 * s₀.variance + (1 - b2) * g₀ ^ 2) / (1 - b2 ^ (s.clock + 1)))) :
    let a := scalarNativeStep b1 b2 eps decay rate s g
    let c := scalarNativeStep b1 b2 eps decay rate s₀ g₀
    let d1 := 1 - b1 ^ (s.clock + 1)
    let d2 := 1 - b2 ^ (s.clock + 1)
    let r := Real.sqrt (a.variance / d2)
    let r₀ := Real.sqrt (c.variance / d2)
    let f₀ := (c.moment / d1) / (r₀ + eps)
    let momentScale := 1 / (d1 * (r + eps))
    let varianceScale := f₀ / (d2 * (r + r₀) * (r + eps))
    a.parameter - c.parameter =
      (1 - rate * decay) * (s.parameter - s₀.parameter) -
      rate * (momentScale * (a.moment - c.moment) - varianceScale * (a.variance - c.variance)) := by
  let a := scalarNativeStep b1 b2 eps decay rate s g
  let c := scalarNativeStep b1 b2 eps decay rate s₀ g₀
  let d1 := 1 - b1 ^ (s.clock + 1)
  let d2 := 1 - b2 ^ (s.clock + 1)
  let r := Real.sqrt (a.variance / d2)
  let r₀ := Real.sqrt (c.variance / d2)
  let f₀ := (c.moment / d1) / (r₀ + eps)
  have hDirection : (a.moment / d1) / (r + eps) =
      f₀ + (a.moment / d1 - c.moment / d1 -
        f₀ / (r + r₀) * (a.variance / d2 - c.variance / d2)) / (r + eps) := by
    simpa only [zero_mul, add_zero, mul_zero, sub_zero, f₀, r, r₀] using
      scalar_direction_centered (a.moment / d1) (c.moment / d1) 0
        (a.variance / d2) (c.variance / d2) 0 eps 0 0
        (by simpa only [zero_mul, add_zero] using (show 0 ≤ a.variance / d2 from hActual))
        (by simpa only [zero_mul, add_zero] using (show 0 ≤ c.variance / d2 from hReference)) heps
        (by simpa only [zero_mul, add_zero] using (show 0 < r + r₀ from hRoots))
  change a.parameter - c.parameter =
      (1 - rate * decay) * (s.parameter - s₀.parameter) -
      rate * (1 / (d1 * (r + eps)) * (a.moment - c.moment) -
        f₀ / (d2 * (r + r₀) * (r + eps)) * (a.variance - c.variance))
  have ha : a.parameter = (1 - rate * decay) * s.parameter - rate * ((a.moment / d1) / (r + eps)) := rfl
  have hc : c.parameter = (1 - rate * decay) * s₀.parameter - rate * f₀ := by
    dsimp only [c, f₀, r₀, d1, d2, scalarNativeStep, nextBufferDirection]
    rw [← hClock]
  rw [ha, hc, hDirection]
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

/-- The previous buffers and one shared gradient difference determine the
new buffer differences. -/
theorem scalar_step_buffer_differences (s s₀ : ScalarState)
    (b1 b2 eps decay rate g g₀ : ℝ) :
    let a := scalarNativeStep b1 b2 eps decay rate s g
    let c := scalarNativeStep b1 b2 eps decay rate s₀ g₀
    a.moment - c.moment = b1 * (s.moment - s₀.moment) + (1 - b1) * (g - g₀) ∧
      a.variance - c.variance =
        b2 * (s.variance - s₀.variance) + (1 - b2) * (g + g₀) * (g - g₀) := by
  simp only [scalarNativeStep]
  constructor <;> ring

def adamwOffsets (s s₀ : ScalarState) : Fin 3 → ℝ :=
  ![s.parameter - s₀.parameter, s.moment - s₀.moment, s.variance - s₀.variance]

/-- The same scalar gradient change enters all three state coordinates.
The matrix transports prior dependencies through the update. -/
theorem scalar_step_offset_eq (s s₀ : ScalarState)
    (b1 b2 eps decay rate g g₀ : ℝ) (hClock : s.clock = s₀.clock) (heps : 0 < eps)
    (hActual : 0 ≤ (b2 * s.variance + (1 - b2) * g ^ 2) / (1 - b2 ^ (s.clock + 1)))
    (hReference : 0 ≤ (b2 * s₀.variance + (1 - b2) * g₀ ^ 2) / (1 - b2 ^ (s.clock + 1)))
    (hRoots : 0 <
      Real.sqrt ((b2 * s.variance + (1 - b2) * g ^ 2) / (1 - b2 ^ (s.clock + 1))) +
      Real.sqrt ((b2 * s₀.variance + (1 - b2) * g₀ ^ 2) / (1 - b2 ^ (s.clock + 1)))) :
    let a := scalarNativeStep b1 b2 eps decay rate s g
    let c := scalarNativeStep b1 b2 eps decay rate s₀ g₀
    let d1 := 1 - b1 ^ (s.clock + 1)
    let d2 := 1 - b2 ^ (s.clock + 1)
    let r := Real.sqrt (a.variance / d2)
    let r₀ := Real.sqrt (c.variance / d2)
    let f₀ := (c.moment / d1) / (r₀ + eps)
    let momentScale := 1 / (d1 * (r + eps))
    let varianceScale := f₀ / (d2 * (r + r₀) * (r + eps))
    let mix1 := 1 - b1
    let mix2 := (1 - b2) * (g + g₀)
    let transition : Matrix (Fin 3) (Fin 3) ℝ :=
      !![1 + -(rate * decay), -(rate * momentScale * b1), rate * varianceScale * b2;
         0, b1, 0;
         0, 0, b2]
    let insertion : Fin 3 → ℝ :=
      ![rate * varianceScale * mix2 + -(rate * momentScale * mix1), mix1, mix2]
    adamwOffsets a c = transition.mulVec (adamwOffsets s s₀) + (g - g₀) • insertion := by
  have h := scalar_step_parameter_secant s s₀ b1 b2 eps decay rate g g₀ hClock heps
    hActual hReference hRoots
  have hs := scalar_step_buffer_differences s s₀ b1 b2 eps decay rate g g₀
  dsimp only at h hs ⊢
  funext i
  fin_cases i <;>
    simp [adamwOffsets, h, hs.1, hs.2] <;> ring

end Transformer.Rotate90.CapriMini
