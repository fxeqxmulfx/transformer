module

public import Transformer.Rotate90.CapriMicro.WeightScale

/-!
# Training Capri-norm from rescaled weights

Source: “Can we drop the √2 from Capri-norm’s embeddings?” in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`, and the Capri-micro
initializer `CapriMini.Projected.initialWeights`.

With epsilon zero, Capri-norm's logits ignore positive factors on the table, on Up and on Down
(`capriLogits_zero_blockScale`). AdamW from weights scaled by such factors is the scaled AdamW
run from the original weights, each coordinate's learning rate divided by its factor and its
decay and epsilon multiplied by it (`adamW_blockScale`). With one factor `c` for every weight,
the shared settings suffice (`adamW_uniformScale`). The Capri-micro initializer is `√2` times
the draw with variance `1 / width` for the table and Up and `1 / ffnWidth` for Down, the
fan-in of each matrix (`initialWeights_eq_sqrtTwo_fanIn`), so its run is `√2` times that
draw's run with the shared learning rate divided by `√2` and the shared decay and epsilon
multiplied by `√2` (`adamW_initialWeights_fanIn`). The equality needs RMSNorm epsilon zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale Grokking.AdamW
open CapriMini.Projected (coordinateOffset)

variable {pairs ffnWidth depth : ℕ+}

open scoped Classical in
/-- AdamW from weights scaled by `blockScale e u d` is that factor times AdamW from the
original weights, with each coordinate's learning rate divided by its factor and its decay and
epsilon multiplied by it. -/
theorem adamW_blockScale {e u d : ℝ} (he : 0 < e) (hu : 0 < u) (hd : 0 < d)
    (loss : ℕ → (Token → Token → Token → ℝ) → ℝ) (b1 b2 : ℝ)
    (eps decay : Coordinate pairs ffnWidth depth → ℝ)
    (rate : ℕ → Coordinate pairs ffnWidth depth → ℝ) (start : Weights pairs ffnWidth depth)
    (t : ℕ) (i : Coordinate pairs ffnWidth depth) :
    coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2 eps decay
        rate (fun j => blockScale e u d j * start j) t i =
      (coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2
        (fun j => blockScale e u d j * eps j) (fun j => blockScale e u d j * decay j)
        (fun n j => rate n j / blockScale e u d j) start t i).rescale (blockScale e u d i) :=
  coordinateRun_invariant
    (fun j => by rcases j with _ | ⟨_, _ | _⟩ <;> simp [blockScale, he, hu, hd])
    (fun n w => by rw [capriLogits_zero_blockScale he hu hd]) b1 b2 eps decay rate start t i

theorem blockScale_same (c : ℝ) :
    (blockScale c c c : Coordinate pairs ffnWidth depth → ℝ) = fun _ => c := by
  funext j
  rcases j with _ | ⟨_, _ | _⟩ <;> rfl

open scoped Classical in
/-- Scaling every weight by `c > 0` needs only the shared settings: learning rate divided by
`c`, decay and epsilon multiplied by `c`. -/
theorem adamW_uniformScale {c : ℝ} (hc : 0 < c) (loss : ℕ → (Token → Token → Token → ℝ) → ℝ)
    (b1 b2 eps decay : ℝ) (rate : ℕ → ℝ) (start : Weights pairs ffnWidth depth) (t : ℕ)
    (i : Coordinate pairs ffnWidth depth) :
    coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2
        (fun _ => eps) (fun _ => decay) (fun n _ => rate n) (fun j => c * start j) t i =
      (coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2
        (fun _ => c * eps) (fun _ => c * decay) (fun n _ => rate n / c) start t i).rescale c := by
  have h := adamW_blockScale hc hc hc loss b1 b2 (fun _ => eps) (fun _ => decay)
    (fun n _ => rate n) start t i
  simpa only [blockScale_same] using h

/-- Variance `1 / fan-in`: `1 / width` for the table and for Up, `1 / ffnWidth` for Down. -/
noncomputable def fanInVariance : Coordinate pairs ffnWidth depth → ℝ
  | .inl _ | .inr (_, .inl _) => 1 / (CapriMini.Paired.width pairs : ℝ)
  | .inr (_, .inr _) => 1 / ((ffnWidth : ℕ) : ℝ)

/-- The Capri-micro draws, seeds and offsets with variance `fanInVariance`. -/
noncomputable def fanInWeights (pairs ffnWidth depth : ℕ+) (seed : UInt32) :
    Weights pairs ffnWidth depth := fun i =>
  Reference.normalEntry (Reference.weightSeed seed) (coordinateOffset i) (fanInVariance i)

/-- The Capri-micro initializer is `√2` times the fan-in draw. -/
theorem initialWeights_eq_sqrtTwo_fanIn (seed : UInt32) :
    initialWeights pairs ffnWidth depth seed =
      fun j => Real.sqrt 2 * fanInWeights pairs ffnWidth depth seed j := by
  funext j
  have hvar : (CapriMini.Projected.initialVariance j : ℝ) = 2 * fanInVariance j := by
    rcases j with _ | ⟨_, _ | _⟩ <;>
      simp only [CapriMini.Projected.initialVariance, CapriMini.Paired.initialVariance,
        fanInVariance, NNReal.coe_div, NNReal.coe_ofNat, NNReal.coe_natCast] <;> ring
  simp only [initialWeights, CapriMini.Projected.initialWeights, fanInWeights,
    Reference.normalEntry, hvar, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  ring

open scoped Classical in
/-- The Capri-micro initializer trains, with epsilon zero, as `√2` times the fan-in draw whose
shared learning rate is divided by `√2` and whose shared decay and epsilon are multiplied by
`√2`. -/
theorem adamW_initialWeights_fanIn (seed : UInt32)
    (loss : ℕ → (Token → Token → Token → ℝ) → ℝ) (b1 b2 eps decay : ℝ) (rate : ℕ → ℝ)
    (t : ℕ) (i : Coordinate pairs ffnWidth depth) :
    coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2
        (fun _ => eps) (fun _ => decay) (fun n _ => rate n)
        (initialWeights pairs ffnWidth depth seed) t i =
      (coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2
        (fun _ => Real.sqrt 2 * eps) (fun _ => Real.sqrt 2 * decay)
        (fun n _ => rate n / Real.sqrt 2) (fanInWeights pairs ffnWidth depth seed) t i).rescale
          (Real.sqrt 2) := by
  rw [initialWeights_eq_sqrtTwo_fanIn]
  exact adamW_uniformScale (by positivity) loss b1 b2 eps decay rate _ t i

open scoped Classical in
example (t : ℕ) (i : Coordinate 16 32 8) :
    coordinateRun (fun n => partialDeriv fun w => (fun _ z => z 0 1 0) n (capriLogits 0 w))
        (9 / 10) (98 / 100) (fun _ => 1 / 10 ^ 8) (fun _ => 1 / 100) (fun _ _ => 1 / 20)
        (fun j => 2 * initialWeights 16 32 8 11 j) t i =
      (coordinateRun (fun n => partialDeriv fun w => (fun _ z => z 0 1 0) n (capriLogits 0 w))
        (9 / 10) (98 / 100) (fun _ => 2 * (1 / 10 ^ 8)) (fun _ => 2 * (1 / 100))
        (fun _ _ => 1 / 20 / 2) (initialWeights 16 32 8 11) t i).rescale 2 :=
  adamW_uniformScale two_pos (fun _ z => z 0 1 0) _ _ _ _ (fun _ => 1 / 20) _ t i

end Transformer.Rotate90.CapriMicro
