module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# Fixed-weight prediction changes in the projected ReLU grid

Source: the width-32 ReLU grid in “Normalization across the projected FFN”
in the experiment README and the forward equations in
`src/stacks/plain_projected.rs` and `src/stacks/plain.rs`. The witness has
one nonzero write in a depth-32 model with the 97-token tied readout.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)

private def axis (channel : Width32) (i : Width32) : ℝ := if i = channel then 1 else 0

private def exampleRows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis left else if q = 2 then axis right else fun _ => 0

private def idle : ProjectedLayer Width32 (Fin 32) := ⟨fun _ _ => 0, fun _ _ => 0⟩

private def active : ProjectedLayer Width32 (Fin 32) where
  up := fun i j => if j = 0 then axis left i else 0
  down := fun j i => if j = 0 then 2 * axis right i else 0

private def exampleLayers := List.replicate 31 idle ++ [active]

private theorem idle_prefix (eps gain : ℝ) (afterScale : Bool) (n : ℕ) (x : Width32 → ℝ) :
    (List.replicate n idle).foldl
      (fun y w => projectedBlock eps gain { afterScale := afterScale } w y) x = x := by
  have hidle : projectedBlock eps gain { afterScale := afterScale } idle x = x := by
    funext i
    cases afterScale <;> simp [projectedBlock, projectedWrite, normAt, idle, dense, rmsNorm]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private noncomputable def witnessWrite (gain : ℝ) (j : Width32) : ℝ :=
  gain * (2 * axis right j)

private theorem active_state (eps gain : ℝ) (afterScale : Bool) (i : Width32) :
    projectedBlock eps gain { afterScale := afterScale } active (axis left) i =
      axis left i + normAt eps afterScale (witnessWrite gain) i := by
  have hup (j : Fin 32) : dense active.up (axis left) j = if j = 0 then 1 else 0 := by
    by_cases hj : j = 0 <;> simp [dense, active, axis, hj, mul_ite]
  have hdown (k : Width32) : dense active.down (fun j => max 0 (dense active.up (axis left) j)) k =
      2 * axis right k := by
    simp_rw [hup]
    simp [dense, active, mul_ite]
  unfold witnessWrite
  simp only [projectedBlock, projectedWrite, normAt, Bool.false_eq_true, ite_false, hdown]

private theorem witnessWrite_meanSquare (gain : ℝ) :
    meanSquare (witnessWrite gain) = (2 * gain) ^ 2 / 32 := by
  unfold meanSquare
  rw [Finset.sum_eq_single right (fun j _ hj => by simp [witnessWrite, axis, hj]) (by simp)]
  norm_num [witnessWrite, axis, Fintype.card_prod, Fintype.card_fin]
  ring

/-- Exact logits of the width-32, depth-32 witness with one active write. -/
private theorem exampleLogits (eps gain : ℝ) (afterScale : Bool) (q : Token97) :
    projectedLogits eps gain { afterScale := afterScale } exampleLayers exampleRows 0 1 q =
      if q = 0 then 1 else if q = 2 then
        (if afterScale then (2 * gain) / Real.sqrt (eps + (2 * gain) ^ 2 / 32) else 2 * gain)
      else 0 := by
  have hin : tiedInput exampleRows 0 1 = axis left := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [exampleRows]
  have readAxis (state : Width32 → ℝ) (channel : Width32) :
      (∑ i, state i * axis channel i) = state channel := by
    rw [Finset.sum_eq_single channel (fun i _ hi => by simp [axis, hi]) (by simp)]
    simp [axis]
  have hleft : normAt eps afterScale (witnessWrite gain) left = 0 := by
    cases afterScale <;> simp [normAt, rmsNorm, witnessWrite, axis, left, right]
  have hright : normAt eps afterScale (witnessWrite gain) right =
      (if afterScale then (2 * gain) / Real.sqrt (eps + (2 * gain) ^ 2 / 32) else 2 * gain) := by
    have hvalue : witnessWrite gain right = 2 * gain := by simp [witnessWrite, axis, mul_comm]
    cases afterScale <;> simp [normAt, rmsNorm, witnessWrite_meanSquare, hvalue]
  unfold projectedLogits
  simp only [normAt, Bool.false_eq_true, ite_false, hin, exampleLayers, List.foldl_append,
    idle_prefix, List.foldl_cons, List.foldl_nil, tiedReadout, active_state]
  by_cases h0 : q = 0
  · simp only [exampleRows, ite_eq_left h0, readAxis]
    change 1 + normAt eps afterScale (witnessWrite gain) left = 1
    rw [hleft, add_zero]
  · by_cases h2 : q = 2
    · simp only [exampleRows, ite_eq_right h0, ite_eq_left h2, readAxis]
      change 0 + normAt eps afterScale (witnessWrite gain) right = _
      rw [zero_add, hright]
    · simp [exampleRows, h0, h2]

private theorem depth32_sqrt : Real.sqrt 64 = 8 := by
  rw [show (64 : ℝ) = 8 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-- At fixed weights, toggling only the scale changes the unique predicted
class in the full depth-32 grid model. It is class 0 with scale and class 2
without it. The witness uses the width-32, 97-token tied embedding. -/
theorem projectedLogits_scale_changes_prediction :
    ∃ (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ),
      layers.length = 32 ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} layers E 0 1 q <
          projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} layers E 0 1 0) ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) 1 {} layers E 0 1 q <
          projectedLogits (1 / 100000) 1 {} layers E 0 1 2) := by
  refine ⟨exampleLayers, exampleRows, by decide, ?_, ?_⟩
  · intro q hq
    rw [exampleLogits, exampleLogits]
    by_cases h2 : q = 2 <;> norm_num [hq, h2, depth32_sqrt]
  · intro q hq
    rw [exampleLogits, exampleLogits]
    by_cases h0 : q = 0 <;> norm_num [h0, hq]

/-- With scale fixed at the depth-32 value and with shared weights, bit
8192 can change the unique predicted class of the width-32 model.
It changes the winner from class 0 to class 2 on the witness input. -/
theorem projectedLogits_afterScale_changes_prediction :
    ∃ (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ),
      layers.length = 32 ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} layers E 0 1 q <
          projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} layers E 0 1 0) ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) (1 / Real.sqrt 64) { afterScale := true } layers E 0 1 q <
          projectedLogits (1 / 100000) (1 / Real.sqrt 64) { afterScale := true } layers E 0 1 2) := by
  refine ⟨exampleLayers, exampleRows, by decide, ?_, ?_⟩
  · intro q hq
    rw [exampleLogits, exampleLogits]
    by_cases h2 : q = 2 <;> norm_num [hq, h2, depth32_sqrt]
  · intro q hq
    rw [exampleLogits, exampleLogits]
    have hwin : 1 < (2 * (1 / Real.sqrt 64)) /
        Real.sqrt ((1 / 100000 : ℝ) + (2 * (1 / Real.sqrt 64)) ^ 2 / 32) := by
      rw [depth32_sqrt, lt_div_iff₀ (by positivity), one_mul, Real.sqrt_lt' (by positivity)]
      norm_num
    by_cases h0 : q = 0
    · simpa [h0] using hwin
    · simpa [h0, hq] using (zero_lt_one.trans hwin)

example :
    projectedLogits (1 / 100000) 1 {}
        (exampleLayers.map (ProjectedLayer.scaleDown (1 / Real.sqrt 64))) exampleRows 0 1 =
      projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} exampleLayers exampleRows 0 1 :=
  projectedLogits_scaleDown _ _ {} rfl _ _ _ _

end Transformer.Rotate90.Scale
