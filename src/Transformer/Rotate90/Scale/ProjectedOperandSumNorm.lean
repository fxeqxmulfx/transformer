module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# RMSNorm of the combined operand input

Source: step 10 of “Normalization order and residual scaling matter” and
`Projected::embedding` in
`experiments/rotate90_analytic/src/stacks/plain_projected.rs`.
The exact-real model toggles only the normalization after the operand
sum. The example keeps Down-output RMSNorm on.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Bit 2048 changes the starting state of the same stack. It applies
RMSNorm once to the sum after the denominator quarter-turn. -/
theorem projectedLastState_operandSum_pair {K H V : Type*} [Fintype K] [Fintype H]
    (eps gain : ℝ) (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) :
    let rows := fun q => normAt eps sites.embeddingRows (E q)
    let x := tiedInput rows a b
    let step := fun h w => projectedBlock eps gain sites w h
    projectedLastState eps gain { sites with operandSum := false } layers E a b =
        layers.foldl step x ∧
      projectedLastState eps gain { sites with operandSum := true } layers E a b =
        layers.foldl step (rmsNorm eps x) :=
  ⟨rfl, rfl⟩

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)
private noncomputable def epsilon : ℝ := 1 / 100000

private def axis (channel : Width32) (amplitude : ℝ) (i : Width32) : ℝ :=
  if i = channel then amplitude else 0

private noncomputable def rows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis left (1 / 2) else if q = 2 then axis right (1 / 2) else fun _ => 0

private def sites (on : Bool) : ProjectedSites := { operandSum := on, downOutput := true }

private def idle : ProjectedLayer Width32 (Fin 32) := ⟨fun _ _ => 0, fun _ _ => 0⟩

private def writer : ProjectedLayer Width32 (Fin 32) where
  up := fun i j => if j = 0 then axis left 1 i else 0
  down := fun j i => if j = 0 then axis right 1 i else 0

private def layers := List.replicate 31 idle ++ [writer]

private noncomputable def normalized (a : ℝ) : ℝ :=
  a / Real.sqrt (epsilon + a ^ 2 / 32)

private noncomputable def inputSize (on : Bool) : ℝ :=
  if on then normalized (1 / 2) else 1 / 2

private theorem axis_rmsNorm (channel : Width32) (a : ℝ) :
    rmsNorm epsilon (axis channel a) = axis channel (normalized a) := by
  have hmean : meanSquare (axis channel a) = a ^ 2 / 32 := by
    unfold meanSquare
    rw [Finset.sum_eq_single channel (fun j _ hj => by simp [axis, hj]) (by simp)]
    norm_num [axis, Fintype.card_prod, Fintype.card_fin]
  funext i
  change axis channel a i / Real.sqrt (epsilon + meanSquare (axis channel a)) = _
  rw [hmean]
  by_cases hi : i = channel <;> simp [axis, hi, normalized]

private theorem idle_prefix (on : Bool) (n : ℕ) (x : Width32 → ℝ) :
    (List.replicate n idle).foldl (fun y w => projectedBlock epsilon (1 / 8) (sites on) w y) x =
      x := by
  have hidle : projectedBlock epsilon (1 / 8) (sites on) idle x = x := by
    funext i
    simp [projectedBlock, projectedWrite, projectedScaledWrite, projectedDown, sites, idle, dense,
      normAt, rmsNorm]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private theorem active_block (on : Bool) (a : ℝ) (ha : 0 ≤ a) :
    projectedBlock epsilon (1 / 8) (sites on) writer (axis left a) =
      fun i => axis left a i + (1 / 8) * axis right (normalized a) i := by
  have hup (j : Fin 32) : dense writer.up (axis left a) j = if j = 0 then a else 0 := by
    by_cases hj : j = 0 <;> simp [dense, writer, axis, hj, mul_ite]
  have hdown : projectedDown epsilon (sites on) writer (axis left a) = axis right a := by
    change dense writer.down (fun j => max 0 (dense writer.up (axis left a) j)) = _
    funext i
    simp_rw [hup]
    by_cases hi : i = right <;> simp [dense, writer, axis, hi, mul_ite, max_eq_right ha]
  change (fun i => axis left a i +
    (1 / 8) * rmsNorm epsilon (projectedDown epsilon (sites on) writer (axis left a)) i) = _
  rw [hdown, axis_rmsNorm]

private theorem witnessLogits (on : Bool) (q : Token97) :
    projectedLogits epsilon (1 / 8) (sites on) layers rows 0 1 q =
      if q = 0 then inputSize on * (1 / 2)
      else if q = 2 then (1 / 8) * normalized (inputSize on) * (1 / 2) else 0 := by
  have hin : tiedInput rows 0 1 = axis left (1 / 2) := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [rows]
  have hx : normAt epsilon on (tiedInput rows 0 1) = axis left (inputSize on) := by
    rw [hin]
    cases on
    · rfl
    · exact axis_rmsNorm left (1 / 2)
  have hpos : 0 ≤ inputSize on := by
    cases on
    · change 0 ≤ (1 / 2 : ℝ)
      norm_num
    · change 0 ≤ normalized (1 / 2)
      unfold normalized epsilon
      positivity
  have hlast : projectedLastState epsilon (1 / 8) (sites on) layers rows 0 1 =
      fun i => axis left (inputSize on) i + (1 / 8) * axis right (normalized (inputSize on)) i := by
    change layers.foldl (fun x w => projectedBlock epsilon (1 / 8) (sites on) w x)
      (normAt epsilon on (tiedInput rows 0 1)) = _
    rw [hx]
    simp only [layers, List.foldl_append, idle_prefix, List.foldl_cons, List.foldl_nil,
      active_block on _ hpos]
  have readAxis (state : Width32 → ℝ) (channel : Width32) :
      (∑ i, state i * axis channel (1 / 2) i) = state channel * (1 / 2) := by
    rw [Finset.sum_eq_single channel (fun i _ hi => by simp [axis, hi]) (by simp)]
    simp [axis]
  change tiedReadout rows (projectedLastState epsilon (1 / 8) (sites on) layers rows 0 1) q = _
  rw [hlast]
  unfold tiedReadout
  by_cases h0 : q = 0
  · simp only [rows, ite_eq_left h0, readAxis]
    norm_num [axis, left, right]
  · by_cases h2 : q = 2
    · simp only [rows, ite_eq_right h0, ite_eq_left h2, readAxis]
      norm_num [axis, left, right]
    · simp [rows, h0, h2]

private theorem normalized_half_gt_four : 4 < normalized (1 / 2) := by
  have hrad : 0 < epsilon + (1 / 2 : ℝ) ^ 2 / 32 := by norm_num [epsilon]
  have hsmall : Real.sqrt (epsilon + (1 / 2 : ℝ) ^ 2 / 32) < 1 / 8 :=
    (Real.sqrt_lt hrad.le (by norm_num)).2 (by norm_num [epsilon])
  unfold normalized
  apply (lt_div_iff₀ (Real.sqrt_pos_of_pos hrad)).2
  linarith only [hsmall]

private theorem normalized_lt_eight (a : ℝ) (ha : 0 ≤ a) : normalized a < 8 := by
  have heps : 0 < epsilon := by norm_num [epsilon]
  have hrad : 0 < epsilon + a ^ 2 / 32 := by positivity
  have hroot : a / 8 < Real.sqrt (epsilon + a ^ 2 / 32) :=
    (Real.lt_sqrt (by positivity)).2 (by nlinarith only [sq_nonneg a, heps])
  unfold normalized
  apply (div_lt_iff₀ (Real.sqrt_pos_of_pos hrad)).2
  linarith only [hroot]

/-- At fixed weights, bit 2048 can change the unique prediction from
class 2 to class 0. This width-32, depth-32 example uses the depth gain
1/8 and holds Down-output RMSNorm on. -/
theorem projectedLogits_operandSum_changes_prediction :
    ∃ (stack : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ), stack.length = 32 ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) (1 / 8) { downOutput := true } stack E 0 1 q <
          projectedLogits (1 / 100000) (1 / 8) { downOutput := true } stack E 0 1 2) ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) (1 / 8) { operandSum := true, downOutput := true }
          stack E 0 1 q <
          projectedLogits (1 / 100000) (1 / 8) { operandSum := true, downOutput := true }
            stack E 0 1 0) := by
  refine ⟨layers, rows, by decide, ?_, ?_⟩
  · intro q hq
    change projectedLogits epsilon (1 / 8) (sites false) layers rows 0 1 q <
      projectedLogits epsilon (1 / 8) (sites false) layers rows 0 1 2
    rw [witnessLogits, witnessLogits]
    by_cases h0 : q = 0 <;> simp [h0, hq, inputSize] <;>
      linarith only [normalized_half_gt_four]
  · intro q hq
    change projectedLogits epsilon (1 / 8) (sites true) layers rows 0 1 q <
      projectedLogits epsilon (1 / 8) (sites true) layers rows 0 1 0
    have hbound := normalized_lt_eight _ (by linarith only [normalized_half_gt_four] :
      0 ≤ normalized (1 / 2))
    rw [witnessLogits, witnessLogits]
    by_cases h2 : q = 2 <;> simp [h2, hq, inputSize] <;>
      linarith only [hbound, normalized_half_gt_four]

end Transformer.Rotate90.Scale
