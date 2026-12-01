module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# RMSNorm at the input to the projected FFN

Source: step 9 of “Normalization order and residual scaling matter” and the
FFN input and skip operands in
`experiments/rotate90_analytic/src/stacks/plain_projected.rs`.
The exact-real example toggles only bit 4 and uses the grid's width 32,
97 classes, and depth 32.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- With both activation-side normalizations off, normalizing the FFN input
divides the raw Down output by the input's RMSNorm divisor. The division
passes through Up, ReLU and Down at a shared layer input. -/
theorem projectedDown_ffnInput_eq {C H : Type*} [Fintype C] [Fintype H]
    {eps : ℝ} (heps : 0 < eps) (sites : ProjectedSites)
    (hpre : sites.beforeRelu = false) (hpost : sites.afterRelu = false)
    (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedDown eps { sites with ffnInput := true } w x =
      fun i => projectedDown eps { sites with ffnInput := false } w x i /
        Real.sqrt (eps + meanSquare x) := by
  let d := Real.sqrt (eps + meanSquare x)
  have hd : 0 ≤ d := (Real.sqrt_pos_of_pos (rmsNorm_radicand_pos heps x)).le
  have hup : dense w.up (rmsNorm eps x) = fun j => dense w.up x j / d := by
    funext j
    simp only [dense, rmsNorm, d, Finset.sum_div, div_mul_eq_mul_div]
  unfold projectedDown
  simp only [hpre, hpost, normAt_false]
  change dense w.down (fun j => max 0 (dense w.up (rmsNorm eps x) j)) =
    fun i => dense w.down (fun j => max 0 (dense w.up x j)) i / d
  rw [hup]
  have hrelu (z : ℝ) : max 0 (z / d) = max 0 z / d := by
    simpa only [zero_div] using max_div_div_right hd (0 : ℝ) z
  simp_rw [hrelu]
  funext i
  simp only [dense, Finset.sum_div, div_mul_eq_mul_div]

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)
private noncomputable def epsilon : ℝ := 1 / 100000

private def axis (channel : Width32) (amplitude : ℝ) (i : Width32) : ℝ :=
  if i = channel then amplitude else 0

private def rows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis left 2 else if q = 2 then axis right 2 else fun _ => 0

private def idle : ProjectedLayer Width32 (Fin 32) :=
  ⟨fun _ _ => 0, fun _ _ => 0⟩

private noncomputable def writer : ProjectedLayer Width32 (Fin 32) where
  up := fun i j => if j = 0 then axis left 1 i else 0
  down := fun j i => if j = 0 then axis right (1 / 2) i else 0

private noncomputable def layers := List.replicate 31 idle ++ [writer]

private noncomputable def branchSize (on : Bool) : ℝ :=
  if on then 1 / Real.sqrt (epsilon + 4 / 32) else 1

private theorem epsilon_pos : 0 < epsilon := by norm_num [epsilon]

private theorem input_meanSquare : meanSquare (axis left 2) = 4 / 32 := by
  unfold meanSquare
  rw [Finset.sum_eq_single left (fun j _ hj => by simp [axis, hj]) (by simp)]
  norm_num [axis, Fintype.card_prod, Fintype.card_fin]

private theorem writer_down : projectedDown epsilon {} writer (axis left 2) = axis right 1 := by
  have hup (j : Fin 32) : dense writer.up (axis left 2) j = if j = 0 then 2 else 0 := by
    by_cases hj : j = 0 <;> simp [dense, writer, axis, hj, mul_ite]
  unfold projectedDown
  simp only [normAt_false]
  funext i
  simp_rw [hup]
  by_cases hi : i = right <;> norm_num [dense, writer, axis, hi, mul_ite]

example :
    projectedDown epsilon { ffnInput := true } writer (axis left 2) =
      fun i => axis right 1 i / Real.sqrt (epsilon + 4 / 32) := by
  simpa only [writer_down, input_meanSquare] using
    projectedDown_ffnInput_eq epsilon_pos {} rfl rfl writer (axis left 2)

private theorem idle_prefix (on : Bool) (n : ℕ) :
    (List.replicate n idle).foldl
      (fun x w => projectedBlock epsilon 1 { ffnInput := on } w x) (axis left 2) =
        axis left 2 := by
  have hidle : projectedBlock epsilon 1 { ffnInput := on } idle (axis left 2) =
      axis left 2 := by
    funext i
    unfold projectedBlock projectedWrite projectedScaledWrite projectedDown
    simp [idle, dense]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private theorem active_block (on : Bool) :
    projectedBlock epsilon 1 { ffnInput := on } writer (axis left 2) =
      fun i => axis left 2 i + axis right (branchSize on) i := by
  cases on
  · simp [projectedBlock, projectedWrite, projectedScaledWrite, writer_down, branchSize]
  · unfold projectedBlock projectedWrite projectedScaledWrite
    simp only [normAt_false, one_mul]
    rw [projectedDown_ffnInput_eq epsilon_pos {} rfl rfl, writer_down, input_meanSquare]
    funext i
    by_cases hi : i = right <;> simp [axis, hi, branchSize]

private theorem witnessLogits (on : Bool) (q : Token97) :
    projectedLogits epsilon 1 { ffnInput := on } layers rows 0 1 q =
      if q = 0 then 4 else if q = 2 then 2 * branchSize on else 0 := by
  have hin : tiedInput rows 0 1 = axis left 2 := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [rows]
  have readAxis (state : Width32 → ℝ) (channel : Width32) :
      (∑ i, state i * axis channel 2 i) = state channel * 2 := by
    rw [Finset.sum_eq_single channel (fun i _ hi => by simp [axis, hi]) (by simp)]
    simp [axis]
  unfold projectedLogits projectedLastState
  simp only [normAt_false, hin, layers, List.foldl_append, idle_prefix, List.foldl_cons,
    List.foldl_nil, active_block, tiedReadout]
  by_cases h0 : q = 0
  · simp only [rows, ite_eq_left h0, readAxis]
    norm_num [axis, left, right]
  · by_cases h2 : q = 2
    · simp only [rows, ite_eq_right h0, ite_eq_left h2, readAxis]
      norm_num [axis, left, right]
      ring
    · simp [rows, h0, h2]

/-- With shared weights and unit gain, toggling only bit 4 can change the
unique predicted class from 0 to 2 in the width-32, depth-32 model. -/
theorem projectedLogits_ffnInput_changes_prediction :
    ∃ (stack : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ), stack.length = 32 ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) 1 {} stack E 0 1 q <
          projectedLogits (1 / 100000) 1 {} stack E 0 1 0) ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) 1 { ffnInput := true } stack E 0 1 q <
          projectedLogits (1 / 100000) 1 { ffnInput := true } stack E 0 1 2) := by
  refine ⟨layers, rows, by decide, ?_, ?_⟩
  · intro q hq
    change projectedLogits epsilon 1 { ffnInput := false } layers rows 0 1 q <
      projectedLogits epsilon 1 { ffnInput := false } layers rows 0 1 0
    rw [witnessLogits, witnessLogits]
    by_cases h2 : q = 2 <;> norm_num [hq, h2, branchSize]
  · intro q hq
    change projectedLogits epsilon 1 { ffnInput := true } layers rows 0 1 q <
      projectedLogits epsilon 1 { ffnInput := true } layers rows 0 1 2
    have hrad : 0 < epsilon + 4 / 32 := by norm_num [epsilon]
    have hsmall : Real.sqrt (epsilon + 4 / 32) < 1 / 2 :=
      (Real.sqrt_lt hrad.le (by norm_num)).2 (by norm_num [epsilon])
    have hlarge : 2 < branchSize true := by
      change 2 < 1 / Real.sqrt (epsilon + 4 / 32)
      apply (lt_div_iff₀ (Real.sqrt_pos_of_pos hrad)).2
      linarith only [hsmall]
    rw [witnessLogits, witnessLogits]
    by_cases h0 : q = 0 <;> simp [hq, h0] <;> linarith only [hlarge]

end Transformer.Rotate90.Scale
