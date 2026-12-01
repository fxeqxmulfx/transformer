module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# RMSNorm of the shared embedding rows

Source: the shared-embedding projected ReLU grid in the experiment README,
and the operand reads and tied class rows in
`experiments/rotate90_analytic/src/stacks/plain.rs`. Bits 0, 1 and 7
switch together in that grid. Each occurrence uses its own row's divisor.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Normalizing the tied class rows divides each score by its own row's
RMSNorm divisor, even at a fixed hidden state. -/
theorem tiedReadout_rowsRmsNorm_eq {C V : Type*} [Fintype C]
    (eps : ℝ) (E : V → C → ℝ) (h : C → ℝ) (q : V) :
    tiedReadout (fun j => rmsNorm eps (E j)) h q =
      tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) := by
  simp only [tiedReadout, rmsNorm, ← mul_div_assoc, Finset.sum_div]

/-- With the shared switch on, the stack starts from the sum of the two
individually normalized operand reads, with the usual denominator quarter-turn. -/
theorem projectedLastState_embeddingRows_eq {K H V : Type*} [Fintype K] [Fintype H]
    (eps gain : ℝ) (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) :
    let selected := { sites with embeddingRows := true }
    let numerator := rmsNorm eps (E a)
    let denominator := rotate90 (rmsNorm eps (E b))
    projectedLastState eps gain selected layers E a b =
      layers.foldl (fun h w => projectedBlock eps gain selected w h)
        (normAt eps sites.operandSum (fun i => numerator i + denominator i)) := rfl

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)
private noncomputable def epsilon : ℝ := 1 / 100000
private def axis (amplitude : ℝ) (i : Width32) : ℝ := if i = left then amplitude else 0
private def rowTwo (i : Width32) : ℝ := if i = left ∨ i = right then 3 else 0
private def rows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis 2 else if q = 2 then rowTwo else fun _ => 0

private def idle : ProjectedLayer Width32 (Fin 32) := ⟨fun _ _ => 0, fun _ _ => 0⟩
private def layers := List.replicate 32 idle

private noncomputable def firstValue (on : Bool) : ℝ :=
  if on then 2 / Real.sqrt (epsilon + 4 / 32) else 2
private noncomputable def secondValue (on : Bool) : ℝ :=
  if on then 3 / Real.sqrt (epsilon + 18 / 32) else 3

private theorem first_meanSquare : meanSquare (axis 2) = 4 / 32 := by
  unfold meanSquare
  rw [Finset.sum_eq_single left (fun j _ hj => by simp [axis, hj]) (by simp)]
  norm_num [axis, Fintype.card_prod, Fintype.card_fin]

private theorem second_meanSquare : meanSquare rowTwo = 18 / 32 := by
  have h : (fun i => rowTwo i ^ 2) =
      fun i => (if i = left then (9 : ℝ) else 0) + (if i = right then 9 else 0) := by
    funext i
    by_cases hl : i = left
    · subst i
      norm_num [rowTwo, left, right]
    · by_cases hr : i = right
      · subst i
        norm_num [rowTwo, left, right]
      · norm_num [rowTwo, hl, hr]
  unfold meanSquare
  rw [h, Finset.sum_add_distrib]
  norm_num [Fintype.card_prod, Fintype.card_fin]

private theorem read_first (on : Bool) : normAt epsilon on (axis 2) = axis (firstValue on) := by
  cases on
  · rfl
  · funext i
    change axis 2 i / Real.sqrt (epsilon + meanSquare (axis 2)) = _
    rw [first_meanSquare]
    by_cases hi : i = left <;> simp [axis, firstValue, hi]

private theorem read_second (on : Bool) : normAt epsilon on rowTwo left = secondValue on := by
  cases on
  · norm_num [rowTwo, secondValue]
  · change rowTwo left / Real.sqrt (epsilon + meanSquare rowTwo) = _
    rw [second_meanSquare]
    norm_num [rowTwo, secondValue]

private theorem read_zero (on : Bool) :
    normAt epsilon on (fun _ : Width32 => 0) = fun _ => 0 := by
  funext i
  cases on <;> simp [normAt, rmsNorm]

private theorem idle_stack (on : Bool) (n : ℕ) (x : Width32 → ℝ) :
    (List.replicate n idle).foldl
      (fun y w => projectedBlock epsilon 1 { embeddingRows := on } w y) x = x := by
  have hidle : projectedBlock epsilon 1 { embeddingRows := on } idle x = x := by
    funext i
    unfold projectedBlock projectedWrite projectedScaledWrite projectedDown
    simp [idle, dense]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private theorem witnessLogits (on : Bool) (q : Token97) :
    projectedLogits epsilon 1 { embeddingRows := on } layers rows 0 1 q =
      firstValue on * (if q = 0 then firstValue on else if q = 2 then secondValue on else 0) := by
  have hin : tiedInput (fun j => normAt epsilon on (rows j)) 0 1 = axis (firstValue on) := by
    funext i
    unfold tiedInput
    change normAt epsilon on (rows 0) i + rotate90 (normAt epsilon on (rows 1)) i = _
    rw [show rows 0 = axis 2 by simp [rows], show rows 1 = (fun _ => 0) by norm_num [rows],
      read_first, read_zero]
    simp [rotate90]
  have hrow : normAt epsilon on (rows q) left =
      if q = 0 then firstValue on else if q = 2 then secondValue on else 0 := by
    by_cases h0 : q = 0
    · simp [rows, h0, read_first, axis]
    · by_cases h2 : q = 2
      · simp [rows, h2, read_second]
      · simp [rows, h0, h2, read_zero]
  unfold projectedLogits projectedLastState
  simp only [normAt_false, hin, layers, idle_stack, tiedReadout]
  rw [Finset.sum_eq_single left (fun i _ hi => by simp [axis, hi]) (by simp)]
  rw [hrow]
  simp [axis]

private theorem normalized_order : secondValue true < firstValue true := by
  have ha : 0 < epsilon + 4 / 32 := by norm_num [epsilon]
  have hb : 0 < epsilon + 18 / 32 := by norm_num [epsilon]
  change 3 / Real.sqrt (epsilon + 18 / 32) < 2 / Real.sqrt (epsilon + 4 / 32)
  apply (div_lt_div_iff₀ (Real.sqrt_pos_of_pos hb) (Real.sqrt_pos_of_pos ha)).2
  apply (sq_lt_sq₀ (by positivity) (by positivity)).1
  rw [mul_pow, mul_pow, Real.sq_sqrt ha.le, Real.sq_sqrt hb.le]
  norm_num [epsilon]

/-- With fixed weights in a width-32, depth-32 projected model, changing
only the shared row switch can change the unique prediction from token 2 to 0. -/
theorem projectedLogits_embeddingRows_changes_prediction :
    ∃ (stack : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ), stack.length = 32 ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) 1 {} stack E 0 1 q <
          projectedLogits (1 / 100000) 1 {} stack E 0 1 2) ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) 1 { embeddingRows := true } stack E 0 1 q <
          projectedLogits (1 / 100000) 1 { embeddingRows := true } stack E 0 1 0) := by
  refine ⟨layers, rows, by decide, ?_, ?_⟩
  · intro q hq
    change projectedLogits epsilon 1 { embeddingRows := false } layers rows 0 1 q <
      projectedLogits epsilon 1 { embeddingRows := false } layers rows 0 1 2
    rw [witnessLogits, witnessLogits]
    by_cases h0 : q = 0 <;> norm_num [h0, hq, firstValue, secondValue]
  · intro q hq
    change projectedLogits epsilon 1 { embeddingRows := true } layers rows 0 1 q <
      projectedLogits epsilon 1 { embeddingRows := true } layers rows 0 1 0
    have hp : 0 < firstValue true := by
      unfold firstValue
      simp only [ite_true]
      have hε : 0 < epsilon := by norm_num [epsilon]
      positivity
    rw [witnessLogits, witnessLogits, mul_lt_mul_iff_of_pos_left hp]
    by_cases h2 : q = 2
    · simpa [hq, h2] using normalized_order
    · simpa [hq, h2] using hp

end Transformer.Rotate90.Scale
