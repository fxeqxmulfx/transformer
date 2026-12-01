module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# RMSNorm between ReLU and Down

Source: step 11 of “Normalization order and residual scaling matter” and the
`BRANCH` placement in
`experiments/rotate90_analytic/src/stacks/plain_projected.rs`.
The exact-real example toggles only bit 32 and keeps Down RMSNorm on.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- At fixed input, bit 32 divides the raw Down output by the common
RMSNorm divisor of the ReLU activations. -/
theorem projectedDown_afterRelu_eq {C H : Type*} [Fintype C] [Fintype H]
    (eps : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    let pre := normAt eps sites.beforeRelu (dense w.up (normAt eps sites.ffnInput x))
    let act := fun j => max 0 (pre j)
    projectedDown eps { sites with afterRelu := true } w x =
      fun i => dense w.down act i / Real.sqrt (eps + meanSquare act) := by
  dsimp only
  funext i
  simp only [projectedDown, dense, normAt, ite_true, rmsNorm, Finset.sum_div,
    div_mul_eq_mul_div]

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)
private noncomputable def epsilon : ℝ := 1 / 100000

private def axis {I : Type*} [DecidableEq I] (channel : I) (a : ℝ) (i : I) : ℝ :=
  if i = channel then a else 0

private noncomputable def rows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis left (1 / 2) else if q = 2 then axis right (1 / 2) else fun _ => 0

private def sites (on : Bool) : ProjectedSites := { afterRelu := on, downOutput := true }
private def idle : ProjectedLayer Width32 (Fin 32) := ⟨fun _ _ => 0, fun _ _ => 0⟩

private noncomputable def writer : ProjectedLayer Width32 (Fin 32) where
  up := fun i j => if j = 0 then axis left 1 i else 0
  down := fun j i => if j = 0 then axis right (1 / 100) i else 0

private noncomputable def layers := List.replicate 31 idle ++ [writer]

private noncomputable def normalized (a : ℝ) : ℝ :=
  a / Real.sqrt (epsilon + a ^ 2 / 32)

private noncomputable def activeSize (on : Bool) : ℝ :=
  if on then normalized (1 / 2) else 1 / 2

private theorem axis_rmsNorm {I : Type*} [Fintype I] [DecidableEq I]
    (hcard : Fintype.card I = 32) (channel : I) (a : ℝ) :
    rmsNorm epsilon (axis channel a) = axis channel (normalized a) := by
  have hmean : meanSquare (axis channel a) = a ^ 2 / 32 := by
    unfold meanSquare
    rw [Finset.sum_eq_single channel (fun j _ hj => by simp [axis, hj]) (by simp)]
    norm_num [axis, hcard]
  funext i
  change axis channel a i / Real.sqrt (epsilon + meanSquare (axis channel a)) = _
  rw [hmean]
  by_cases hi : i = channel <;> simp [axis, hi, normalized]

private theorem idle_prefix (on : Bool) (n : ℕ) (x : Width32 → ℝ) :
    (List.replicate n idle).foldl (fun y w => projectedBlock epsilon (1 / 8) (sites on) w y) x = x := by
  have hidle : projectedBlock epsilon (1 / 8) (sites on) idle x = x := by
    funext i
    simp [projectedBlock, projectedWrite, projectedScaledWrite, projectedDown, sites, idle, dense,
      normAt, rmsNorm]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private theorem active_block (on : Bool) :
    projectedBlock epsilon (1 / 8) (sites on) writer (axis left (1 / 2)) =
      fun i => axis left (1 / 2) i + (1 / 8) * axis right (normalized (activeSize on / 100)) i := by
  have hup (j : Fin 32) : dense writer.up (axis left (1 / 2)) j = axis 0 (1 / 2) j := by
    by_cases hj : j = 0 <;> simp [dense, writer, axis, hj, mul_ite]
  have hact : (fun j => max 0 (dense writer.up (axis left (1 / 2)) j)) =
      axis (0 : Fin 32) (1 / 2) := by
    funext j
    rw [hup]
    by_cases hj : j = 0 <;> norm_num [axis, hj]
  have hnorm : normAt epsilon on (axis (0 : Fin 32) (1 / 2)) = axis 0 (activeSize on) := by
    cases on
    · rfl
    · exact axis_rmsNorm (by simp) 0 (1 / 2)
  have hdown : dense writer.down (axis 0 (activeSize on)) = axis right (activeSize on / 100) := by
    funext i
    by_cases hi : i = right <;> simp [dense, writer, axis, hi, mul_ite, div_eq_mul_inv]
  change (fun i => axis left (1 / 2) i + (1 / 8) * rmsNorm epsilon
    (dense writer.down (normAt epsilon on (fun j => max 0 (dense writer.up (axis left (1 / 2)) j)))) i)
      = _
  rw [hact, hnorm, hdown, axis_rmsNorm (by decide)]

private theorem witnessLogits (on : Bool) (q : Token97) :
    projectedLogits epsilon (1 / 8) (sites on) layers rows 0 1 q =
      if q = 0 then 1 / 4 else if q = 2 then (1 / 8) * normalized (activeSize on / 100) * (1 / 2)
      else 0 := by
  have hin : tiedInput rows 0 1 = axis left (1 / 2) := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [rows]
  have hlast : projectedLastState epsilon (1 / 8) (sites on) layers rows 0 1 =
      fun i => axis left (1 / 2) i + (1 / 8) * axis right (normalized (activeSize on / 100)) i := by
    change layers.foldl (fun x w => projectedBlock epsilon (1 / 8) (sites on) w x) (tiedInput rows 0 1) = _
    rw [hin]
    simp only [layers, List.foldl_append, idle_prefix, List.foldl_cons, List.foldl_nil, active_block]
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

private theorem normalized_four {a : ℝ} (ha : 0 ≤ a) :
    (normalized a < 4 ↔ a ^ 2 < 32 * epsilon) ∧
      (4 < normalized a ↔ 32 * epsilon < a ^ 2) := by
  have heps : 0 < epsilon := by norm_num [epsilon]
  have hp : 0 < epsilon + a ^ 2 / 32 := by positivity
  have hn : 0 ≤ normalized a := div_nonneg ha (Real.sqrt_nonneg _)
  have h4 : 0 ≤ (4 : ℝ) := by norm_num
  have hsq : normalized a ^ 2 = a ^ 2 / (epsilon + a ^ 2 / 32) := by
    simp only [normalized, div_pow, Real.sq_sqrt hp.le]
  constructor
  · rw [← sq_lt_sq₀ hn h4, hsq, div_lt_iff₀ hp]
    constructor <;> intro h <;> nlinarith only [h]
  · rw [← sq_lt_sq₀ h4 hn, hsq, lt_div_iff₀ hp]
    constructor <;> intro h <;> nlinarith only [h]

/-- At fixed weights in a width-32, depth-32 model, switching on bit 32
can change the unique prediction from class 0 to class 2 even with the
same Down-output RMSNorm and the same gain 1/8. -/
theorem projectedLogits_afterRelu_changes_prediction :
    ∃ (stack : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ), stack.length = 32 ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) (1 / 8) { downOutput := true } stack E 0 1 q <
          projectedLogits (1 / 100000) (1 / 8) { downOutput := true } stack E 0 1 0) ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) (1 / 8) { afterRelu := true, downOutput := true } stack E 0 1 q <
          projectedLogits (1 / 100000) (1 / 8) { afterRelu := true, downOutput := true } stack E 0 1 2) := by
  refine ⟨layers, rows, by decide, ?_, ?_⟩
  · intro q hq
    change projectedLogits epsilon (1 / 8) (sites false) layers rows 0 1 q <
      projectedLogits epsilon (1 / 8) (sites false) layers rows 0 1 0
    have hoff : normalized ((1 / 2) / 100) < 4 :=
      (normalized_four (by norm_num)).1.mpr (by norm_num [epsilon])
    rw [witnessLogits, witnessLogits]
    by_cases h2 : q = 2
    · simp [h2, activeSize]
      linarith only [hoff]
    · norm_num [hq, h2]
  · intro q hq
    change projectedLogits epsilon (1 / 8) (sites true) layers rows 0 1 q <
      projectedLogits epsilon (1 / 8) (sites true) layers rows 0 1 2
    have hact : 4 < normalized (1 / 2) :=
      (normalized_four (by norm_num)).2.mpr (by norm_num [epsilon])
    have hpos : 0 ≤ normalized (1 / 2) / 100 := by linarith only [hact]
    have hlarge : 32 * epsilon < (normalized (1 / 2) / 100) ^ 2 := calc
      _ < (1 / 25 : ℝ) ^ 2 := by norm_num [epsilon]
      _ < _ := (sq_lt_sq₀ (by norm_num) hpos).2 (by linarith only [hact])
    have hon := (normalized_four hpos).2.mpr hlarge
    rw [witnessLogits, witnessLogits]
    by_cases h0 : q = 0 <;> simp [hq, h0, activeSize] <;> linarith only [hon]

end Transformer.Rotate90.Scale
