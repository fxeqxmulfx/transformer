module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# The skip RMSNorm in the projected ReLU grid

Source: “Normalization across the projected FFN” in
`experiments/rotate90_analytic/README.md` and the skip branch in that experiment's
`src/stacks/plain_projected.rs` and `src/stacks/program.rs`.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- At a common layer input, bit 8 changes the sum only by a multiple of that
input. The FFN write and the optional normalization of the sum are shared. -/
theorem projectedBlock_skip_eq {C H : Type*} [Fintype C] [Fintype H]
    (eps gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain { sites with skip := true } w x =
      normAt eps sites.afterAddition (fun i => x i + projectedWrite eps gain sites w x i +
        ((Real.sqrt (eps + meanSquare x))⁻¹ - 1) * x i) := by
  change normAt eps sites.afterAddition
    (fun i => x i / Real.sqrt (eps + meanSquare x) + projectedWrite eps gain sites w x i) = _
  congr 1
  funext i
  rw [div_eq_mul_inv]
  ring

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)
private noncomputable def epsilon : ℝ := 1 / 100000
private noncomputable def size : ℝ := Real.sqrt (32 * (1 - epsilon))

private def axis (channel : Width32) (amplitude : ℝ) (i : Width32) : ℝ :=
  if i = channel then amplitude else 0

private def writer (target : Width32) (coefficient : ℝ) : ProjectedLayer Width32 (Fin 32) where
  up := fun i j => if j = 0 then axis left 1 i else 0
  down := fun j i => if j = 0 then axis target coefficient i else 0

private noncomputable def rows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis left size else if q = 2 then axis right size else fun _ => 0

private noncomputable def layers :=
  List.replicate 30 (writer left 0) ++ [writer left 1, writer right (3 / 4)]

private noncomputable def skipSize (amplitude : ℝ) (on : Bool) :=
  if on then amplitude / Real.sqrt (epsilon + amplitude ^ 2 / 32) else amplitude

private theorem axis_meanSquare (channel : Width32) (amplitude : ℝ) :
    meanSquare (axis channel amplitude) = amplitude ^ 2 / 32 := by
  unfold meanSquare
  rw [Finset.sum_eq_single channel (fun j _ hj => by simp [axis, hj]) (by simp)]
  norm_num [axis, Fintype.card_prod, Fintype.card_fin]

private theorem normAt_axis (channel : Width32) (amplitude : ℝ) (on : Bool) :
    normAt epsilon on (axis channel amplitude) = axis channel (skipSize amplitude on) := by
  cases on
  · rfl
  · funext i
    change axis channel amplitude i / Real.sqrt (epsilon + meanSquare (axis channel amplitude)) = _
    rw [axis_meanSquare]
    by_cases hi : i = channel <;> simp [hi, axis, skipSize]

private theorem block_axis (target : Width32) (coefficient amplitude : ℝ) (on : Bool)
    (ha : 0 ≤ amplitude) :
    projectedBlock epsilon 1 { skip := on } (writer target coefficient) (axis left amplitude) =
      fun i => axis left (skipSize amplitude on) i + axis target (amplitude * coefficient) i := by
  have hup (j : Fin 32) :
      dense (writer target coefficient).up (axis left amplitude) j =
        if j = 0 then amplitude else 0 := by
    by_cases hj : j = 0 <;> simp [dense, writer, axis, hj, mul_ite]
  have hdown : dense (writer target coefficient).down
      (fun j => max 0 (dense (writer target coefficient).up (axis left amplitude) j)) =
      axis target (amplitude * coefficient) := by
    funext i
    simp_rw [hup]
    by_cases hi : i = target <;> simp [dense, writer, axis, hi, mul_ite, max_eq_right ha]
  unfold projectedBlock projectedWrite projectedScaledWrite projectedDown
  simp only [normAt_false, hdown, normAt_axis, one_mul]

private theorem size_pos : 0 < size := by
  unfold size epsilon
  positivity

private theorem size_at_fixed_point : epsilon + size ^ 2 / 32 = 1 := by
  unfold size
  rw [Real.sq_sqrt (by norm_num [epsilon])]
  ring

private theorem skipSize_fixed (on : Bool) : skipSize size on = size := by
  cases on <;> simp [skipSize, size_at_fixed_point]

private theorem idle_prefix (on : Bool) (n : ℕ) :
    (List.replicate n (writer left 0)).foldl (fun x w => projectedBlock epsilon 1 { skip := on } w x)
      (axis left size) = axis left size := by
  have hidle :
      projectedBlock epsilon 1 { skip := on } (writer left 0) (axis left size) = axis left size := by
    rw [block_axis _ _ _ _ size_pos.le, skipSize_fixed, mul_zero]
    funext i
    simp [axis]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private theorem double_state (on : Bool) :
    projectedBlock epsilon 1 { skip := on } (writer left 1) (axis left size) =
      axis left (2 * size) := by
  rw [block_axis _ _ _ _ size_pos.le, skipSize_fixed, mul_one]
  funext i
  by_cases hi : i = left <;> simp [axis, hi, two_mul]

private theorem witnessLogits (on : Bool) (q : Token97) :
    projectedLogits epsilon 1 { skip := on } layers rows 0 1 q =
      if q = 0 then skipSize (2 * size) on * size else
        if q = 2 then (2 * size * (3 / 4)) * size else 0 := by
  have hin : tiedInput rows 0 1 = axis left size := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [rows]
  have readAxis (state : Width32 → ℝ) (channel : Width32) :
      (∑ i, state i * axis channel size i) = state channel * size := by
    rw [Finset.sum_eq_single channel (fun i _ hi => by simp [axis, hi]) (by simp)]
    simp [axis]
  have hsize := size_pos
  have hlast := block_axis right (3 / 4) (2 * size) on (by positivity)
  unfold projectedLogits projectedLastState
  simp only [normAt_false, hin, layers, List.foldl_append, idle_prefix, List.foldl_cons,
    List.foldl_nil, double_state, hlast, tiedReadout]
  by_cases h0 : q = 0
  · simp only [rows, ite_eq_left h0, readAxis]
    norm_num [axis, left, right]
  · by_cases h2 : q = 2
    · simp only [rows, ite_eq_right h0, ite_eq_left h2, readAxis]
      norm_num [axis, left, right]
    · simp [rows, h0, h2]

/-- With shared weights, input and unit gain, toggling only bit 8 can
change the unique predicted class from 0 to 2 in the width-32,
depth-32 model of the projected grid. -/
theorem projectedLogits_skip_changes_prediction :
    ∃ (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ),
      layers.length = 32 ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) 1 {} layers E 0 1 q <
          projectedLogits (1 / 100000) 1 {} layers E 0 1 0) ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) 1 { skip := true } layers E 0 1 q <
          projectedLogits (1 / 100000) 1 { skip := true } layers E 0 1 2) := by
  refine ⟨layers, rows, by decide, ?_, ?_⟩
  · change ∀ q : Token97, q ≠ 0 →
      projectedLogits epsilon 1 { skip := false } layers rows 0 1 q <
        projectedLogits epsilon 1 { skip := false } layers rows 0 1 0
    intro q hq
    rw [witnessLogits, witnessLogits]
    by_cases h2 : q = 2 <;> simp [hq, h2, skipSize] <;> nlinarith [mul_pos size_pos size_pos]
  · change ∀ q : Token97, q ≠ 2 →
      projectedLogits epsilon 1 { skip := true } layers rows 0 1 q <
        projectedLogits epsilon 1 { skip := true } layers rows 0 1 2
    have hrad : (4 / 3 : ℝ) < Real.sqrt (epsilon + (2 * size) ^ 2 / 32) := by
      apply (Real.lt_sqrt (by norm_num)).2
      have hp := size_at_fixed_point
      norm_num [epsilon] at hp ⊢
      nlinarith only [hp]
    have hs : skipSize (2 * size) true < 2 * size * (3 / 4) := by
      change (2 * size) / Real.sqrt (epsilon + (2 * size) ^ 2 / 32) < _
      apply (div_lt_iff₀ (by linarith only [hrad])).2
      calc
        2 * size = (2 * size * (3 / 4)) * (4 / 3) := by ring
        _ < _ := mul_lt_mul_of_pos_left hrad (by have := size_pos; positivity)
    intro q hq
    rw [witnessLogits, witnessLogits]
    by_cases h0 : q = 0
    · simpa [h0] using mul_lt_mul_of_pos_right hs size_pos
    · simp [h0, hq]
      nlinarith [mul_pos size_pos size_pos]

end Transformer.Rotate90.Scale
