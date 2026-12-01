module

public import Transformer.Rotate90.Scale.ProjectedPostNorm

/-!
# Post-addition RMSNorm can change a projected ReLU prediction

Source: bit 1024 of the sweep in “Normalization across the projected FFN”.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)
private noncomputable def epsilon : ℝ := 1 / 100000
private noncomputable def size : ℝ := Real.sqrt (32 * (1 - epsilon))
private noncomputable def divisor (a : ℝ) := Real.sqrt (epsilon + a ^ 2 / 32)
private noncomputable def normalizedSize (a : ℝ) := a / divisor a

private def axis (channel : Width32) (amplitude : ℝ) (i : Width32) : ℝ :=
  if i = channel then amplitude else 0

private def writer (target : Width32) (coefficient : ℝ) : ProjectedLayer Width32 (Fin 32) where
  up := fun i j => if j = 0 then axis left 1 i else 0
  down := fun j i => if j = 0 then axis target coefficient i else 0

private noncomputable def rows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis left size else if q = 2 then axis right size else fun _ => 0

private noncomputable def layers :=
  List.replicate 30 (writer left 0) ++ [writer left 1, writer right (3 / 2)]
private def sites (on : Bool) : ProjectedSites := { ffnInput := true, afterAddition := on }
private theorem epsilon_pos : 0 < epsilon := by norm_num [epsilon]
private theorem size_pos : 0 < size := by
  unfold size epsilon
  positivity

private theorem divisor_pos (a : ℝ) : 0 < divisor a := by
  unfold divisor
  have := epsilon_pos
  positivity

private theorem size_fixed : normalizedSize size = size := by
  have h : epsilon + size ^ 2 / 32 = 1 := by
    unfold size
    rw [Real.sq_sqrt (by norm_num [epsilon])]
    ring
  simp [normalizedSize, divisor, h]

private theorem norm_axis (channel : Width32) (a : ℝ) :
    normAt epsilon true (axis channel a) = axis channel (normalizedSize a) := by
  unfold axis
  simpa [normalizedSize, divisor, Fintype.card_prod, Fintype.card_fin] using
    normAt_singleCoordinate epsilon channel a

private theorem block_axis (target : Width32) (coefficient a : ℝ) (on : Bool) (ha : 0 ≤ a) :
    projectedBlock epsilon 1 (sites on) (writer target coefficient) (axis left a) =
      normAt epsilon on (fun i => axis left a i + axis target (normalizedSize a * coefficient) i) := by
  have hup (j : Fin 32) :
      dense (writer target coefficient).up (axis left (normalizedSize a)) j =
        if j = 0 then normalizedSize a else 0 := by
    by_cases hj : j = 0 <;> simp [dense, writer, axis, hj, mul_ite]
  have hna : 0 ≤ normalizedSize a := div_nonneg ha (divisor_pos a).le
  have hdown : dense (writer target coefficient).down
      (fun j => max 0 (dense (writer target coefficient).up (axis left (normalizedSize a)) j)) =
      axis target (normalizedSize a * coefficient) := by
    funext i
    simp_rw [hup]
    by_cases hi : i = target <;> simp [dense, writer, axis, hi, mul_ite, max_eq_right hna]
  unfold projectedBlock projectedWrite projectedScaledWrite projectedDown sites
  simp only [normAt_false, norm_axis, hdown, one_mul]

private theorem idle_prefix (on : Bool) (n : ℕ) :
    (List.replicate n (writer left 0)).foldl (fun x w => projectedBlock epsilon 1 (sites on) w x)
      (axis left size) = axis left size := by
  have hidle : projectedBlock epsilon 1 (sites on) (writer left 0) (axis left size) =
      axis left size := by
    rw [block_axis _ _ _ _ size_pos.le, mul_zero]
    rw [show (fun i => axis left size i + axis left 0 i) = axis left size from by
      funext i
      simp [axis]]
    cases on <;> simp [norm_axis, size_fixed]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private noncomputable def incomingSize (on : Bool) :=
  if on then normalizedSize (2 * size) else 2 * size

private theorem penultimate (on : Bool) :
    projectedBlock epsilon 1 (sites on) (writer left 1) (axis left size) =
      axis left (incomingSize on) := by
  rw [block_axis _ _ _ _ size_pos.le, size_fixed, mul_one]
  rw [show (fun i => axis left size i + axis left size i) = axis left (2 * size) from by
    funext i
    by_cases hi : i = left <;> simp [axis, hi, two_mul]]
  cases on <;> simp [incomingSize, norm_axis]

private theorem incoming_pos (on : Bool) : 0 < incomingSize on := by
  have hp := size_pos
  cases on
  · exact mul_pos (by norm_num) hp
  · exact div_pos (mul_pos (by norm_num) hp) (divisor_pos _)

private theorem witnessLogits (on : Bool) :
    ∃ t : ℝ, 0 < t ∧ ∀ q : Token97,
      projectedLogits epsilon 1 (sites on) layers rows 0 1 q =
        t * (if q = 0 then incomingSize on * size else
          if q = 2 then (normalizedSize (incomingSize on) * (3 / 2)) * size else 0) := by
  let a := incomingSize on
  let u := fun i => axis left a i + axis right (normalizedSize a * (3 / 2)) i
  have hin : tiedInput rows 0 1 = axis left size := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [rows]
  have hlast := block_axis right (3 / 2) (incomingSize on) on (incoming_pos on).le
  have hforward (q : Token97) : projectedLogits epsilon 1 (sites on) layers rows 0 1 q =
      tiedReadout rows (normAt epsilon on u) q := by
    unfold projectedLogits
    change tiedReadout rows (layers.foldl (fun x w => projectedBlock epsilon 1 (sites on) w x)
      (tiedInput rows 0 1)) q = _
    simp only [hin, layers, List.foldl_append, idle_prefix, List.foldl_cons, List.foldl_nil,
      penultimate, hlast]
    rfl
  obtain ⟨t, ht, hread⟩ := tiedReadout_normAt_posMul epsilon_pos on rows u
  refine ⟨t, ht, fun q => ?_⟩
  rw [hforward, hread]
  have readAxis (channel : Width32) :
      (∑ i, u i * axis channel size i) = u channel * size := by
    rw [Finset.sum_eq_single channel (fun i _ hi => by simp [axis, hi]) (by simp)]
    simp [axis]
  unfold tiedReadout
  by_cases h0 : q = 0
  · simp only [rows, ite_eq_left h0, readAxis]
    norm_num [u, a, axis, left, right]
  · by_cases h2 : q = 2
    · simp only [rows, ite_eq_right h0, ite_eq_left h2, readAxis]
      norm_num [u, a, axis, left, right]
    · simp [rows, h0, h2]

private theorem write_comparisons :
    normalizedSize (incomingSize false) * (3 / 2) < incomingSize false ∧
      incomingSize true < normalizedSize (incomingSize true) * (3 / 2) := by
  have hraw : (3 / 2 : ℝ) < divisor (2 * size) := by
    unfold divisor size
    apply (Real.lt_sqrt (by norm_num)).2
    rw [mul_pow, Real.sq_sqrt (by norm_num [epsilon])]
    norm_num [epsilon]
  have hnorm : normalizedSize (2 * size) ^ 2 / 32 < 1 :=
    singleCoordinate_norm_meanSquare_lt_one epsilon_pos (by norm_num) (2 * size)
  have hscaled : divisor (normalizedSize (2 * size)) < (3 / 2 : ℝ) := by
    apply (Real.sqrt_lt' (by norm_num)).2
    have hsmall : epsilon < 1 / 100 := by norm_num [epsilon]
    linarith
  have compare (on : Bool) :=
    singleCoordinate_norm_compare epsilon_pos (by norm_num : (0 : ℝ) < 32) (incoming_pos on) (3 / 2)
  exact ⟨(compare false).1.mpr hraw, (compare true).2.mpr hscaled⟩

/-- With FFN-input RMSNorm held on, at fixed weights and unit gain, the
single post-addition switch can change the prediction from class 0 to 2
in the width-32, depth-32 projected ReLU model. -/
theorem projectedLogits_afterAddition_changes_prediction :
    ∃ (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ),
      layers.length = 32 ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) 1 { ffnInput := true } layers E 0 1 q <
          projectedLogits (1 / 100000) 1 { ffnInput := true } layers E 0 1 0) ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) 1 { ffnInput := true, afterAddition := true } layers E 0 1 q <
          projectedLogits (1 / 100000) 1 { ffnInput := true, afterAddition := true } layers E 0 1 2) := by
  refine ⟨layers, rows, by decide, ?_, ?_⟩
  · obtain ⟨t, ht, h⟩ := witnessLogits false
    intro q hq
    change projectedLogits epsilon 1 (sites false) layers rows 0 1 q <
      projectedLogits epsilon 1 (sites false) layers rows 0 1 0
    rw [h q, h 0, mul_lt_mul_iff_of_pos_left ht]
    by_cases h2 : q = 2
    · simpa [hq, h2] using mul_lt_mul_of_pos_right write_comparisons.1 size_pos
    · simpa [hq, h2] using mul_pos (incoming_pos false) size_pos
  · obtain ⟨t, ht, h⟩ := witnessLogits true
    intro q hq
    change projectedLogits epsilon 1 (sites true) layers rows 0 1 q <
      projectedLogits epsilon 1 (sites true) layers rows 0 1 2
    rw [h q, h 2, mul_lt_mul_iff_of_pos_left ht]
    have hp := mul_pos (incoming_pos true) size_pos
    have hc := mul_lt_mul_of_pos_right write_comparisons.2 size_pos
    by_cases h0 : q = 0
    · simpa [h0] using hc
    · simpa [h0, hq] using hp.trans hc

end Transformer.Rotate90.Scale
