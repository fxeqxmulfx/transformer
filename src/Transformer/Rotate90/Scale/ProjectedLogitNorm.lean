module

public import Transformer.Rotate90.CapriNano.Softmax
public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# RMSNorm on the tied logits of the projected ReLU grid

Source: bit 256 of “Normalization across the projected FFN” in the
experiment README, `Head` in `experiments/rotate90_analytic/src/stacks/plain.rs`,
and the logits normalization and log-sum-exp in `src/stacks/program.rs`.
The comparisons use exact reals and hold the weights, input and other switches fixed.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

variable {K H V : Type*} [Fintype K] [Fintype H] [Fintype V]

/-- Bit 256 applies RMSNorm to the complete tied score vector. -/
theorem projectedLogits_logitsNorm_eq (eps gain : ℝ) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b : V) :
    projectedLogits eps gain { sites with logits := true } layers E a b =
      rmsNorm eps (projectedLogits eps gain { sites with logits := false } layers E a b) := rfl

/-- Toggling bit 256 at fixed weights preserves strict comparisons and ties
between all projected logits. This preserves the entire set of maximizing classes. -/
theorem projectedLogits_logitsNorm_order {eps : ℝ} (heps : 0 < eps) (gain : ℝ)
    (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b q r : V) :
    let z := projectedLogits eps gain { sites with logits := false } layers E a b
    let zNorm := projectedLogits eps gain { sites with logits := true } layers E a b
    (zNorm q < zNorm r ↔ z q < z r) ∧ (zNorm q = zNorm r ↔ z q = z r) := by
  let z := projectedLogits eps gain { sites with logits := false } layers E a b
  let d := Real.sqrt (eps + meanSquare z)
  have hd : 0 < d := Real.sqrt_pos_of_pos (rmsNorm_radicand_pos heps z)
  change (z q / d < z r / d ↔ z q < z r) ∧ (z q / d = z r / d ↔ z q = z r)
  exact ⟨div_lt_div_iff_of_pos_right hd, div_left_inj₀ hd.ne'⟩

omit [Fintype K] [Fintype H] in
private theorem softmax_ratio (z : V → ℝ) (q r : V) :
    CapriNano.softmax z q / CapriNano.softmax z r = Real.exp (z q - z r) := by
  rw [CapriNano.softmax, CapriNano.softmax, Real.exp_sub,
    div_div_div_cancel_right₀ (sum_exp_pos z q).ne']

/-- The odds between two class probabilities with bit 256 on are the
exponential of their raw logit gap divided by the shared RMSNorm divisor. -/
theorem projectedLogits_logitsNorm_odds (eps gain : ℝ) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b q r : V) :
    let z := projectedLogits eps gain { sites with logits := false } layers E a b
    let zNorm := projectedLogits eps gain { sites with logits := true } layers E a b
    CapriNano.softmax zNorm q / CapriNano.softmax zNorm r =
      Real.exp ((z q - z r) / Real.sqrt (eps + meanSquare z)) := by
  dsimp only
  rw [softmax_ratio, projectedLogits_logitsNorm_eq]
  simp only [rmsNorm, sub_div]

omit [Fintype K] [Fintype H] in
private theorem crossEntropy_centered (z : V → ℝ) (target : V) :
    crossEntropy z target = Real.log (∑ j, Real.exp (z j - z target)) := by
  simp only [crossEntropy, Real.exp_sub, ← Finset.sum_div]
  rw [Real.log_div (sum_exp_pos z target).ne' (Real.exp_ne_zero _), Real.log_exp]

/-- The exact row loss of the projected model with bit 256 on. Every
competitor's gap from the target is divided by the same RMSNorm divisor. -/
theorem projectedLogits_logitsNorm_crossEntropy (eps gain : ℝ) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b target : V) :
    let z := projectedLogits eps gain { sites with logits := false } layers E a b
    crossEntropy (projectedLogits eps gain { sites with logits := true } layers E a b) target =
      Real.log (∑ j, Real.exp ((z j - z target) / Real.sqrt (eps + meanSquare z))) := by
  dsimp only
  rw [projectedLogits_logitsNorm_eq, crossEntropy_centered]
  simp only [rmsNorm, sub_div]

omit [Fintype K] [Fintype H] in
/-- At a correct top-scoring target, dividing the logits by a larger
positive number strictly increases the row loss if some competitor
has a lower score. Applies to the divisor used by bit 256. -/
theorem crossEntropy_divisor_lt (z : V → ℝ) (target : V)
    (hbest : ∀ j, z j ≤ z target) (hstrict : ∃ j, z j < z target)
    {d₁ d₂ : ℝ} (hpos : 0 < d₁) (hdiv : d₁ < d₂) :
    crossEntropy (fun j => z j / d₁) target < crossEntropy (fun j => z j / d₂) target := by
  have hpos₂ := hpos.trans hdiv
  rw [crossEntropy_centered, crossEntropy_centered]
  simp only [← sub_div]
  apply Real.log_lt_log (sum_exp_pos (fun j => (z j - z target) / d₁) target)
  apply Finset.sum_lt_sum
  · intro j _
    apply Real.exp_le_exp.mpr
    apply (div_le_div_iff₀ hpos hpos₂).mpr
    have hj := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (hbest j)) (sub_nonneg.mpr hdiv.le)
    nlinarith only [hj]
  · obtain ⟨j, hj⟩ := hstrict
    refine ⟨j, Finset.mem_univ j, Real.exp_lt_exp.mpr ?_⟩
    apply (div_lt_div_iff₀ hpos hpos₂).mpr
    have hgap := mul_neg_of_neg_of_pos (sub_neg.mpr hj) (sub_pos.mpr hdiv)
    nlinarith only [hgap]

/-- With a correct top-scoring target and some lower logit, activating
bit 256 strictly increases the projected row loss when its divisor exceeds one. -/
theorem projectedLogits_logitsNorm_loss_lt (eps gain : ℝ) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b target : V) :
    let z := projectedLogits eps gain { sites with logits := false } layers E a b
    (∀ j, z j ≤ z target) → (∃ j, z j < z target) → 1 < Real.sqrt (eps + meanSquare z) →
      crossEntropy z target <
        crossEntropy (projectedLogits eps gain { sites with logits := true } layers E a b) target := by
  intro z hbest hstrict hd
  have h := crossEntropy_divisor_lt z target hbest hstrict zero_lt_one hd
  change crossEntropy z target <
    crossEntropy (fun j => z j / Real.sqrt (eps + meanSquare z)) target
  simpa only [div_one] using h

example (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let z := projectedLogits (1 / 100000) 1 {} layers E 0 1
    let zNorm := projectedLogits (1 / 100000) 1 { logits := true } layers E 0 1
    (zNorm 0 < zNorm 2 ↔ z 0 < z 2) ∧ (zNorm 0 = zNorm 2 ↔ z 0 = z 2) :=
  projectedLogits_logitsNorm_order (by norm_num) 1 {} layers E 0 1 0 2

private def exampleScores (q : Fin 3) : ℝ :=
  if q = 0 then 2 else if q = 1 then 1 else 0

example : crossEntropy exampleScores 0 < crossEntropy (rmsNorm (1 / 100000) exampleScores) 0 := by
  have hbest (j : Fin 3) : exampleScores j ≤ exampleScores 0 := by
    fin_cases j <;> norm_num [exampleScores]
  have hstrict : ∃ j, exampleScores j < exampleScores 0 := ⟨2, by norm_num [exampleScores]⟩
  have hmean : meanSquare exampleScores = 5 / 3 := by
    norm_num [meanSquare, exampleScores, Fin.sum_univ_three]
  have hd : 1 < Real.sqrt (1 / 100000 + meanSquare exampleScores) := by
    rw [hmean, Real.lt_sqrt (by norm_num)]
    norm_num
  have h := crossEntropy_divisor_lt exampleScores 0 hbest hstrict zero_lt_one hd
  change crossEntropy exampleScores 0 <
    crossEntropy (fun j => exampleScores j / Real.sqrt (1 / 100000 + meanSquare exampleScores)) 0
  simpa only [div_one] using h

private abbrev Width32 := Channels (Fin 16)
private def firstChannel : Width32 := (0, 0)
private def winnerRow (i : Width32) : ℝ := if i = firstChannel then 4 else 0
private def witnessRows (q : Fin 97) : Width32 → ℝ := if q = 0 then winnerRow else fun _ => 0
private def idle : ProjectedLayer Width32 (Fin 32) := ⟨fun _ _ => 0, fun _ _ => 0⟩
private def layers := List.replicate 32 idle

private theorem idle_stack (n : ℕ) (x : Width32 → ℝ) :
    (List.replicate n idle).foldl (fun v w => projectedBlock (1 / 100000) 1 {} w v) x = x := by
  have hidle : projectedBlock (1 / 100000) 1 {} idle x = x := by
    funext i
    unfold projectedBlock projectedWrite projectedScaledWrite projectedDown
    simp [idle, dense]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private theorem witnessLogits (q : Fin 97) :
    projectedLogits (1 / 100000) 1 {} layers witnessRows 0 1 q =
      if q = 0 then 16 else 0 := by
  have hin : tiedInput witnessRows 0 1 = winnerRow := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [witnessRows]
  unfold projectedLogits projectedLastState
  simp only [normAt_false, hin, layers, idle_stack, tiedReadout]
  by_cases hq : q = 0
  · simp only [witnessRows, ite_eq_left hq]
    rw [Finset.sum_eq_single firstChannel (fun i _ hi => by simp [winnerRow, hi]) (by simp)]
    norm_num [winnerRow]
  · simp [witnessRows, hq]

/-- In a width-32, depth-32 model with all 97 tied classes, bit 256 can
strictly increase the correct target's loss at the same weights. -/
theorem projectedLogits_logitsNorm_changes_loss :
    ∃ (stack : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ), stack.length = 32 ∧
      crossEntropy (projectedLogits (1 / 100000) 1 {} stack E 0 1) 0 <
        crossEntropy (projectedLogits (1 / 100000) 1 { logits := true } stack E 0 1) 0 := by
  refine ⟨layers, witnessRows, by decide, ?_⟩
  apply projectedLogits_logitsNorm_loss_lt (sites := {})
  · intro q
    rw [witnessLogits, witnessLogits]
    by_cases hq : q = 0 <;> norm_num [hq]
  · exact ⟨1, by rw [witnessLogits, witnessLogits]; norm_num⟩
  · have hmean : meanSquare (projectedLogits (1 / 100000) 1 {} layers witnessRows 0 1) = 256 / 97 := by
      unfold meanSquare
      simp_rw [witnessLogits]
      rw [Finset.sum_eq_single (0 : Fin 97) (fun i _ hi => by simp [hi]) (by simp)]
      norm_num
    rw [hmean, Real.lt_sqrt (by norm_num)]
    norm_num

end Transformer.Rotate90.Scale
