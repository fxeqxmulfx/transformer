module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# Final-state RMSNorm before the tied readout

Source: bit 64 of “Normalization across the projected FFN” in the experiment
README, `Head` in `experiments/rotate90_analytic/src/stacks/plain.rs`,
and the hidden normalization before the class products in `src/stacks/program.rs`.
The forward equalities are over the reals. They keep the weights, input and
all other mask settings fixed.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

private theorem normAt_order {I : Type*} [Fintype I] {eps : ℝ} (heps : 0 < eps)
    (on : Bool) (v : I → ℝ) (q r : I) :
    (normAt eps on v q < normAt eps on v r ↔ v q < v r) ∧
      (normAt eps on v q = normAt eps on v r ↔ v q = v r) := by
  cases on
  · simp
  · let d := Real.sqrt (eps + meanSquare v)
    have hd : 0 < d := Real.sqrt_pos_of_pos (rmsNorm_radicand_pos heps v)
    change (v q / d < v r / d ↔ v q < v r) ∧ (v q / d = v r / d ↔ v q = v r)
    exact ⟨div_lt_div_iff_of_pos_right hd, div_left_inj₀ hd.ne'⟩

/-- A positive input divisor changes the effective epsilon of RMSNorm.
This is the denominator identity used in the final-state comparison. -/
theorem rmsNorm_div {I : Type*} [Fintype I] (eps : ℝ) (v : I → ℝ)
    {d : ℝ} (hd : 0 < d) :
    rmsNorm eps (fun i => v i / d) = rmsNorm (eps * d ^ 2) v := by
  have hscale : (fun i => v i / d) = fun i => (1 / d) * v i := by
    funext i
    ring
  have hmean : meanSquare (fun i => v i / d) = meanSquare v / d ^ 2 := by
    rw [hscale, Rotate90.meanSquare_mul, div_pow]
    ring
  have hsqrt : Real.sqrt (eps * d ^ 2 + meanSquare v) =
      d * Real.sqrt (eps + meanSquare v / d ^ 2) := by
    calc
      _ = Real.sqrt (d ^ 2 * (eps + meanSquare v / d ^ 2)) := by
        congr 1
        field_simp [hd.ne']
      _ = _ := by rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hd.le]
  funext i
  unfold rmsNorm
  rw [hmean, div_div, ← hsqrt]

example (v : Fin 32 → ℝ) :
    rmsNorm (1 / 100000) (fun i => v i / 2) = rmsNorm ((1 / 100000) * 2 ^ 2) v :=
  rmsNorm_div (1 / 100000) v (by norm_num)

variable {K H V : Type*} [Fintype K] [Fintype H] [Fintype V]

/-- Bit 64 divides the tied scores by the RMSNorm divisor of the final
hidden state, before the head's optional normalization of logits. -/
theorem projectedLogits_finalState_pair (eps gain : ℝ) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b : V) :
    let h := projectedLastState eps gain sites layers E a b
    let z := tiedReadout (fun q => normAt eps sites.embeddingRows (E q)) h
    let d := Real.sqrt (eps + meanSquare h)
    projectedLogits eps gain { sites with finalState := false } layers E a b =
        normAt eps sites.logits z ∧
      projectedLogits eps gain { sites with finalState := true } layers E a b =
        normAt eps sites.logits (fun q => z q / d) := by
  refine ⟨rfl, ?_⟩
  let h := projectedLastState eps gain sites layers E a b
  let rows := fun q => normAt eps sites.embeddingRows (E q)
  change normAt eps sites.logits (tiedReadout rows (rmsNorm eps h)) =
    normAt eps sites.logits (fun q => tiedReadout rows h q / Real.sqrt (eps + meanSquare h))
  congr 1
  exact funext (Rotate90.readout_rmsNorm eps rows h)

/-- Enabling bit 64 preserves all strict comparisons and ties at fixed
weights, for either setting of the logits RMSNorm. -/
theorem projectedLogits_finalState_order {eps : ℝ} (heps : 0 < eps) (gain : ℝ)
    (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b q r : V) :
    let off := projectedLogits eps gain { sites with finalState := false } layers E a b
    let on := projectedLogits eps gain { sites with finalState := true } layers E a b
    (on q < on r ↔ off q < off r) ∧ (on q = on r ↔ off q = off r) := by
  let h := projectedLastState eps gain sites layers E a b
  let z := tiedReadout (fun j => normAt eps sites.embeddingRows (E j)) h
  let d := Real.sqrt (eps + meanSquare h)
  have hd : 0 < d := Real.sqrt_pos_of_pos (rmsNorm_radicand_pos heps h)
  obtain ⟨hoff, hon⟩ := projectedLogits_finalState_pair eps gain sites layers E a b
  dsimp only
  rw [hoff, hon]
  obtain ⟨hOffLt, hOffEq⟩ := normAt_order heps sites.logits z q r
  obtain ⟨hOnLt, hOnEq⟩ := normAt_order heps sites.logits (fun j => z j / d) q r
  exact ⟨hOnLt.trans ((div_lt_div_iff_of_pos_right hd).trans hOffLt.symm),
    hOnEq.trans ((div_left_inj₀ hd.ne').trans hOffEq.symm)⟩

/-- When the logits site is fixed on, enabling bit 64 changes its
effective epsilon on the raw tied scores by a factor of the squared
final-state RMSNorm divisor. -/
theorem projectedLogits_finalState_logits_eq {eps : ℝ} (heps : 0 < eps) (gain : ℝ)
    (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) :
    let h := projectedLastState eps gain sites layers E a b
    let z := tiedReadout (fun q => normAt eps sites.embeddingRows (E q)) h
    projectedLogits eps gain { sites with finalState := true, logits := true } layers E a b =
      rmsNorm (eps * (eps + meanSquare h)) z := by
  let h := projectedLastState eps gain sites layers E a b
  let rows := fun q => normAt eps sites.embeddingRows (E q)
  let z := tiedReadout rows h
  have hpos := rmsNorm_radicand_pos heps h
  have hread : tiedReadout rows (rmsNorm eps h) =
      fun q => z q / Real.sqrt (eps + meanSquare h) :=
    funext (Rotate90.readout_rmsNorm eps rows h)
  change rmsNorm eps (tiedReadout rows (rmsNorm eps h)) = _
  rw [hread, rmsNorm_div eps z (Real.sqrt_pos_of_pos hpos), Real.sq_sqrt hpos.le]

/-- At a nonzero raw tied score, a hidden direction invisible to the
readout can still affect that score through the RMSNorm divisor. -/
theorem readout_rmsNorm_ne_of_meanSquare_ne {C W : Type*} [Fintype C] {eps : ℝ}
    (heps : 0 < eps) (rows : W → C → ℝ) (x y : C → ℝ) (q : W)
    (hmean : meanSquare x ≠ meanSquare y)
    (hsame : tiedReadout rows x q = tiedReadout rows y q) (hscore : tiedReadout rows y q ≠ 0) :
    tiedReadout rows (rmsNorm eps x) q ≠ tiedReadout rows (rmsNorm eps y) q := by
  intro heq
  simp only [Rotate90.readout_rmsNorm, hsame] at heq
  have hx := rmsNorm_radicand_pos heps x
  have hy := rmsNorm_radicand_pos heps y
  have hmul := (div_eq_div_iff (Real.sqrt_pos_of_pos hx).ne' (Real.sqrt_pos_of_pos hy).ne').mp heq
  have hd := mul_left_cancel₀ hscore hmul.symm
  have hs := congrArg (fun r : ℝ => r ^ 2) hd
  rw [Real.sq_sqrt hx.le, Real.sq_sqrt hy.le] at hs
  exact hmean (add_left_cancel hs)

example (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let off := projectedLogits (1 / 100000) 1 { logits := true } layers E 0 1
    let on := projectedLogits (1 / 100000) 1 { logits := true, finalState := true } layers E 0 1
    (on 0 < on 2 ↔ off 0 < off 2) ∧ (on 0 = on 2 ↔ off 0 = off 2) :=
  projectedLogits_finalState_order (by norm_num) 1 { logits := true } layers E 0 1 0 2

example (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let h := projectedLastState (1 / 100000) 1 {} layers E 0 1
    projectedLogits (1 / 100000) 1 { finalState := true, logits := true } layers E 0 1 =
      rmsNorm ((1 / 100000) * ((1 / 100000) + meanSquare h)) (tiedReadout E h) :=
  projectedLogits_finalState_logits_eq (by norm_num) 1 {} layers E 0 1

private noncomputable def exampleRows (q : Fin 3) (i : Fin 2) : ℝ :=
  if i = 0 then (if q = 0 then 1 else if q = 1 then 1 / 2 else 0) else 0

private def exampleState (extra : ℝ) (i : Fin 2) : ℝ := if i = 0 then 2 else extra

example :
    tiedReadout exampleRows (exampleState 0) = tiedReadout exampleRows (exampleState 2) ∧
      tiedReadout exampleRows (rmsNorm (1 / 100000) (exampleState 0)) 0 ≠
        tiedReadout exampleRows (rmsNorm (1 / 100000) (exampleState 2)) 0 := by
  have hsame : tiedReadout exampleRows (exampleState 0) = tiedReadout exampleRows (exampleState 2) := by
    funext q
    norm_num [tiedReadout, exampleRows, exampleState, Fin.sum_univ_two]
  refine ⟨hsame, readout_rmsNorm_ne_of_meanSquare_ne (by norm_num) _ _ _ _ ?_ (congrFun hsame 0) ?_⟩
  · norm_num [meanSquare, exampleState, Fin.sum_univ_two]
  · norm_num [tiedReadout, exampleRows, exampleState, Fin.sum_univ_two]

end Transformer.Rotate90.Scale
