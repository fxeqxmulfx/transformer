module

public import Transformer.Rotate90.Scale.ProjectedEmbeddingNorm
public import Transformer.Rotate90.Scale.ProjectedFirstSeven

/-!
# The joint forward pass selected by steps 1–8

Source: “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`.
Step 8 retains mask 675 by enabling its shared embedding-row RMSNorm.
The native ReLU mask and its depth gain use the same encoding as steps 1–7.
The theorem describes the exact-real computation from the two operand
reads through the realized residual trajectory to the tied scores.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Step 8 normalizes the tied rows wherever they are read. -/
def firstEightSites (sites : ProjectedSites) : ProjectedSites :=
  firstSevenSites { sites with embeddingRows := true }

variable {H : Type*} [Fintype H]

/-- Each block still adds the depth-scaled normalized Down write. The
embedding choice changes the operand reads and the tied readout. -/
theorem projectedBlock_firstEight_eq {C : Type*} [Fintype C]
    (eps gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain (firstEightSites sites) w x =
      fun i => x i + gain * rmsNorm eps (projectedDown eps sites w x) i :=
  projectedBlock_firstSeven_eq eps gain { sites with embeddingRows := true } w x

/-- The selected steps give an additive trajectory from normalized operand
reads, with the same residual budget as steps 1–7. Each tied logit divides
its raw dot product by the divisor of that candidate's embedding row. -/
theorem projectedFirstEight_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := CapriMini.residualGain depth
    let selected := firstEightSites sites
    let rows := fun q => rmsNorm eps (E q)
    let x := normAt eps selected.operandSum (tiedInput rows a b)
    let writes := firstSixWrites eps gain selected layers x
    let h := projectedLastState eps gain selected layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain selected layers E a b q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) := by
  obtain ⟨hlocal, hbudget, hstate, hlogit⟩ := projectedFirstSeven_forward heps depth
    { sites with embeddingRows := true } layers hdepth E a b
  refine ⟨hlocal, hbudget, hstate, fun q => ?_⟩
  exact (hlogit q).trans (tiedReadout_rowsRmsNorm_eq eps E _ q)

/-- An admissible first-seven mask with all three native row bits set. -/
def firstEightGridMask (mask : ℕ) : Prop :=
  firstSevenGridMask mask ∧ mask &&& 131 = 131

/-- Decode the gain and sites of a mask retained by steps 1–8. -/
theorem firstEightGridMask_settings (depth : ℕ+) {mask : ℕ} (hm : firstEightGridMask mask) :
    firstEightSites (projectedReluSitesOfMask mask) = projectedReluSitesOfMask mask ∧
      projectedReluGainOfMask depth mask = CapriMini.residualGain depth := by
  have hbit : mask.testBit 0 = true := by
    have h := congrArg (fun m : ℕ => m.testBit 0) hm.2
    have hc : (131 : ℕ).testBit 0 = true := by decide
    simpa only [Nat.testBit_and, hc, Bool.and_true] using h
  have hrow : { (projectedReluSitesOfMask mask) with embeddingRows := true } =
      projectedReluSitesOfMask mask := by
    simp only [projectedReluSitesOfMask, hbit]
  rw [firstEightSites, hrow]
  exact firstSevenGridMask_settings depth hm.1

/-- The shared embedding choice retains the candidate 675. -/
theorem mask675_firstEightGridMask : firstEightGridMask 675 :=
  ⟨mask675_firstSevenGridMask, by decide⟩

/-- The joint theorem for the forward pass of a retained native ReLU mask.
The shared normalized rows enter both the initial state and the logits. -/
theorem projectedFirstEight_mask_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) {mask : ℕ} (hm : firstEightGridMask mask)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := projectedReluGainOfMask depth mask
    let sites := projectedReluSitesOfMask mask
    let rows := fun q => rmsNorm eps (E q)
    let x := normAt eps sites.operandSum (tiedInput rows a b)
    let writes := firstSixWrites eps gain sites layers x
    let h := projectedLastState eps gain sites layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain sites layers E a b q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) := by
  obtain ⟨hsite, hgain⟩ := firstEightGridMask_settings depth hm
  dsimp only
  rw [hgain]
  simpa only [hsite] using
    projectedFirstEight_forward heps depth (projectedReluSitesOfMask mask) layers hdepth E a b

example (depth : ℕ+) :
    firstEightSites (projectedReluSitesOfMask 675) = projectedReluSitesOfMask 675 ∧
      projectedReluGainOfMask depth 675 = CapriMini.residualGain depth :=
  firstEightGridMask_settings depth mask675_firstEightGridMask

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (x : Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let sites := projectedReluSitesOfMask 675
    let gain := projectedReluGainOfMask 32 675
    projectedBlock eps gain sites w x =
      fun i => x i + gain * rmsNorm eps (projectedDown eps sites w x) i := by
  dsimp only
  have hs := (firstEightGridMask_settings 32 mask675_firstEightGridMask).1
  simpa only [hs] using projectedBlock_firstEight_eq (1 / 100000)
    (projectedReluGainOfMask 32 675) (projectedReluSitesOfMask 675) w x

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let selected := firstEightSites { operandSum := true }
    let gain := CapriMini.residualGain 32
    let layers := List.replicate 32 w
    let x := rmsNorm eps (tiedInput (fun q => rmsNorm eps (E q)) 0 1)
    (∀ δ ∈ firstSixWrites eps gain selected layers x, Real.sqrt (meanSquare δ) < gain) ∧
      ((firstSixWrites eps gain selected layers x).map meanSquare).sum < 1 / 2 := by
  have h := projectedFirstEight_forward (eps := 1 / 100000) (by norm_num) 32 { operandSum := true }
    (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.1, h.2.1⟩

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let layers := List.replicate 32 w
    let sites := projectedReluSitesOfMask 675
    let gain := projectedReluGainOfMask 32 675
    let rows := fun q => rmsNorm eps (E q)
    let x := tiedInput rows 0 1
    let h := projectedLastState eps gain sites layers E 0 1
    ((firstSixWrites eps gain sites layers x).map meanSquare).sum < 1 / 2 ∧
      ∀ q, projectedLogits eps gain sites layers E 0 1 q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) := by
  have h := projectedFirstEight_mask_forward (eps := 1 / 100000) (by norm_num) 32
    mask675_firstEightGridMask
    (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.2.1, h.2.2.2⟩

end Transformer.Rotate90.Scale
