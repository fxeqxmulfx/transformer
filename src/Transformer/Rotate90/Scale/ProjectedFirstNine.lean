module

public import Transformer.Rotate90.Scale.ProjectedFirstEight

/-!
# The joint forward pass selected by steps 1–9

Source: “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`, step 9.
Bit 4 in the native projected ReLU grid selects RMSNorm before Up.
Step 9 clears it in mask 675. The forward equations are over the reals.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Step 9 sends the incoming residual state directly to Up. -/
def firstNineSites (sites : ProjectedSites) : ProjectedSites :=
  firstEightSites { sites with ffnInput := false }

variable {H : Type*} [Fintype H]

/-- Up reads the raw state in every block. The optional norms on either
side of ReLU are set by the original mask. The identity skip adds the
depth-scaled RMSNorm of the resulting Down output. -/
theorem projectedBlock_firstNine_eq {C : Type*} [Fintype C]
    (eps gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    let pre := normAt eps sites.beforeRelu (dense w.up x)
    let act := normAt eps sites.afterRelu (fun j => max 0 (pre j))
    projectedBlock eps gain (firstNineSites sites) w x =
      fun i => x i + gain * rmsNorm eps (dense w.down act) i :=
  projectedBlock_firstEight_eq eps gain { sites with ffnInput := false } w x

/-- The nine selected settings give an additive trajectory starting with
normalized operand rows. The local writes obey the depth-scaled RMS budget
and each tied class score uses its own embedding-row RMSNorm divisor. -/
theorem projectedFirstNine_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := CapriMini.residualGain depth
    let selected := firstNineSites sites
    let rows := fun q => rmsNorm eps (E q)
    let x := normAt eps selected.operandSum (tiedInput rows a b)
    let writes := firstSixWrites eps gain selected layers x
    let h := projectedLastState eps gain selected layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain selected layers E a b q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) :=
  projectedFirstEight_forward heps depth { sites with ffnInput := false } layers hdepth E a b

/-- An admissible first-eight mask with the native FFN-input bit clear. -/
def firstNineGridMask (mask : ℕ) : Prop :=
  firstEightGridMask mask ∧ mask &&& 4 = 0

/-- Decode all nine selected settings in a retained ReLU mask. -/
theorem firstNineGridMask_settings (depth : ℕ+) {mask : ℕ} (hm : firstNineGridMask mask) :
    firstNineSites (projectedReluSitesOfMask mask) = projectedReluSitesOfMask mask ∧
      projectedReluGainOfMask depth mask = CapriMini.residualGain depth := by
  have hbit : mask.testBit 2 = false := by
    have h := congrArg (fun m : ℕ => m.testBit 2) hm.2
    have hc : (4 : ℕ).testBit 2 = true := by decide
    have hz : (0 : ℕ).testBit 2 = false := by decide
    simpa only [Nat.testBit_and, hc, Bool.and_true, hz] using h
  have hffn : { (projectedReluSitesOfMask mask) with ffnInput := false } =
      projectedReluSitesOfMask mask := by
    simp only [projectedReluSitesOfMask, hbit]
  rw [firstNineSites, hffn]
  exact firstEightGridMask_settings depth hm.1

/-- Mask 675 has all nine selected settings. -/
theorem mask675_firstNineGridMask : firstNineGridMask 675 :=
  ⟨mask675_firstEightGridMask, by decide⟩

/-- Setting bit 4 in mask 675 gives 679, which fails the ninth condition. -/
theorem mask679_not_firstNineGridMask : ¬ firstNineGridMask 679 := by
  intro hm
  have hbit : (679 : ℕ) &&& 4 ≠ 0 := by decide
  exact hbit hm.2

/-- The additive state, write budget, and tied logits for a native mask
retained by all nine steps. The writes are from the realized trajectory. -/
theorem projectedFirstNine_mask_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) {mask : ℕ} (hm : firstNineGridMask mask)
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
  obtain ⟨hsite, hgain⟩ := firstNineGridMask_settings depth hm
  dsimp only
  rw [hgain]
  simpa only [hsite] using
    projectedFirstNine_forward heps depth (projectedReluSitesOfMask mask) layers hdepth E a b

example (depth : ℕ+) :
    firstNineSites (projectedReluSitesOfMask 675) = projectedReluSitesOfMask 675 ∧
      projectedReluGainOfMask depth 675 = CapriMini.residualGain depth :=
  firstNineGridMask_settings depth mask675_firstNineGridMask

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (x : Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let gain := projectedReluGainOfMask 32 675
    let sites := projectedReluSitesOfMask 675
    let act := rmsNorm eps (fun j => max 0 (dense w.up x j))
    projectedBlock eps gain sites w x =
      fun i => x i + gain * rmsNorm eps (dense w.down act) i := by
  have hs := (firstNineGridMask_settings 32 mask675_firstNineGridMask).1
  have hpre : (projectedReluSitesOfMask 675).beforeRelu = false := by decide
  have hpost : (projectedReluSitesOfMask 675).afterRelu = true := by decide
  have hon (v : Fin 32 → ℝ) :
      normAt (1 / 100000) true v = rmsNorm (1 / 100000) v := rfl
  simpa only [hs, hpre, hpost, normAt_false, hon] using projectedBlock_firstNine_eq (1 / 100000)
    (projectedReluGainOfMask 32 675) (projectedReluSitesOfMask 675) w x

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let sites := firstNineSites { beforeRelu := true, operandSum := true }
    let gain := CapriMini.residualGain 32
    let x := rmsNorm eps (tiedInput (fun q => rmsNorm eps (E q)) 0 1)
    let writes := firstSixWrites eps gain sites (List.replicate 32 w) x
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 := by
  have h := projectedFirstNine_forward (eps := 1 / 100000) (by norm_num) 32
    { beforeRelu := true, operandSum := true } (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.1, h.2.1⟩

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let sites := projectedReluSitesOfMask 675
    let gain := projectedReluGainOfMask 32 675
    let layers := List.replicate 32 w
    let x := tiedInput (fun q => rmsNorm eps (E q)) 0 1
    let h := projectedLastState eps gain sites layers E 0 1
    ((firstSixWrites eps gain sites layers x).map meanSquare).sum < 1 / 2 ∧
      ∀ q, projectedLogits eps gain sites layers E 0 1 q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) := by
  have h := projectedFirstNine_mask_forward (eps := 1 / 100000) (by norm_num) 32
    mask675_firstNineGridMask (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.2.1, h.2.2.2⟩

end Transformer.Rotate90.Scale
