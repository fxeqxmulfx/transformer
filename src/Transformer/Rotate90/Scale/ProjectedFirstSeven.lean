module

public import Transformer.Rotate90.Scale.ProjectedFirstSix

/-!
# The joint forward pass selected by steps 1–7

Source: steps 1–7 of “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`.
Step 7 carries mask 675 forward with bit 64 clear. The mask encoding is
from `src/stacks/program.rs` and `projected_grid_masks` in `src/sweep/depth.rs`
of the same experiment. The forward theorem is in exact real arithmetic.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Step 7 clears final-state RMSNorm. Steps 2–6 supply the other fixed
normalization sites, and step 1 supplies the positive-depth residual gain. -/
def firstSevenSites (sites : ProjectedSites) : ProjectedSites :=
  firstSixSites { sites with finalState := false }

variable {H : Type*} [Fintype H]

/-- The joint block keeps the identity skip and adds the normalized Down
write at the prescribed gain. Final-state RMSNorm is outside every block. -/
theorem projectedBlock_firstSeven_eq {C : Type*} [Fintype C]
    (eps gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain (firstSevenSites sites) w x =
      fun i => x i + gain * rmsNorm eps (projectedDown eps sites w x) i :=
  projectedBlock_firstSix_eq eps gain { sites with finalState := false } w x

/-- The selected steps give one additive trajectory with depth-scaled
local writes. The tied readout uses that final state directly. -/
theorem projectedFirstSeven_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := CapriMini.residualGain depth
    let selected := firstSevenSites sites
    let rows := fun q => normAt eps selected.embeddingRows (E q)
    let x := normAt eps selected.operandSum (tiedInput rows a b)
    let writes := firstSixWrites eps gain selected layers x
    let h := projectedLastState eps gain selected layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain selected layers E a b q = tiedReadout rows h q :=
  projectedFirstSix_forward heps depth (firstSevenSites sites) layers hdepth E a b

/-- Decode the normalization sites of a mask in the shared-embedding
ReLU grid. Its three embedding bits agree, so bit 0 controls all reads. -/
def projectedReluSitesOfMask (mask : ℕ) : ProjectedSites where
  embeddingRows := mask.testBit 0
  operandSum := mask.testBit 11
  ffnInput := mask.testBit 2
  skip := mask.testBit 3
  beforeRelu := mask.testBit 4
  afterRelu := mask.testBit 5
  downOutput := mask.testBit 9
  afterScale := mask.testBit 13
  afterAddition := mask.testBit 10
  finalState := mask.testBit 6
  logits := mask.testBit 8

/-- Decode the native NO_GAIN bit of the projected stack. -/
noncomputable def projectedReluGainOfMask (depth : ℕ+) (mask : ℕ) : ℝ :=
  if mask.testBit 14 then 1 else CapriMini.residualGain depth

/-- The seven bits fixed by the selected steps in the native mask. -/
def firstSevenBitMask : ℕ := 16384 ||| 8192 ||| 512 ||| 8 ||| 1024 ||| 256 ||| 64

/-- A 16-bit ReLU grid mask with shared embedding flags and the specified
settings for steps 1–7. Of the seven selected bits, only bit 512 is set. -/
def firstSevenGridMask (mask : ℕ) : Prop :=
  mask < 65536 ∧
    mask &&& (4096 ||| 32768) = 0 ∧
    (mask &&& 131 = 0 ∨ mask &&& 131 = 131) ∧
    mask &&& firstSevenBitMask = 512

/-- The native mask criterion fixes exactly the selected sites and gain
in the decoded model. The other sites retain their mask values. -/
theorem firstSevenGridMask_settings (depth : ℕ+) {mask : ℕ} (hm : firstSevenGridMask mask) :
    firstSevenSites (projectedReluSitesOfMask mask) = projectedReluSitesOfMask mask ∧
      projectedReluGainOfMask depth mask = CapriMini.residualGain depth := by
  have hbit (n : ℕ) (hn : firstSevenBitMask.testBit n = true) :
      mask.testBit n = (512 : ℕ).testBit n := by
    have h := congrArg (fun m : ℕ => m.testBit n) hm.2.2.2
    simpa only [Nat.testBit_and, hn, Bool.and_true] using h
  have h3 : mask.testBit 3 = false := (hbit 3 (by decide)).trans (by decide)
  have h6 : mask.testBit 6 = false := (hbit 6 (by decide)).trans (by decide)
  have h8 : mask.testBit 8 = false := (hbit 8 (by decide)).trans (by decide)
  have h9 : mask.testBit 9 = true := (hbit 9 (by decide)).trans (by decide)
  have h10 : mask.testBit 10 = false := (hbit 10 (by decide)).trans (by decide)
  have h13 : mask.testBit 13 = false := (hbit 13 (by decide)).trans (by decide)
  have h14 : mask.testBit 14 = false := (hbit 14 (by decide)).trans (by decide)
  constructor
  · simp only [firstSevenSites, firstSixSites, projectedReluSitesOfMask, h3, h6, h8, h9, h10, h13]
  · simp [projectedReluGainOfMask, h14]

/-- Mask 675 belongs to the shared-embedding ReLU grid and survives all
seven selected steps, including the choice to clear bit 64. -/
theorem mask675_firstSevenGridMask : firstSevenGridMask 675 := by
  unfold firstSevenGridMask firstSevenBitMask
  decide

/-- The forward theorem applies directly to the decoded native mask in
the selected family. Its logits are the ordinary tied dot products. -/
theorem projectedFirstSeven_mask_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) {mask : ℕ} (hm : firstSevenGridMask mask)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := projectedReluGainOfMask depth mask
    let sites := projectedReluSitesOfMask mask
    let rows := fun q => normAt eps sites.embeddingRows (E q)
    let x := normAt eps sites.operandSum (tiedInput rows a b)
    let writes := firstSixWrites eps gain sites layers x
    let h := projectedLastState eps gain sites layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain sites layers E a b q = tiedReadout rows h q := by
  obtain ⟨hsite, hgain⟩ := firstSevenGridMask_settings depth hm
  dsimp only
  rw [hgain]
  simpa only [hsite] using
    projectedFirstSeven_forward heps depth (projectedReluSitesOfMask mask) layers hdepth E a b

example : projectedReluSitesOfMask 675 =
    { embeddingRows := true, afterRelu := true, downOutput := true } := rfl

example (depth : ℕ+) :
    firstSevenSites (projectedReluSitesOfMask 675) = projectedReluSitesOfMask 675 ∧
      projectedReluGainOfMask depth 675 = CapriMini.residualGain depth :=
  firstSevenGridMask_settings depth mask675_firstSevenGridMask

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let layers := List.replicate 32 w
    let sites := projectedReluSitesOfMask 675
    let gain := projectedReluGainOfMask 32 675
    let h := projectedLastState eps gain sites layers E 0 1
    ∀ q, projectedLogits eps gain sites layers E 0 1 q =
      tiedReadout (fun j => rmsNorm eps (E j)) h q :=
  (projectedFirstSeven_mask_forward (by norm_num) 32 mask675_firstSevenGridMask
    (List.replicate 32 w) (by simp) E 0 1).2.2.2

end Transformer.Rotate90.Scale
