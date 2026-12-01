module

public import Transformer.Rotate90.Scale.ProjectedFirstTen

/-!
# The joint forward pass selected by steps 1–11

Source: step 11 of “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`.
Bit 32 normalizes the ReLU activations before Down. The native masks
have the same residual gain and may still differ at bit 16 before ReLU.
The forward equations are over the reals.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Step 11 sends normalized ReLU activations to Down. -/
def firstElevenSites (sites : ProjectedSites) : ProjectedSites :=
  firstTenSites { sites with afterRelu := true }

variable {H : Type*} [Fintype H]

/-- The skip remains the current state. Down reads the normalized
activation, and its output is normalized and scaled before addition. -/
theorem projectedBlock_firstEleven_eq {C : Type*} [Fintype C]
    (eps gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    let pre := normAt eps sites.beforeRelu (dense w.up x)
    let act := rmsNorm eps (fun j => max 0 (pre j))
    projectedBlock eps gain (firstElevenSites sites) w x =
      fun i => x i + gain * rmsNorm eps (dense w.down act) i :=
  projectedBlock_firstNine_eq eps gain { sites with operandSum := false, afterRelu := true } w x

/-- The eleven settings give the same additive state and write bound
from the two normalized operand rows. The activations feeding each
Down projection are normalized on the realized trajectory. -/
theorem projectedFirstEleven_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := CapriMini.residualGain depth
    let selected := firstElevenSites sites
    let rows := fun q => rmsNorm eps (E q)
    let x := tiedInput rows a b
    let writes := firstSixWrites eps gain selected layers x
    let h := projectedLastState eps gain selected layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain selected layers E a b q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) :=
  projectedFirstTen_forward heps depth { sites with afterRelu := true } layers hdepth E a b

/-- An admissible first-ten mask with post-ReLU RMSNorm enabled. -/
def firstElevenGridMask (mask : ℕ) : Prop :=
  firstTenGridMask mask ∧ mask &&& 32 = 32

/-- Exactly the two native masks that differ at the pre-ReLU bit pass
all eleven settings in the article. -/
theorem firstElevenGridMask_iff (mask : ℕ) :
    firstElevenGridMask mask ↔ mask = 675 ∨ mask = 691 := by
  rw [firstElevenGridMask, firstTenGridMask_iff]
  constructor
  · rintro ⟨rfl | rfl | rfl | rfl, hbit⟩
    · exact ((by decide : (643 : ℕ) &&& 32 ≠ 32) hbit).elim
    · exact ((by decide : (659 : ℕ) &&& 32 ≠ 32) hbit).elim
    · exact Or.inl rfl
    · exact Or.inr rfl
  · rintro (rfl | rfl) <;> decide

/-- Decode the gain and normalization sites of every retained mask. -/
theorem firstElevenGridMask_settings (depth : ℕ+) {mask : ℕ} (hm : firstElevenGridMask mask) :
    firstElevenSites (projectedReluSitesOfMask mask) = projectedReluSitesOfMask mask ∧
      projectedReluGainOfMask depth mask = CapriMini.residualGain depth := by
  have hbit : mask.testBit 5 = true := by
    have h := congrArg (fun m : ℕ => m.testBit 5) hm.2
    have hb : (32 : ℕ).testBit 5 = true := by decide
    simpa only [Nat.testBit_and, hb, Bool.and_true] using h
  have hact : { (projectedReluSitesOfMask mask) with afterRelu := true } =
      projectedReluSitesOfMask mask := by
    simp only [projectedReluSitesOfMask, hbit]
  rw [firstElevenSites, hact]
  exact firstTenGridMask_settings depth hm.1

/-- The realized write trajectory and tied scores, specialized to any
native mask that passes all eleven settings. -/
theorem projectedFirstEleven_mask_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) {mask : ℕ} (hm : firstElevenGridMask mask)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := projectedReluGainOfMask depth mask
    let sites := projectedReluSitesOfMask mask
    let rows := fun q => rmsNorm eps (E q)
    let x := tiedInput rows a b
    let writes := firstSixWrites eps gain sites layers x
    let h := projectedLastState eps gain sites layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain sites layers E a b q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) := by
  obtain ⟨hsite, hgain⟩ := firstElevenGridMask_settings depth hm
  dsimp only
  rw [hgain]
  simpa only [hsite] using
    projectedFirstEleven_forward heps depth (projectedReluSitesOfMask mask) layers hdepth E a b

example (depth : ℕ+) :
    firstElevenSites (projectedReluSitesOfMask 675) = projectedReluSitesOfMask 675 ∧
      projectedReluGainOfMask depth 675 = CapriMini.residualGain depth :=
  firstElevenGridMask_settings depth ((firstElevenGridMask_iff 675).2 (Or.inl rfl))

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (x : Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let gain := CapriMini.residualGain 32
    let act := rmsNorm eps (fun j => max 0 (rmsNorm eps (dense w.up x) j))
    projectedBlock eps gain (firstElevenSites { beforeRelu := true }) w x =
      fun i => x i + gain * rmsNorm eps (dense w.down act) i :=
  projectedBlock_firstEleven_eq (1 / 100000) (CapriMini.residualGain 32) { beforeRelu := true } w x

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let sites := firstElevenSites { beforeRelu := false }
    let gain := CapriMini.residualGain 32
    let x := tiedInput (fun q => rmsNorm eps (E q)) 0 1
    let writes := firstSixWrites eps gain sites (List.replicate 32 w) x
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 := by
  have h := projectedFirstEleven_forward (eps := 1 / 100000) (by norm_num) 32
    { beforeRelu := false } (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.1, h.2.1⟩

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let sites := projectedReluSitesOfMask 691
    let gain := projectedReluGainOfMask 32 691
    let layers := List.replicate 32 w
    let x := tiedInput (fun q => rmsNorm eps (E q)) 0 1
    let h := projectedLastState eps gain sites layers E 0 1
    ((firstSixWrites eps gain sites layers x).map meanSquare).sum < 1 / 2 ∧
      ∀ q, projectedLogits eps gain sites layers E 0 1 q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) := by
  have h := projectedFirstEleven_mask_forward (eps := 1 / 100000) (by norm_num) 32
    ((firstElevenGridMask_iff 691).2 (Or.inr rfl)) (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.2.1, h.2.2.2⟩

end Transformer.Rotate90.Scale
