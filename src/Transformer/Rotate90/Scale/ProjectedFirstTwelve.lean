module

public import Transformer.Rotate90.Scale.ProjectedPreReluNorm

/-!
# The joint forward pass selected by steps 1–12

Source: step 12 of “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`.
Clearing bit 16 selects mask 675 after the first eleven choices.
The statements describe the exact-real forward pass for that mask.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Step 12 applies ReLU directly to Up, with the first eleven settings. -/
def firstTwelveSites : ProjectedSites :=
  firstElevenSites { beforeRelu := false }

/-- A retained mask with the pre-ReLU normalization disabled. -/
def firstTwelveGridMask (mask : ℕ) : Prop :=
  firstElevenGridMask mask ∧ mask &&& 16 = 0

/-- Step 12 leaves exactly mask 675 in the projected grid. -/
theorem firstTwelveGridMask_iff (mask : ℕ) :
    firstTwelveGridMask mask ↔ mask = 675 := by
  rw [firstTwelveGridMask, firstElevenGridMask_iff]
  constructor
  · rintro ⟨rfl | rfl, hbit⟩
    · rfl
    · exact ((by decide : (691 : ℕ) &&& 16 ≠ 0) hbit).elim
  · rintro rfl
    decide

/-- Decode the normalization placements and gain of the selected native mask. -/
theorem firstTwelveGridMask_settings (depth : ℕ+) {mask : ℕ} (hm : firstTwelveGridMask mask) :
    projectedReluSitesOfMask mask = firstTwelveSites ∧
      projectedReluGainOfMask depth mask = CapriMini.residualGain depth := by
  obtain ⟨hsite, hgain⟩ := firstElevenGridMask_settings depth hm.1
  have hpre : (projectedReluSitesOfMask mask).beforeRelu = false := by
    rw [(firstTwelveGridMask_iff mask).1 hm]
    decide
  refine ⟨hsite.symm.trans ?_, hgain⟩
  simp only [firstTwelveSites, firstElevenSites, firstTenSites, firstNineSites,
    firstEightSites, firstSevenSites, firstSixSites, hpre]

variable {H : Type*} [Fintype H]

/-- A selected block adds the scaled, normalized Down result to its input.
Down reads normalized ReLU activations of the raw Up result. -/
theorem projectedBlock_firstTwelve_eq {C : Type*} [Fintype C]
    (eps gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    let act := rmsNorm eps (fun j => max 0 (dense w.up x j))
    projectedBlock eps gain firstTwelveSites w x =
      fun i => x i + gain * rmsNorm eps (dense w.down act) i :=
  projectedBlock_firstEleven_eq eps gain { beforeRelu := false } w x

/-- The selected stack adds its realized writes to the normalized operand sum.
The writes have total squared RMS below one half. Each candidate logit has
that candidate's embedding-row divisor. -/
theorem projectedFirstTwelve_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := CapriMini.residualGain depth
    let rows := fun q => rmsNorm eps (E q)
    let x := tiedInput rows a b
    let writes := firstSixWrites eps gain firstTwelveSites layers x
    let h := projectedLastState eps gain firstTwelveSites layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain firstTwelveSites layers E a b q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) :=
  projectedFirstEleven_forward heps depth { beforeRelu := false } layers hdepth E a b

example (depth : ℕ+) :
    projectedReluSitesOfMask 675 = firstTwelveSites ∧
      projectedReluGainOfMask depth 675 = CapriMini.residualGain depth :=
  firstTwelveGridMask_settings depth ((firstTwelveGridMask_iff 675).2 rfl)

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (x : Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let gain := CapriMini.residualGain 32
    let act := rmsNorm eps (fun j => max 0 (dense w.up x j))
    projectedBlock eps gain firstTwelveSites w x =
      fun i => x i + gain * rmsNorm eps (dense w.down act) i :=
  projectedBlock_firstTwelve_eq (1 / 100000) (CapriMini.residualGain 32) w x

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let gain := CapriMini.residualGain 32
    let x := tiedInput (fun q => rmsNorm eps (E q)) 0 1
    let writes := firstSixWrites eps gain firstTwelveSites (List.replicate 32 w) x
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 := by
  have h := projectedFirstTwelve_forward (eps := 1 / 100000) (by norm_num) 32
    (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.1, h.2.1⟩

end Transformer.Rotate90.Scale
