module

public import Transformer.Rotate90.Scale.ProjectedFirstNine
public import Transformer.Rotate90.Scale.ProjectedOperandSumNorm
import Mathlib.Data.Nat.Bitwise

/-!
# The joint forward pass selected by steps 1–10

Source: step 10 of “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`.
The native mask retains the normalized individual rows and clears bit
2048, the RMSNorm of their sum after the denominator quarter-turn.
The forward equations are over the reals.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- Step 10 uses the sum of the two normalized operands directly. -/
def firstTenSites (sites : ProjectedSites) : ProjectedSites :=
  firstNineSites { sites with operandSum := false }

variable {H : Type*} [Fintype H]

/-- The stack of blocks selected by the first nine steps starts from the
sum of the normalized rows, with the denominator quarter-turned. -/
theorem projectedLastState_firstTen_eq {K V : Type*} [Fintype K]
    (eps gain : ℝ) (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) :
    let rows := fun q => rmsNorm eps (E q)
    let step := fun h w => projectedBlock eps gain (firstNineSites sites) w h
    projectedLastState eps gain (firstTenSites sites) layers E a b =
      layers.foldl step (tiedInput rows a b) :=
  (projectedLastState_operandSum_pair eps gain (firstNineSites sites) layers E a b).1

/-- Starting directly from the sum retains the additive trajectory and
depth-scaled local write budget. The class divisors come from the shared
normalized embedding rows. -/
theorem projectedFirstTen_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := CapriMini.residualGain depth
    let selected := firstTenSites sites
    let rows := fun q => rmsNorm eps (E q)
    let x := tiedInput rows a b
    let writes := firstSixWrites eps gain selected layers x
    let h := projectedLastState eps gain selected layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain selected layers E a b q =
        tiedReadout E h q / Real.sqrt (eps + meanSquare (E q)) :=
  projectedFirstNine_forward heps depth { sites with operandSum := false } layers hdepth E a b

/-- An admissible first-nine mask with the native operand-sum bit clear. -/
def firstTenGridMask (mask : ℕ) : Prop :=
  firstNineGridMask mask ∧ mask &&& 2048 = 0

/-- Steps 1–10 of “Normalization order and residual scaling matter” leave just the
two RMSNorm bits on either side of ReLU. The native mask therefore has
exactly four possible values. -/
theorem firstTenGridMask_iff (mask : ℕ) :
    firstTenGridMask mask ↔ mask = 643 ∨ mask = 659 ∨ mask = 675 ∨ mask = 691 := by
  constructor
  · rintro ⟨⟨⟨⟨hbound, hrelu, _, hseven⟩, hrows⟩, hffn⟩, hsum⟩
    have hlayout : (65535 : ℕ) =
        (4096 ||| 32768) ||| firstSevenBitMask ||| 131 ||| 4 ||| 2048 ||| 16 ||| 32 := by
      decide
    have hform : mask = 643 ||| (mask &&& 16) ||| (mask &&& 32) := by
      calc
        mask = mask &&& 65535 := (Nat.and_two_pow_sub_one_of_lt_two_pow (n := 16) hbound).symm
        _ = _ := by
          simp only [hlayout, Nat.and_or_distrib_left, hrelu, hseven, hrows, hffn, hsum]
          rfl
    have h16 : mask &&& 16 = (mask.testBit 4).toNat * 16 := Nat.and_two_pow mask 4
    have h32 : mask &&& 32 = (mask.testBit 5).toNat * 32 := Nat.and_two_pow mask 5
    rw [h16, h32] at hform
    cases h4 : mask.testBit 4 <;> cases h5 : mask.testBit 5 <;> simp only [h4, h5] at hform
    · exact Or.inl (hform.trans (by decide))
    · exact Or.inr (Or.inr (Or.inl (hform.trans (by decide))))
    · exact Or.inr (Or.inl (hform.trans (by decide)))
    · exact Or.inr (Or.inr (Or.inr (hform.trans (by decide))))
  · rintro (rfl | rfl | rfl | rfl) <;>
      unfold firstTenGridMask firstNineGridMask firstEightGridMask firstSevenGridMask <;>
      decide

/-- Decode all ten selected settings in a retained ReLU mask. -/
theorem firstTenGridMask_settings (depth : ℕ+) {mask : ℕ} (hm : firstTenGridMask mask) :
    firstTenSites (projectedReluSitesOfMask mask) = projectedReluSitesOfMask mask ∧
      projectedReluGainOfMask depth mask = CapriMini.residualGain depth := by
  have hbit : mask.testBit 11 = false := by
    have h := congrArg (fun m : ℕ => m.testBit 11) hm.2
    have hc : (2048 : ℕ).testBit 11 = true := by decide
    have hz : (0 : ℕ).testBit 11 = false := by decide
    simpa only [Nat.testBit_and, hc, Bool.and_true, hz] using h
  have hsum : { (projectedReluSitesOfMask mask) with operandSum := false } =
      projectedReluSitesOfMask mask := by
    simp only [projectedReluSitesOfMask, hbit]
  rw [firstTenSites, hsum]
  exact firstNineGridMask_settings depth hm.1

/-- Mask 675 has all ten selected settings. -/
theorem mask675_firstTenGridMask : firstTenGridMask 675 :=
  ⟨mask675_firstNineGridMask, by decide⟩

/-- Mask 2723 has the operand-sum bit set and fails the tenth condition. -/
theorem mask2723_not_firstTenGridMask : ¬ firstTenGridMask 2723 := by
  intro hm
  have hbit : (2723 : ℕ) &&& 2048 ≠ 0 := by decide
  exact hbit hm.2

/-- The forward state, local write bounds, and tied logits for a native
mask retained by all ten steps. The writes follow the realized states. -/
theorem projectedFirstTen_mask_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) {mask : ℕ} (hm : firstTenGridMask mask)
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
  obtain ⟨hsite, hgain⟩ := firstTenGridMask_settings depth hm
  dsimp only
  rw [hgain]
  simpa only [hsite] using
    projectedFirstTen_forward heps depth (projectedReluSitesOfMask mask) layers hdepth E a b

example (depth : ℕ+) :
    firstTenSites (projectedReluSitesOfMask 675) = projectedReluSitesOfMask 675 ∧
      projectedReluGainOfMask depth 675 = CapriMini.residualGain depth :=
  firstTenGridMask_settings depth mask675_firstTenGridMask

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let gain := projectedReluGainOfMask 32 675
    let sites := projectedReluSitesOfMask 675
    let layers := List.replicate 32 w
    let x := tiedInput (fun q => rmsNorm eps (E q)) 0 1
    projectedLastState eps gain sites layers E 0 1 =
      layers.foldl (fun h layer => projectedBlock eps gain sites layer h) x := by
  have hten := (firstTenGridMask_settings 32 mask675_firstTenGridMask).1
  have hnine := (firstNineGridMask_settings 32 mask675_firstNineGridMask).1
  simpa only [hten, hnine] using projectedLastState_firstTen_eq (1 / 100000)
    (projectedReluGainOfMask 32 675) (projectedReluSitesOfMask 675) (List.replicate 32 w) E 0 1

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    let sites := firstTenSites { beforeRelu := true, afterRelu := true }
    let gain := CapriMini.residualGain 32
    let x := tiedInput (fun q => rmsNorm eps (E q)) 0 1
    let writes := firstSixWrites eps gain sites (List.replicate 32 w) x
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 := by
  have h := projectedFirstTen_forward (eps := 1 / 100000) (by norm_num) 32
    { beforeRelu := true, afterRelu := true } (List.replicate 32 w) (by simp) E 0 1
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
  have h := projectedFirstTen_mask_forward (eps := 1 / 100000) (by norm_num) 32
    mask675_firstTenGridMask (List.replicate 32 w) (by simp) E 0 1
  exact ⟨h.2.1, h.2.2.2⟩

end Transformer.Rotate90.Scale
