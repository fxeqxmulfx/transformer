module

public import Transformer.Rotate90.Scale.ProjectedFirstEleven
public import Transformer.Rotate90.Scale.ProjectedFinalNorm

/-!
# Both pre-ReLU paths after steps 1–11

Source: the two retained masks in “Normalization order and residual scaling matter”,
and the `PRE_RELU`, `BRANCH` and `DOWN_OUTPUT` placements in
`experiments/rotate90_analytic/src/stacks/plain_projected.rs`.
The exact-real forward passes use the same weights and normalized operand
sum. Bit 16 changes the effective epsilon of the residual write.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- The epsilon applied to the raw Down write after combining the two or
three RMSNorms in the two retained paths. The input is the raw Up vector. -/
noncomputable def preReluWriteEpsilon {H : Type*} [Fintype H]
    (eps : ℝ) (beforeRelu : Bool) (u : H → ℝ) : ℝ :=
  eps * ((if beforeRelu then eps * (eps + meanSquare u) else eps) +
    meanSquare (fun j => max 0 (u j)))

/-- The exact change when enabling bit 16, at a common Up vector. -/
theorem preReluWriteEpsilon_difference {H : Type*} [Fintype H] (eps : ℝ) (u : H → ℝ) :
    preReluWriteEpsilon eps true u - preReluWriteEpsilon eps false u =
      eps ^ 2 * (eps + meanSquare u - 1) := by
  simp [preReluWriteEpsilon]
  ring

/-- Enabling bit 16 decreases the effective epsilon precisely below the
unit radicand of the pre-ReLU RMSNorm. -/
theorem preReluWriteEpsilon_lt_iff {H : Type*} [Fintype H] {eps : ℝ}
    (heps : 0 < eps) (u : H → ℝ) :
    preReluWriteEpsilon eps true u < preReluWriteEpsilon eps false u ↔
      eps + meanSquare u < 1 := by
  calc
    _ ↔ preReluWriteEpsilon eps true u - preReluWriteEpsilon eps false u < 0 := sub_lt_zero.symm
    _ ↔ eps ^ 2 * (eps + meanSquare u - 1) < eps ^ 2 * 0 := by
      rw [preReluWriteEpsilon_difference, mul_zero]
    _ ↔ eps + meanSquare u - 1 < 0 := mul_lt_mul_iff_of_pos_left (by positivity)
    _ ↔ _ := sub_lt_zero

/-- Above the unit radicand, bit 16 increases the effective epsilon. -/
theorem preReluWriteEpsilon_gt_iff {H : Type*} [Fintype H] {eps : ℝ}
    (heps : 0 < eps) (u : H → ℝ) :
    preReluWriteEpsilon eps false u < preReluWriteEpsilon eps true u ↔
      1 < eps + meanSquare u := by
  calc
    _ ↔ 0 < preReluWriteEpsilon eps true u - preReluWriteEpsilon eps false u := sub_pos.symm
    _ ↔ eps ^ 2 * 0 < eps ^ 2 * (eps + meanSquare u - 1) := by
      rw [preReluWriteEpsilon_difference, mul_zero]
    _ ↔ 0 < eps + meanSquare u - 1 := mul_lt_mul_iff_of_pos_left (by positivity)
    _ ↔ _ := sub_pos

example :
    preReluWriteEpsilon (1 / 100000) true (fun _ : Fin 32 => 1 / 2) <
      preReluWriteEpsilon (1 / 100000) false (fun _ : Fin 32 => 1 / 2) := by
  apply (preReluWriteEpsilon_lt_iff (by norm_num) _).2
  norm_num [meanSquare]

example :
    preReluWriteEpsilon (1 / 100000) false (fun _ : Fin 32 => 2) <
      preReluWriteEpsilon (1 / 100000) true (fun _ : Fin 32 => 2) := by
  apply (preReluWriteEpsilon_gt_iff (by norm_num) _).2
  norm_num [meanSquare]

/-- A block of either retained path written as an identity skip plus a
single normalized Down write, using the effective epsilon. -/
noncomputable def preReluBlock {C H : Type*} [Fintype C] [Fintype H]
    (eps gain : ℝ) (beforeRelu : Bool) (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  let u := dense w.up x
  let a := fun j => max 0 (u j)
  fun i => x i + gain * rmsNorm (preReluWriteEpsilon eps beforeRelu u) (dense w.down a) i

private theorem dense_down_rmsNorm {C H : Type*} [Fintype C] [Fintype H]
    (eps : ℝ) {eta : ℝ} (heta : 0 < eta) (D : H → C → ℝ) (a : H → ℝ) :
    rmsNorm eps (dense D (rmsNorm eta a)) =
      rmsNorm (eps * (eta + meanSquare a)) (dense D a) := by
  have hr := rmsNorm_radicand_pos heta a
  have hread : dense D (rmsNorm eta a) =
      fun i => dense D a i / Real.sqrt (eta + meanSquare a) := by
    funext i
    simp only [dense, rmsNorm, Finset.sum_div, div_mul_eq_mul_div]
  rw [hread, rmsNorm_div eps _ (Real.sqrt_pos_of_pos hr), Real.sq_sqrt hr.le]

/-- In either of the two retained paths, all normalization on the branch
can be written as one RMSNorm of the raw ReLU Down projection. -/
theorem projectedBlock_firstEleven_preRelu_eq {C H : Type*} [Fintype C] [Fintype H]
    {eps : ℝ} (heps : 0 < eps) (gain : ℝ) (beforeRelu : Bool)
    (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain (firstElevenSites { beforeRelu := beforeRelu }) w x =
      preReluBlock eps gain beforeRelu w x := by
  let u := dense w.up x
  let a := fun j => max 0 (u j)
  cases beforeRelu
  · rw [projectedBlock_firstEleven_eq]
    change (fun i => x i + gain * rmsNorm eps (dense w.down (rmsNorm eps a)) i) =
      fun i => x i + gain * rmsNorm (eps * (eps + meanSquare a)) (dense w.down a) i
    rw [dense_down_rmsNorm eps heps]
  · have hu := rmsNorm_radicand_pos heps u
    let d := Real.sqrt (eps + meanSquare u)
    have hd : 0 < d := Real.sqrt_pos_of_pos hu
    have hrelu : (fun j => max 0 (rmsNorm eps u j)) = fun j => a j / d := by
      funext j
      change max 0 (u j / d) = max 0 (u j) / d
      simpa only [zero_div] using max_div_div_right hd.le (0 : ℝ) (u j)
    rw [projectedBlock_firstEleven_eq]
    change (fun i => x i + gain * rmsNorm eps
      (dense w.down (rmsNorm eps (fun j => max 0 (rmsNorm eps u j)))) i) =
        fun i => x i + gain *
          rmsNorm (eps * (eps * (eps + meanSquare u) + meanSquare a)) (dense w.down a) i
    rw [hrelu, rmsNorm_div eps a hd, show d ^ 2 = eps + meanSquare u from Real.sq_sqrt hu.le,
      dense_down_rmsNorm eps (mul_pos heps hu)]

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32)) (x : Channels (Fin 16) → ℝ) :
    let eps : ℝ := 1 / 100000
    projectedBlock eps (1 / 8) (firstElevenSites { beforeRelu := true }) w x =
      preReluBlock eps (1 / 8) true w x :=
  projectedBlock_firstEleven_preRelu_eq (eps := 1 / 100000) (by norm_num) (1 / 8) true w x

/-- The exact forward equations of masks 675 (off) and 691 (on). Both
paths start from the same operand sum and read the same normalized class
rows. Each block evaluates its effective epsilon on its own current
state. -/
theorem projectedLogits_preReluPath_eq {K H V : Type*} [Fintype K] [Fintype H] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) (beforeRelu : Bool)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b : V) :
    let mask : ℕ := if beforeRelu then 691 else 675
    let gain := CapriMini.residualGain depth
    let rows := fun q => rmsNorm eps (E q)
    let x := tiedInput rows a b
    projectedLogits eps (projectedReluGainOfMask depth mask) (projectedReluSitesOfMask mask)
      layers E a b =
      tiedReadout rows (layers.foldl (fun h w => preReluBlock eps gain beforeRelu w h) x) := by
  let mask : ℕ := if beforeRelu then 691 else 675
  let gain := CapriMini.residualGain depth
  let rows := fun q => rmsNorm eps (E q)
  let x := tiedInput rows a b
  have hm : firstElevenGridMask mask := by
    apply (firstElevenGridMask_iff mask).2
    cases beforeRelu <;> decide
  obtain ⟨hsettings, hgain⟩ := firstElevenGridMask_settings depth hm
  have hpre : (projectedReluSitesOfMask mask).beforeRelu = beforeRelu := by
    cases beforeRelu <;> decide
  have hsites : projectedReluSitesOfMask mask = firstElevenSites { beforeRelu := beforeRelu } := by
    rw [← hsettings]
    simp only [firstElevenSites, firstTenSites, firstNineSites, firstEightSites, firstSevenSites,
      firstSixSites, hpre]
  dsimp only
  rw [show projectedReluGainOfMask depth (if beforeRelu then 691 else 675) = gain from hgain,
    show projectedReluSitesOfMask (if beforeRelu then 691 else 675) = _ from hsites]
  change tiedReadout rows (layers.foldl
    (fun h w => projectedBlock eps gain (firstElevenSites { beforeRelu := beforeRelu }) w h) x) = _
  simp_rw [projectedBlock_firstEleven_preRelu_eq heps]
  rfl

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) (beforeRelu : Bool) :
    let eps : ℝ := 1 / 100000
    let mask : ℕ := if beforeRelu then 691 else 675
    let rows := fun q => rmsNorm eps (E q)
    let layers := List.replicate 32 w
    projectedLogits eps (projectedReluGainOfMask 32 mask) (projectedReluSitesOfMask mask) layers E 0 1 =
      tiedReadout rows (layers.foldl (fun h layer =>
        preReluBlock eps (CapriMini.residualGain 32) beforeRelu layer h) (tiedInput rows 0 1)) :=
  projectedLogits_preReluPath_eq (eps := 1 / 100000) (by norm_num) 32 beforeRelu
    (List.replicate 32 w) E 0 1

end Transformer.Rotate90.Scale
