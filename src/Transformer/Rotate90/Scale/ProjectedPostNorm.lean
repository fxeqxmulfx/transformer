module

public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# RMSNorm after the projected residual addition

Source: bit 1024 in the projected ReLU grid described in “Normalization
across the projected FFN” in the experiment README, and the final
`normalize_rows` in `experiments/rotate90_analytic/src/stacks/program.rs`.
The exact-real forward pass separates the change at a common layer input
from its effect on a stack. With the other normalization sites disabled,
positive homogeneity transports a common scale all the way to the logits.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- The optional normalization at the end of a projected block sends the
state to a positive multiple of itself, with the experiment's positive
epsilon also covering a zero state. -/
theorem normAt_posMul {C : Type*} [Fintype C] {eps : ℝ} (heps : 0 < eps)
    (on : Bool) (x : C → ℝ) :
    ∃ s : ℝ, 0 < s ∧ normAt eps on x = fun i => s * x i := by
  cases on
  · exact ⟨1, zero_lt_one, by simp⟩
  · have hd : 0 < Real.sqrt (eps + meanSquare x) :=
      Real.sqrt_pos_of_pos (rmsNorm_radicand_pos heps x)
    refine ⟨(Real.sqrt (eps + meanSquare x))⁻¹, inv_pos.mpr hd, ?_⟩
    funext i
    change x i / Real.sqrt (eps + meanSquare x) = _
    rw [div_eq_mul_inv, mul_comm]

/-- A final RMSNorm acts by one common positive factor on every tied score. -/
theorem tiedReadout_normAt_posMul {C V : Type*} [Fintype C] {eps : ℝ} (heps : 0 < eps)
    (on : Bool) (E : V → C → ℝ) (x : C → ℝ) :
    ∃ t : ℝ, 0 < t ∧ ∀ q : V, tiedReadout E (normAt eps on x) q = t * tiedReadout E x q := by
  obtain ⟨t, ht, hx⟩ := normAt_posMul heps on x
  exact ⟨t, ht, fun q => by rw [hx, Rotate90.readout_mul]⟩

/-- Bit 1024 normalizes the complete residual sum of the corresponding
block with bit 1024 clear. The other switches and the layer input are shared. -/
theorem projectedBlock_afterAddition_eq {C H : Type*} [Fintype C] [Fintype H]
    (eps gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain { sites with afterAddition := true } w x =
      rmsNorm eps (projectedBlock eps gain { sites with afterAddition := false } w x) := by
  rfl

open scoped BigOperators

/-- RMSNorm of a state with only one possibly nonzero coordinate, as used
in the projected depth-32 example. -/
theorem normAt_singleCoordinate {C : Type*} [Fintype C] [DecidableEq C]
    (eps : ℝ) (channel : C) (a : ℝ) :
    normAt eps true (fun i => if i = channel then a else 0) =
      fun i => if i = channel then a / Real.sqrt (eps + a ^ 2 / (Fintype.card C : ℝ)) else 0 := by
  have hmean : meanSquare (fun i => if i = channel then a else 0) =
      a ^ 2 / (Fintype.card C : ℝ) := by
    unfold meanSquare
    rw [Finset.sum_eq_single channel (fun j _ hj => by simp [hj]) (by simp)]
    simp
  funext i
  change (if i = channel then a else 0) /
      Real.sqrt (eps + meanSquare (fun j => if j = channel then a else 0)) = _
  rw [hmean]
  by_cases hi : i = channel <;> simp [hi]

/-- The squared RMS of a normalized single-coordinate state is below one
at any positive width in the projected model. -/
theorem singleCoordinate_norm_meanSquare_lt_one {eps width : ℝ} (heps : 0 < eps)
    (hwidth : 0 < width) (a : ℝ) :
    (a / Real.sqrt (eps + a ^ 2 / width)) ^ 2 / width < 1 := by
  have hpos : 0 < eps + a ^ 2 / width := by positivity
  rw [div_pow, div_right_comm, Real.sq_sqrt hpos.le, div_lt_one hpos]
  linarith

example : ((2 : ℝ) / Real.sqrt (1 / 100000 + (2 : ℝ) ^ 2 / 32)) ^ 2 / 32 < 1 :=
  singleCoordinate_norm_meanSquare_lt_one (by norm_num) (by norm_num) 2

/-- For a positive state coordinate, compare a normalized and linearly
rescaled coordinate to the original by comparing the multiplier to the divisor. -/
theorem singleCoordinate_norm_compare {eps width a : ℝ} (heps : 0 < eps)
    (hwidth : 0 < width) (ha : 0 < a) (multiplier : ℝ) :
    let d := Real.sqrt (eps + a ^ 2 / width)
    (a / d * multiplier < a ↔ multiplier < d) ∧ (a < a / d * multiplier ↔ d < multiplier) := by
  have hd : 0 < Real.sqrt (eps + a ^ 2 / width) := by positivity
  dsimp only
  rw [div_mul_eq_mul_div, div_lt_iff₀ hd, lt_div_iff₀ hd, mul_lt_mul_iff_of_pos_left ha,
    mul_lt_mul_iff_of_pos_left ha]
  simp

example : let d := Real.sqrt ((1 / 100000 : ℝ) + (2 : ℝ) ^ 2 / 32)
    ((2 : ℝ) / d * 3 < 2 ↔ 3 < d) ∧ (2 < (2 : ℝ) / d * 3 ↔ d < 3) :=
  singleCoordinate_norm_compare (by norm_num) (by norm_num) (by norm_num) 3

private theorem dense_mul_input {C H : Type*} [Fintype C] (w : C → H → ℝ)
    (s : ℝ) (x : C → ℝ) :
    dense w (fun i => s * x i) = fun j => s * dense w x j := by
  funext j
  simp only [dense, Finset.mul_sum, mul_assoc]

private theorem rawBlock_mul {C H : Type*} [Fintype C] [Fintype H]
    (eps gain : ℝ) (w : ProjectedLayer C H) (s : ℝ) (hs : 0 ≤ s) (x : C → ℝ) :
    projectedBlock eps gain {} w (fun i => s * x i) =
      fun i => s * projectedBlock eps gain {} w x i := by
  have hrelu :
      (fun j => max 0 (dense w.up (fun i => s * x i) j)) =
        fun j => s * max 0 (dense w.up x j) := by
    rw [dense_mul_input]
    funext j
    rw [mul_max_of_nonneg _ _ hs, mul_zero]
  unfold projectedBlock projectedWrite projectedScaledWrite projectedDown
  simp only [normAt_false, hrelu]
  rw [dense_mul_input]
  funext i
  ring

private theorem foldl_afterAddition_mul {C H : Type*} [Fintype C] [Fintype H]
    {eps : ℝ} (heps : 0 < eps) (gain : ℝ) (layers : List (ProjectedLayer C H))
    (x y : C → ℝ) (s : ℝ) (hs : 0 < s) (hy : y = fun i => s * x i) :
    ∃ t : ℝ, 0 < t ∧
      layers.foldl (fun z w => projectedBlock eps gain { afterAddition := true } w z) y =
        fun i => t * layers.foldl (fun z w => projectedBlock eps gain {} w z) x i := by
  induction layers generalizing x y s with
  | nil => exact ⟨s, hs, hy⟩
  | cons w layers ih =>
    obtain ⟨r, hr, hnorm⟩ := normAt_posMul heps true (projectedBlock eps gain {} w y)
    have hstep : projectedBlock eps gain { afterAddition := true } w y =
        fun i => (r * s) * projectedBlock eps gain {} w x i := by
      change normAt eps true (projectedBlock eps gain {} w y) = _
      rw [hnorm, hy, rawBlock_mul eps gain w s hs.le]
      funext i
      ring
    exact ih _ _ _ (mul_pos hr hs) hstep

/-- In the projected ReLU grid with every other normalization site off,
bit 1024 rescales all logits of a given input by a shared positive factor.
The factor may depend on the weights, depth and input. -/
theorem projectedLogits_afterAddition_posMul {K H V : Type*}
    [Fintype K] [Fintype H] [Fintype V] {eps : ℝ} (heps : 0 < eps) (gain : ℝ)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b : V) :
    ∃ t : ℝ, 0 < t ∧ ∀ q : V,
      projectedLogits eps gain { afterAddition := true } layers E a b q =
        t * projectedLogits eps gain {} layers E a b q := by
  let x := tiedInput E a b
  obtain ⟨t, ht, hstate⟩ := foldl_afterAddition_mul heps gain layers x x 1 zero_lt_one (by simp)
  refine ⟨t, ht, fun q => ?_⟩
  change tiedReadout E
    (layers.foldl (fun z w => projectedBlock eps gain { afterAddition := true } w z) x) q =
      t * tiedReadout E (layers.foldl (fun z w => projectedBlock eps gain {} w z) x) q
  rw [hstate, Rotate90.readout_mul]

/-- With every other normalization site off, bit 1024 preserves all strict
logit comparisons, so it preserves the set of maximizing classes. -/
theorem projectedLogits_afterAddition_order {K H V : Type*}
    [Fintype K] [Fintype H] [Fintype V] {eps : ℝ} (heps : 0 < eps) (gain : ℝ)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ)
    (a b q r : V) :
    projectedLogits eps gain { afterAddition := true } layers E a b q <
        projectedLogits eps gain { afterAddition := true } layers E a b r ↔
      projectedLogits eps gain {} layers E a b q < projectedLogits eps gain {} layers E a b r := by
  obtain ⟨t, ht, h⟩ := projectedLogits_afterAddition_posMul heps gain layers E a b
  rw [h q, h r, mul_lt_mul_iff_of_pos_left ht]

example : ∃ t : ℝ, 0 < t ∧
    normAt (1 / 100000) true (fun _ : Fin 32 => 0) = fun _ => t * 0 :=
  normAt_posMul (by norm_num) true _

example (E : Fin 97 → Fin 32 → ℝ) (x : Fin 32 → ℝ) :
    ∃ t : ℝ, 0 < t ∧ ∀ q : Fin 97,
      tiedReadout E (normAt (1 / 100000) true x) q = t * tiedReadout E x q :=
  tiedReadout_normAt_posMul (by norm_num) true E x

example (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    ∃ t : ℝ, 0 < t ∧ ∀ q : Fin 97,
      projectedLogits (1 / 100000) 1 { afterAddition := true } layers E 0 1 q =
        t * projectedLogits (1 / 100000) 1 {} layers E 0 1 q :=
  projectedLogits_afterAddition_posMul (by norm_num) 1 layers E 0 1

example (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
    (E : Fin 97 → Channels (Fin 16) → ℝ) :
    projectedLogits (1 / 100000) 1 { afterAddition := true } layers E 0 1 0 <
        projectedLogits (1 / 100000) 1 { afterAddition := true } layers E 0 1 2 ↔
      projectedLogits (1 / 100000) 1 {} layers E 0 1 0 <
        projectedLogits (1 / 100000) 1 {} layers E 0 1 2 :=
  projectedLogits_afterAddition_order (by norm_num) 1 layers E 0 1 0 2

end Transformer.Rotate90.Scale
