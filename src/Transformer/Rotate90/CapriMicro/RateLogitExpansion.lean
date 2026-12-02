module

public import Transformer.Rotate90.CapriMicro.RateRmsExpansion
public import Transformer.Rotate90.CapriMicro.RowRightTangent

/-!
# Quadratic logit bounds for the mask-675 rate ray

Sources: the mask-675 forward pass and the affine update in
`review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The same estimates for a row of the shared table follow that row
into the operand sum and the readout. The propagation uses the base
weights, the affine direction and an upper bound on the rate.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Projected (embedding)
open RateExpansion
open Filter Set
open scoped Topology

/-- Each weight coordinate is affine in the trial rate. -/
def affineWeights {pairs ffnWidth depth : ℕ+} (w dw : Weights pairs ffnWidth depth)
    (t : ℝ) : Weights pairs ffnWidth depth := fun i => w i + t * dw i

/-- A finite dot product, with both factors allowed to vary. -/
def rateDot {I : Type*} [Fintype I] (stop : ℝ) (x y : I → RateExpansion) : RateExpansion :=
  RateExpansion.sum fun i => RateExpansion.mul stop (x i) (y i)

theorem rateDot_contains {I : Type*} [Fintype I] {t stop : ℝ} {x y : I → RateExpansion}
    {u v : I → ℝ} (ht : 0 ≤ t) (hle : t ≤ stop)
    (hx : ∀ i, (x i).Contains t (u i)) (hy : ∀ i, (y i).Contains t (v i)) :
    (rateDot stop x y).Contains t (∑ i, u i * v i) :=
  contains_sum fun i => contains_mul ht hle (hx i) (hy i)

variable {pairs ffnWidth depth : ℕ+}

/-- Estimate the shared RMS-normalized table along a direction. -/
noncomputable def rateRows (stop : ℝ) (w dw : Weights pairs ffnWidth depth)
    (q : Token) : Channel pairs → RateExpansion :=
  rms stop fun i => affine (embedding w q i) (embedding dw q i)

theorem rateRows_contains {stop t : ℝ} (ht : 0 ≤ t) (hle : t ≤ stop)
    (w dw : Weights pairs ffnWidth depth) (q : Token) (i : Channel pairs) :
    (rateRows stop w dw q i).Contains t (rows (affineWeights w dw t) q i) :=
  contains_rms ht hle (fun _ => contains_affine ..) i

/-- Each operand is normalized before the second is quarter-turned and
added to the first. -/
noncomputable def rateInput (R : Token → Channel pairs → RateExpansion)
    (a b : Token) (i : Channel pairs) : RateExpansion :=
  RateExpansion.add (R a i)
    (if i.2 = 0 then scale (-1) (R b (i.1, 1)) else R b (i.1, 0))

theorem rateInput_contains {t : ℝ} {R : Token → Channel pairs → RateExpansion}
    {E : Token → Channel pairs → ℝ} (hR : ∀ q i, (R q i).Contains t (E q i))
    (a b : Token) (i : Channel pairs) :
    (rateInput R a b i).Contains t (tiedInput E a b i) := by
  unfold rateInput tiedInput rotate90
  apply contains_add (hR a i)
  split_ifs
  · simpa only [neg_one_mul] using contains_scale (-1) (hR b (i.1, 1))
  · exact hR b (i.1, 0)

/-- Propagate through Up, ReLU, RMS, Down and RMS, followed by the residual addition. -/
noncomputable def rateBlock {C H : Type*} [Fintype C] [Fintype H] (stop gain : ℝ)
    (w dw : ProjectedLayer C H) (x : C → RateExpansion) (i : C) : RateExpansion :=
  let pre (j : H) := rateDot stop x (fun k => affine (w.up k j) (dw.up k j))
  let act := rms stop (fun j => relu stop (pre j))
  let down (k : C) := rateDot stop act (fun j => affine (w.down j k) (dw.down j k))
  RateExpansion.add (x i) (scale gain (rms stop down i))

theorem rateBlock_contains {C H : Type*} [Fintype C] [Fintype H] {t stop : ℝ}
    (ht : 0 ≤ t) (hle : t ≤ stop) (gain : ℝ) {w dw W : ProjectedLayer C H}
    {x : C → RateExpansion} {u : C → ℝ}
    (hwUp : ∀ k j, W.up k j = w.up k j + t * dw.up k j)
    (hwDown : ∀ j k, W.down j k = w.down j k + t * dw.down j k)
    (hx : ∀ i, (x i).Contains t (u i)) (i : C) :
    (rateBlock stop gain w dw x i).Contains t (projectedBlock epsilon gain firstTwelveSites W u i) := by
  rw [projectedBlock_firstTwelve_eq]
  apply contains_add (hx i)
  apply contains_scale
  apply contains_rms ht hle
  intro k
  apply rateDot_contains ht hle
  · intro j
    apply contains_rms ht hle
    intro l
    apply contains_relu ht hle
    exact rateDot_contains ht hle hx (fun m => hwUp m l ▸ contains_affine ..)
  · intro j
    rw [hwDown]
    exact contains_affine ..

/-- Follow the actual order of the residual stack using the stored layer indices. -/
noncomputable def rateLayerFold (stop : ℝ) (w dw : Weights pairs ffnWidth depth)
    (indices : List (Fin (depth : ℕ))) (x : Channel pairs → RateExpansion) :
    Channel pairs → RateExpansion :=
  indices.foldl (fun v j => rateBlock stop (residualGain depth) (layer w j) (layer dw j) v) x

theorem rateLayerFold_contains {t stop : ℝ} (ht : 0 ≤ t) (hle : t ≤ stop)
    (w dw : Weights pairs ffnWidth depth) (indices : List (Fin (depth : ℕ)))
    {x : Channel pairs → RateExpansion} {u : Channel pairs → ℝ}
    (hx : ∀ i, (x i).Contains t (u i)) (i : Channel pairs) :
    (rateLayerFold stop w dw indices x i).Contains t
      (((indices.map (layer (affineWeights w dw t))).foldl (fun v block =>
        projectedBlock epsilon (residualGain depth) firstTwelveSites block v) u) i) := by
  induction indices generalizing x u with
  | nil => exact hx i
  | cons j indices ih =>
    simp only [rateLayerFold, List.foldl_cons, List.map_cons]
    exact ih (rateBlock_contains ht hle (residualGain depth) (fun _ _ => rfl) (fun _ _ => rfl) hx)

/-- The full logit estimate. The same table enters twice as operands and
a third time in the tied readout. -/
noncomputable def rateLogit (stop : ℝ) (w dw : Weights pairs ffnWidth depth)
    (a b q : Token) : RateExpansion :=
  let R := rateRows stop w dw
  let x := rateLayerFold stop w dw (List.finRange _) (rateInput R a b)
  rateDot stop x (R q)

/-- An algebraically computed quadratic remainder for each actual mask-675 logit,
with all ReLU switches inside the interval covered. -/
theorem rateLogit_contains {stop t : ℝ} (ht : 0 ≤ t) (hle : t ≤ stop)
    (w dw : Weights pairs ffnWidth depth) (a b q : Token) :
    (rateLogit stop w dw a b q).Contains t (logits (affineWeights w dw t) a b q) := by
  have hinput := rateInput_contains (rateRows_contains ht hle w dw) a b
  have hhidden (i : Channel pairs) :
      (rateLayerFold stop w dw (List.finRange _) (rateInput (rateRows stop w dw) a b) i).Contains t
        (hidden (affineWeights w dw t) a b i) := by
    simpa only [hidden_eq_fold, layers, List.ofFn_eq_map, projectedBlock_firstTwelve_eq] using
      rateLayerFold_contains ht hle w dw (List.finRange _) hinput i
  exact rateDot_contains ht hle hhidden (rateRows_contains ht hle w dw q)

theorem rateLogit_slope {stop : ℝ} (hstop : 0 < stop) (w dw : Weights pairs ffnWidth depth)
    (a b q : Token) : (rateLogit stop w dw a b q).slope = logitRightTangent w dw a b q := by
  have h := hasDerivWithinAt_of_contains hstop (fun t ht => rateLogit_contains ht.1 ht.2 w dw a b q)
  have hw (i : Coordinate pairs ffnWidth depth) :
      HasDerivWithinAt (fun t => affineWeights w dw t i) (dw i) (Ioi 0) 0 := by
    simpa only [affineWeights, id_eq, one_mul] using
      ((hasDerivAt_id (0 : ℝ)).mul_const (dw i) |>.const_add (w i)).hasDerivWithinAt (s := Ioi 0)
  have hz : affineWeights w dw 0 = w := by
    funext i
    simp only [affineWeights, zero_mul, add_zero]
  have hd := hasDerivWithinAt_logits_right hw a b q
  rw [hz] at hd
  rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)] at h hd
  let _ : (𝓝[Ioi (0 : ℝ)] 0).NeBot := nhdsWithin_Ioi_neBot le_rfl
  exact tendsto_nhds_unique h hd

example (w dw : Weights 8 16 4) := rateLogit_slope (stop := 1 / 10) (by norm_num) w dw 0 1 0

example (w dw : Weights 8 16 4) :=
  rateLogit_contains (stop := 1 / 10) (t := 1 / 20) (by norm_num) (by norm_num) w dw 0 1 0

end Transformer.Rotate90.CapriMicro.CapriNorm
