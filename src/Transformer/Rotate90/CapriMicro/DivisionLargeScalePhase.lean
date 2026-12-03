module

public import Transformer.Rotate90.CapriMicro.DivisionCycleSteering
public import Transformer.Grokking.AdamW.PeriodicSmallGradient

/-!
# A large-scale pair of frozen AdamW phases

Source: `review/flat_spectrum.md`, *A rescaled pair of selected AdamW phases*.
At large scale the optimizer denominator tends to its positive epsilon.
A half-decay step at one phase followed by a rescaled direction at another
produces a signed combination of the two frozen first moments.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- The retained periodic first moment at phase `r` of the zero-RMS-epsilon
model. The update at that phase is included. -/
noncomputable def divisionZeroEpsilonPhaseMoment (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : ℕ) : Weights 8 16 4 :=
  fun i => periodicMoment (9 / 10) p (fun t => divisionBatchGradient 0 w (batch t) i) (r + 1)

/-- Uniformly enlarging the weights by `c⁻¹` divides the RMS epsilon by
that scale squared. After dividing out `c` from the adaptive update, the
limiting direction uses the zero-RMS-epsilon first moment and the original
positive optimizer epsilon. -/
theorem tendsto_divisionFrozenCycleDirection_div_scale {X : Type*} {l : Filter X}
    {c : X → ℝ} (hc : Tendsto c l (𝓝 0)) (hc' : ∀ᶠ x in l, 0 < c x)
    {weight : X → Weights 8 16 4} {w : Weights 8 16 4} {batch : ℕ → List (Fin 9312)}
    (hg : ∀ t i, Tendsto (fun x => divisionBatchGradient (CapriMini.epsilon * c x ^ 2)
      (weight x) (batch t) i) l (𝓝 (divisionBatchGradient 0 w (batch t) i)))
    (p phase : ℕ) (i : Coordinate 8 16 4) :
    Tendsto (fun x => divisionFrozenCycleDirection ((c x)⁻¹ • weight x) p batch i phase / c x) l
      (𝓝 (divisionZeroEpsilonPhaseMoment w p batch phase i / (1 / 100000000))) := by
  apply tendsto_periodicDirection_div_scale _ _ _ (by norm_num) p phase hc (hc'.mono fun _ h => h.ne')
  intro t
  apply (hg t i).congr'
  filter_upwards [hc'] with x hx
  change divisionBatchGradient (CapriMini.epsilon * c x ^ 2) (weight x) (batch t) i =
    divisionBatchGradient CapriMini.epsilon (fun j => (c x)⁻¹ * weight x j) (batch t) i / c x
  rw [divisionBatchGradient_uniformScale (inv_pos.mpr hx), inv_pow, div_inv_eq_mul, div_inv_eq_mul]
  field_simp

/-- When normalized weights converge and the zero-epsilon batch gradients
are continuous there, the divided native direction has the frozen first
moment as its large-scale limit. -/
theorem tendsto_divisionFrozenCycleDirection_div_scale_of_normalized {T : Type*} {l : Filter T}
    {c : T → ℝ} (hc : Tendsto c l (𝓝 0)) (hc' : ∀ᶠ t in l, 0 < c t)
    {x : T → Weights 8 16 4} {w : Weights 8 16 4}
    (hx : Tendsto (fun t => c t • x t) l (𝓝 w)) {batch : ℕ → List (Fin 9312)}
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) (p phase : ℕ) (i : Coordinate 8 16 4) :
    Tendsto (fun t => divisionFrozenCycleDirection (x t) p batch i phase / c t) l
      (𝓝 (divisionZeroEpsilonPhaseMoment w p batch phase i / (1 / 100000000))) := by
  have heps : Tendsto (fun t => CapriMini.epsilon * c t ^ 2) l (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hc.pow 2).const_mul CapriMini.epsilon
  have hg (t i) := (hzero t i).tendsto.comp (heps.prodMk_nhds hx)
  apply (tendsto_divisionFrozenCycleDirection_div_scale hc hc' hg p phase i).congr'
  filter_upwards [hc'] with t ht
  rw [smul_smul, inv_mul_cancel₀ ht.ne', one_smul]

/-- A rate of 50 halves the existing decoupled weight contribution at
weights enlarged by the reciprocal scale. -/
noncomputable def divisionHalfRateWeights (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first : ℕ) (δ : ℝ) : Weights 8 16 4 :=
  divisionFrozenPhaseStep (δ⁻¹ • w) p batch first 50

/-- Read the next phase direction at the half-decayed point and select
the scale that restores the original leading weight. -/
noncomputable def divisionRescaledTwoPhaseWeights (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ) (δ : ℝ) : Weights 8 16 4 :=
  let x := divisionHalfRateWeights w p batch first δ
  (200 * δ) • (x - divisionFrozenPhaseStep x p batch second 1)

private theorem halfRate_normalized_sub (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first : ℕ) {δ : ℝ} (hδ : δ ≠ 0) (i : Coordinate 8 16 4) :
    ((2 * δ) • divisionHalfRateWeights w p batch first δ) i =
      w i - 100 * δ ^ 2 * (divisionFrozenCycleDirection (δ⁻¹ • w) p batch i first / δ) := by
  simp only [divisionHalfRateWeights, divisionFrozenPhaseStep, Pi.smul_apply, smul_eq_mul]
  field_simp
  ring

/-- After dividing out its leading scale, the first large-weight step
returns to the same base point. -/
theorem tendsto_divisionHalfRateWeights_normalized (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first : ℕ)
    (hg : ∀ t i, Tendsto (fun δ : ℝ => divisionBatchGradient (CapriMini.epsilon * δ ^ 2) w (batch t) i)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionBatchGradient 0 w (batch t) i))) :
    Tendsto (fun δ => (2 * δ) • divisionHalfRateWeights w p batch first δ) (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  apply tendsto_pi_nhds.mpr
  intro i
  have hd := tendsto_divisionFrozenCycleDirection_div_scale hδ hpos (weight := fun _ => w) hg p first i
  have h := (tendsto_const_nhds (x := w i)).sub (((hδ.pow 2).const_mul 100).mul hd)
  simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, zero_mul, sub_zero] at h
  exact h.congr' (hpos.mono fun _ hδ' => (halfRate_normalized_sub w p batch first hδ'.ne' i).symm)

private theorem rescaledTwoPhase_displacement (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ) {δ : ℝ} (hδ : δ ≠ 0) (i : Coordinate 8 16 4) :
    (divisionRescaledTwoPhaseWeights w p batch first second δ i - w i) / (100 * δ ^ 2) =
      4 * (divisionFrozenCycleDirection (divisionHalfRateWeights w p batch first δ) p batch i second / (2 * δ)) -
      divisionFrozenCycleDirection (δ⁻¹ • w) p batch i first / δ := by
  let x := divisionHalfRateWeights w p batch first δ
  change ((200 * δ) * (x i - ((1 - 1 / 100) * x i - 1 *
    divisionFrozenCycleDirection x p batch i second)) - w i) / (100 * δ ^ 2) = _
  have hx : x i = (1 / 2 : ℝ) * (δ⁻¹ * w i) - 50 *
      divisionFrozenCycleDirection (δ⁻¹ • w) p batch i first := by
    norm_num [x, divisionHalfRateWeights, divisionFrozenPhaseStep, Pi.smul_apply, smul_eq_mul]
  rw [hx]
  field_simp
  ring

/-- After normalizing by `100 δ²`, a rate-50 step at the first phase and
rescaled direction from the second phase give `(4 M_second - M_first) / ε`.
The gradients at the two normalized points must converge at zero RMS epsilon. -/
theorem tendsto_divisionRescaledTwoPhase_displacement (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (first second : ℕ)
    (h₁ : ∀ t i, Tendsto (fun δ : ℝ => divisionBatchGradient (CapriMini.epsilon * δ ^ 2) w (batch t) i)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionBatchGradient 0 w (batch t) i)))
    (h₂ : ∀ t i, Tendsto (fun δ => divisionBatchGradient (CapriMini.epsilon * (2 * δ) ^ 2)
      ((2 * δ) • divisionHalfRateWeights w p batch first δ) (batch t) i)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionBatchGradient 0 w (batch t) i))) :
    Tendsto (fun δ i => (divisionRescaledTwoPhaseWeights w p batch first second δ i - w i) / (100 * δ ^ 2))
      (𝓝[>] (0 : ℝ)) (𝓝 (fun i => (4 * divisionZeroEpsilonPhaseMoment w p batch second i -
        divisionZeroEpsilonPhaseMoment w p batch first i) / (1 / 100000000))) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  have hδ' : Tendsto (fun δ : ℝ => 2 * δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [mul_zero] using hδ.const_mul (2 : ℝ)
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hpos' := hpos.mono fun _ h => mul_pos (by norm_num : (2 : ℝ) > 0) h
  apply tendsto_pi_nhds.mpr
  intro i
  have hf := tendsto_divisionFrozenCycleDirection_div_scale hδ hpos (weight := fun _ => w) h₁ p first i
  have hs := tendsto_divisionFrozenCycleDirection_div_scale hδ' hpos' h₂ p second i
  have hs' : Tendsto (fun δ => divisionFrozenCycleDirection
      (divisionHalfRateWeights w p batch first δ) p batch i second / (2 * δ)) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionZeroEpsilonPhaseMoment w p batch second i / (1 / 100000000))) := by
    apply hs.congr'
    filter_upwards [hpos'] with δ hδpos
    rw [smul_smul, inv_mul_cancel₀ hδpos.ne', one_smul]
  rw [sub_div, mul_div_assoc]
  exact ((hs'.const_mul 4).sub hf).congr'
    (hpos.mono fun _ hδpos => (rescaledTwoPhase_displacement w p batch first second hδpos.ne' i).symm)

example (w : Weights 8 16 4) :
    Tendsto (fun δ => (2 * δ) • divisionHalfRateWeights w 1 (fun _ => []) 0 δ)
      (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  apply tendsto_divisionHalfRateWeights_normalized
  intro t i
  simpa only [divisionBatchGradient, List.map_nil, List.sum_nil, zero_div] using
    (tendsto_const_nhds (x := (0 : ℝ)))

end Transformer.Rotate90.CapriMicro
