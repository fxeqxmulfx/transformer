module

public import Transformer.Rotate90.CapriMicro.DivisionReflectedPhase

/-!
# Finite reflected AdamW windows

Source: `review/flat_spectrum.md`, *Combining reflected phases for simultaneous
descent*. A finite reflected window accumulates its selected zero-epsilon
first moments before one final phase restores the original scale.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- Reflected rate-200 phase steps, applied from right to left. -/
noncomputable def divisionReflectedWindow (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (δ : ℝ) : List ℕ → Weights 8 16 4
  | [] => δ⁻¹ • w
  | phase :: rest => -divisionFrozenPhaseStep (divisionReflectedWindow w p batch δ rest) p batch phase 200

/-- The positive sum of the reflected phase moments and the final
restoration moment, in units of the native optimizer epsilon. -/
noncomputable def divisionReflectedWindowDirection (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phases : List ℕ) (final : ℕ) : Weights 8 16 4 :=
  fun i => (2 * (phases.map (fun phase => divisionZeroEpsilonPhaseMoment w p batch phase i)).sum +
    divisionZeroEpsilonPhaseMoment w p batch final i) / (1 / 100000000)

private theorem tendsto_of_reflected_displacement {x : ℝ → Weights 8 16 4} {w direction : Weights 8 16 4}
    (h : Tendsto (fun δ i => ((δ • x δ) i - w i) / (100 * δ ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 direction)) :
    Tendsto (fun δ => δ • x δ) (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  apply tendsto_pi_nhds.mpr
  intro i
  have hcoord := (((hδ.pow 2).const_mul 100).mul (tendsto_pi_nhds.mp h i)).add
    (tendsto_const_nhds (x := w i))
  simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, zero_mul, zero_add] at hcoord
  apply hcoord.congr'
  filter_upwards [hpos] with δ hδpos
  have hne : 100 * δ ^ 2 ≠ 0 := by positivity
  rw [mul_comm (100 * δ ^ 2), div_mul_cancel₀ _ hne, sub_add_cancel]

private theorem tendsto_frozenDirection_of_reflected_normalized
    {x : ℝ → Weights 8 16 4} {w : Weights 8 16 4}
    (hx : Tendsto (fun δ => δ • x δ) (𝓝[>] (0 : ℝ)) (𝓝 w))
    {batch : ℕ → List (Fin 9312)}
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w))
    (p phase : ℕ) (i : Coordinate 8 16 4) :
    Tendsto (fun δ => divisionFrozenCycleDirection (x δ) p batch i phase / δ) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionZeroEpsilonPhaseMoment w p batch phase i / (1 / 100000000))) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have heps : Tendsto (fun δ : ℝ => CapriMini.epsilon * δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hδ.pow 2).const_mul CapriMini.epsilon
  have hg (t i) := (hzero t i).tendsto.comp (heps.prodMk_nhds hx)
  apply (tendsto_divisionFrozenCycleDirection_div_scale hδ hpos hg p phase i).congr'
  filter_upwards [hpos] with δ hδpos
  rw [smul_smul, inv_mul_cancel₀ hδpos.ne', one_smul]

private theorem tendsto_divisionReflectedWindow_displacement (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phases : List ℕ)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) :
    Tendsto (fun δ i => ((δ • divisionReflectedWindow w p batch δ phases) i - w i) / (100 * δ ^ 2))
      (𝓝[>] (0 : ℝ)) (𝓝 (fun i => 2 * (phases.map (fun phase =>
        divisionZeroEpsilonPhaseMoment w p batch phase i)).sum / (1 / 100000000))) := by
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  induction phases with
  | nil =>
    apply tendsto_pi_nhds.mpr
    intro i
    simp only [List.map_nil, List.sum_nil, mul_zero, zero_div]
    apply tendsto_const_nhds.congr'
    filter_upwards [hpos] with δ hδpos
    rw [divisionReflectedWindow, smul_smul, mul_inv_cancel₀ hδpos.ne', one_smul, sub_self, zero_div]
  | cons phase rest ih =>
    have hx := tendsto_of_reflected_displacement ih
    apply tendsto_pi_nhds.mpr
    intro i
    have hd := tendsto_frozenDirection_of_reflected_normalized hx hzero p phase i
    simp only [List.map_cons, List.sum_cons, mul_add, add_div, mul_div_assoc]
    have h := (hd.const_mul 2).add (tendsto_pi_nhds.mp ih i)
    simp only [mul_div_assoc] at h
    apply h.congr'
    filter_upwards [hpos] with δ hδpos
    rw [divisionReflectedWindow, divisionFrozenPhaseStep_reflected_twoHundred]
    simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul]
    field_simp [hδpos.ne']
    ring

/-- Every finite reflected window returns to its base in the normalized
coordinates as the scale grows. -/
theorem tendsto_divisionReflectedWindow_normalized (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phases : List ℕ)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) :
    Tendsto (fun δ => δ • divisionReflectedWindow w p batch δ phases) (𝓝[>] (0 : ℝ)) (𝓝 w) :=
  tendsto_of_reflected_displacement (tendsto_divisionReflectedWindow_displacement w p batch phases hzero)

/-- Restoring the scale after the reflected window adds the last moment
to twice the sum of the window moments. -/
theorem tendsto_divisionReflectedWindow_restored (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phases : List ℕ) (final : ℕ)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w)) :
    let x (δ : ℝ) := divisionReflectedWindow w p batch δ phases
    Tendsto (fun δ i => (((100 * δ) • (x δ - divisionFrozenPhaseStep (x δ) p batch final 1)) i - w i) /
      (100 * δ ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 (divisionReflectedWindowDirection w p batch phases final)) := by
  let x (δ : ℝ) := divisionReflectedWindow w p batch δ phases
  have hdis := tendsto_divisionReflectedWindow_displacement w p batch phases hzero
  have hx := tendsto_of_reflected_displacement hdis
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  dsimp only
  apply tendsto_pi_nhds.mpr
  intro i
  have hd := tendsto_frozenDirection_of_reflected_normalized hx hzero p final i
  rw [divisionReflectedWindowDirection, add_div]
  apply ((tendsto_pi_nhds.mp hdis i).add hd).congr'
  filter_upwards [hpos] with δ hδpos
  change (δ * x δ i - w i) / (100 * δ ^ 2) + divisionFrozenCycleDirection (x δ) p batch i final / δ =
    ((100 * δ) * (x δ i - ((1 - 1 / 100) * x δ i - 1 * divisionFrozenCycleDirection (x δ) p batch i final)) -
      w i) / (100 * δ ^ 2)
  field_simp [hδpos.ne']
  ring

example (w : Weights 8 16 4) :
    Tendsto (fun δ => δ • divisionReflectedWindow w 2 (fun _ => []) δ [0, 1]) (𝓝[>] (0 : ℝ)) (𝓝 w) := by
  apply tendsto_divisionReflectedWindow_normalized
  intro t i
  simpa only [divisionBatchGradient, List.map_nil, List.sum_nil, zero_div] using
    (continuousAt_const (y := (0 : ℝ)))

end Transformer.Rotate90.CapriMicro
