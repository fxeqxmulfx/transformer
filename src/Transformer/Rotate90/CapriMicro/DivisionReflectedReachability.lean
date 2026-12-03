module

public import Transformer.Rotate90.CapriMicro.DivisionReflectedWindow

/-!
# Realizing a right-tangent property by reflected AdamW phases

Source: `review/flat_spectrum.md`, *Exact inward recovery from a reflected phase sum*.
The positive time normalization can be chosen independently of the
reflected phase sequence and preserves the reachable line.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- A restored reflected window realizes any right-tangent property
at a point of a line in the native reached closure. -/
theorem divisionReached_line_mem_of_reflected_window {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (scale : ℝ) (hscale : 0 < scale) {S : Set (Weights 8 16 4)}
    (henter : ∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      HasDerivWithinAt curve (scale • divisionReflectedWindowDirection w p batch phases final) (Ioi 0) 0 →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) :
    ∃ z ∈ S, ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let R := {v : Weights 8 16 4 | divisionBatchNonzeroPreactivations v (List.finRange 9312)}
  let K := closure (divisionReachedWeights seed prefixRate anchor)
  let x (word : List ℕ) (δ : ℝ) := divisionReflectedWindow w p batch δ word
  have hgrad (v : Weights 8 16 4) (hv : v ∈ R) (b : List (Fin 9312)) :
      ContinuousAt (fun u => divisionBatchGradient CapriMini.epsilon u b) v :=
    continuousAt_divisionBatchGradient b (fun slot _ => hv slot (List.mem_finRange slot))
  have hzero (t i) := continuousAt_divisionBatchGradient_zeroEpsilon (batch t) (fun slot _ => hreg slot) i
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hgate (word : List ℕ) : ∀ᶠ δ in 𝓝[>] (0 : ℝ), x word δ ∈ R := by
    have h := eventually_divisionNativeNonzeroGates_of_normalized hδ hpos
      (tendsto_divisionReflectedWindow_normalized w p batch word hzero) hreg
    filter_upwards [hpos, h] with δ hδpos hR
    rw [smul_smul, inv_mul_cancel₀ hδpos.ne', one_smul] at hR
    exact hR
  have hreach (word : List ℕ) : ∀ᶠ δ in 𝓝[>] (0 : ℝ), x word δ ∈ K ∧ -x word δ ∈ K := by
    induction word with
    | nil =>
      exact Eventually.of_forall fun δ => ⟨hline δ⁻¹,
        by simpa only [x, divisionReflectedWindow, neg_smul] using (hline (-δ⁻¹))⟩
    | cons phase rest ih =>
      filter_upwards [hgate rest, ih] with δ hR hK
      have hneg : -x rest δ ∈ R := (divisionBatchNonzeroPreactivations_neg_iff _ _).2 hR
      have hstep := closure_divisionReachedWeights_frozen_step href hp hperiod hbatch
        isOpen_divisionNativeNonzeroGates hgrad hR hK.1 phase (by norm_num : (0 : ℝ) < 200)
      have hstepNeg := closure_divisionReachedWeights_frozen_step href hp hperiod hbatch
        isOpen_divisionNativeNonzeroGates hgrad hneg hK.2 phase (by norm_num : (0 : ℝ) < 200)
      exact ⟨by simpa only [x, divisionReflectedWindow, divisionFrozenPhaseStep_neg] using hstepNeg,
        by simpa only [x, divisionReflectedWindow, neg_neg] using hstep⟩
  have hready : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < 100 * δ ∧ x phases δ ∈ R ∧ x phases δ ∈ K := by
    filter_upwards [hpos, hgate phases, hreach phases] with δ hδpos hR hK
    exact ⟨by positivity, hR, hK.1⟩
  let u := divisionReflectedWindowDirection w p batch phases final
  have hdis := tendsto_divisionReflectedWindow_restored w p batch phases final hzero
  have hscaled : Tendsto
      (fun δ i => (((100 * δ) • (x phases δ - divisionFrozenPhaseStep (x phases δ) p batch final 1)) i - w i) /
        ((100 / scale) * δ ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 (scale • u)) := by
    apply tendsto_pi_nhds.mpr
    intro i
    apply ((tendsto_pi_nhds.mp hdis i).const_mul scale).congr'
    filter_upwards [hpos] with δ hδpos
    field_simp [hscale.ne', hδpos.ne']
    ring
  exact divisionReached_line_mem_of_rescaled_curve href hp hperiod hbatch
    isOpen_divisionNativeNonzeroGates hgrad (fun slot => (hreg slot).1)
    final hready (div_pos (by norm_num) hscale) hscaled henter

/-- The sum of the zero-epsilon first moments at the selected phases. -/
noncomputable def divisionReflectedMomentSum (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phases : List ℕ) : Weights 8 16 4 :=
  fun i => (phases.map (fun phase => divisionZeroEpsilonPhaseMoment w p batch phase i)).sum

/-- After adjusting perturbation time, the tangent of a repeated
reflected window converges to the sum of its phase moments. -/
theorem tendsto_divisionReflected_repeatedDirection (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phases : List ℕ) (final : ℕ) :
    Tendsto (fun n : ℕ => ((1 / 100000000 : ℝ) / (2 * ((n : ℝ) + 1))) •
      divisionReflectedWindowDirection w p batch (List.replicate (n + 1) phases).flatten final)
      atTop (𝓝 (divisionReflectedMomentSum w p batch phases)) := by
  let M := divisionZeroEpsilonPhaseMoment w p batch final
  let W := divisionReflectedMomentSum w p batch phases
  have hsmall : Tendsto (fun n : ℕ => (1 : ℝ) / (2 * ((n : ℝ) + 1))) atTop (𝓝 0) := by
    have ht := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul (1 / 2 : ℝ)
    simp only [mul_zero] at ht
    apply ht.congr'
    exact Eventually.of_forall fun n => by
      have hn : (n : ℝ) + 1 ≠ 0 := by positivity
      field_simp [hn]
  have ht := (tendsto_const_nhds (x := W)).add (hsmall.smul (tendsto_const_nhds (x := M)))
  simp only [zero_smul, add_zero] at ht
  apply ht.congr'
  apply Eventually.of_forall
  intro n
  funext i
  simp only [W, M, divisionReflectedMomentSum, divisionReflectedWindowDirection, List.map_flatten,
    List.map_replicate, List.sum_flatten, List.sum_replicate, nsmul_eq_mul, Nat.cast_succ,
    Pi.smul_apply, Pi.add_apply, smul_eq_mul]
  have hn : (n : ℝ) + 1 ≠ 0 := by positivity
  field_simp [hn]

end Transformer.Rotate90.CapriMicro
