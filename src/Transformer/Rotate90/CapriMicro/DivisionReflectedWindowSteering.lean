module

public import Transformer.Rotate90.CapriMicro.DivisionNativeEpochMean
public import Transformer.Rotate90.CapriMicro.DivisionReflectedWindow

/-!
# Joint descent from a finite reflected phase window

Source: `review/flat_spectrum.md`, *Combining reflected phases for simultaneous
descent*. Exact scheduled phase selection preserves reachability of both
signs throughout the window. One restoration phase suffices to lower
every score with a negative derivative on the resulting displacement.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Grokking.AdamW
open scoped Topology

/-- A finite reflected window lowers any finite family of differentiable
scores with negative derivatives on the restored displacement. The same
improved weights work for every score. -/
theorem divisionReached_line_decreases_scores_of_reflected_window {seed : UInt32}
    {I : Type*} [Finite I]
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : I → Weights 8 16 4 → ℝ} {D : I → Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : ∀ j, HasFDerivAt (score j) (D j) w)
    (hdown : ∀ j, D j (divisionReflectedWindowDirection w p batch phases final) < 0) :
    ∃ z : Weights 8 16 4, (∀ j, score j z < score j w) ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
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
  exact divisionReached_line_decreases_scores_of_rescaled_curve href hp hperiod hbatch
    isOpen_divisionNativeNonzeroGates hgrad (fun slot => (hreg slot).1)
    final hready (by norm_num : (0 : ℝ) < 100)
    (tendsto_divisionReflectedWindow_restored w p batch phases final hzero) hscore hdown

private theorem exists_reflected_repetitions {I : Type*} [Finite I]
    (w : Weights 8 16 4) (p : ℕ) (batch : ℕ → List (Fin 9312)) (phases : List ℕ) (final : ℕ)
    (D : I → Weights 8 16 4 →L[ℝ] ℝ)
    (hdown : ∀ j, D j (fun i => (phases.map (fun phase => divisionZeroEpsilonPhaseMoment w p batch phase i)).sum) < 0) :
    ∃ n : ℕ, ∀ j, D j (divisionReflectedWindowDirection w p batch (List.replicate n phases).flatten final) < 0 := by
  let S : Weights 8 16 4 := fun i => (phases.map (fun phase => divisionZeroEpsilonPhaseMoment w p batch phase i)).sum
  let M := divisionZeroEpsilonPhaseMoment w p batch final
  have hlater : ∀ᶠ n : ℕ in atTop, ∀ j, D j M < -(2 * D j S) * (n : ℝ) := by
    apply eventually_all.mpr
    intro j
    have hpos : 0 < -(2 * D j S) := by linarith only [hdown j]
    obtain ⟨k, hk⟩ := exists_nat_gt (D j M / -(2 * D j S))
    refine eventually_atTop.mpr ⟨k, fun n hn => ?_⟩
    have hkn : (k : ℝ) ≤ n := by exact_mod_cast hn
    exact (div_lt_iff₀' hpos).mp (hk.trans_le hkn)
  obtain ⟨n, h⟩ := hlater.exists
  have heq : divisionReflectedWindowDirection w p batch (List.replicate n phases).flatten final =
      (100000000 : ℝ) • ((2 * (n : ℝ)) • S + M) := by
    funext i
    simp only [divisionReflectedWindowDirection, S, M, List.map_flatten, List.map_replicate,
      List.sum_flatten, List.sum_replicate, nsmul_eq_mul, Pi.smul_apply, Pi.add_apply, smul_eq_mul]
    ring
  refine ⟨n, fun j => ?_⟩
  rw [heq, map_smul, map_add, map_smul, smul_eq_mul, smul_eq_mul]
  apply mul_neg_of_pos_of_neg (by norm_num)
  nlinarith only [h j]

/-- If the sum over a list of scheduled phases has negative derivative
for each score, repeat that list enough times to absorb the final
restoration moment. The same finite continuation improves all scores. -/
theorem divisionReached_line_decreases_scores_of_reflected_sum {seed : UInt32}
    {I : Type*} [Finite I]
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : I → Weights 8 16 4 → ℝ} {D : I → Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : ∀ j, HasFDerivAt (score j) (D j) w)
    (hdown : ∀ j, D j (fun i => (phases.map (fun phase => divisionZeroEpsilonPhaseMoment w p batch phase i)).sum) < 0) :
    ∃ z : Weights 8 16 4, (∀ j, score j z < score j w) ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  obtain ⟨n, hn⟩ := exists_reflected_repetitions w p batch phases 0 D hdown
  exact divisionReached_line_decreases_scores_of_reflected_window href hp hperiod hbatch hline
    (List.replicate n phases).flatten 0 hreg hscore hn

private theorem sum_map_list_range (f : ℕ → ℝ) (n : ℕ) :
    ((List.range n).map f).sum = ∑ k ∈ range n, f k := by
  induction n with
  | zero => simp
  | succ n ih => simp only [List.range_succ, List.map_append, List.sum_append, ih, sum_range_succ,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]

/-- Negative split-mean upper bounds for a finite family of scores give
one native reflected continuation that lowers all of them. The proof
chooses one common sampler period and keeps the actual short batch. -/
theorem divisionReached_line_decreases_scores_of_split_mean {seed : UInt32}
    {I : Type*} [Finite I]
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : I → Weights 8 16 4 → ℝ} {D : I → Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : ∀ j, HasFDerivAt (score j) (D j) w) (cutoff : I → ℝ)
    (hneg : ∀ j, divisionUpdateMeanUpper (reference 0).table (divisionProjectedRowGradient w (D j)) (cutoff j) < 0) :
    ∃ z : Weights 8 16 4, (∀ j, score j z < score j w) ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  obtain ⟨cut, p, σ, batch, hp, _, hper, htail⟩ := divisionContinuation_batch_cycle_factored href
  let q := orderOf σ * p
  let M := divisionZeroEpsilonPhaseMoment w (10 * q) batch
  have hq : 0 < q := Nat.mul_pos (orderOf_pos σ) hp
  have hperiod : 0 < 10 * q := Nat.mul_pos (by decide) hq
  apply divisionReached_line_decreases_scores_of_reflected_sum href hperiod hper
    (eventually_atTop.mpr ⟨10 * cut, htail⟩) hline (List.range (10 * q)) hreg hscore
  intro j
  let f := divisionProjectedRowGradient w (D j)
  let g (t : ℕ) := divisionBatchMean f (batch t)
  have hvec : (fun i => ((List.range (10 * q)).map (fun phase => M phase i)).sum) = ∑ t ∈ range (10 * q), M t := by
    funext i
    rw [Finset.sum_apply, sum_map_list_range]
  change D j (fun i => ((List.range (10 * q)).map (fun phase => M phase i)).sum) < 0
  rw [hvec, map_sum]
  have hmean : cycleMean (10 * q) (fun t => D j (M t)) < 0 := by
    simp only [M, divisionProjectedPhaseMoment_eq_periodicMoment w (D j) hperiod hper]
    rw [cycleMean_periodicMoment (9 / 10) g hperiod (by norm_num) (by norm_num)
      (hper.comp (divisionBatchMean f))]
    exact (divisionContinuation_cycleMean_le_training_surplus href hq hper cut htail f (cutoff j)).trans_lt (hneg j)
  exact lt_of_not_ge fun h => (not_lt_of_ge (div_nonneg h (Nat.cast_nonneg _))) hmean

example {referenceRate : ℕ → ℝ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t 17 = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights 17 (fun _ => 1) 0))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (D : Fin 2 → Weights 8 16 4 →L[ℝ] ℝ) (cutoff : Fin 2 → ℝ)
    (hneg : ∀ j, divisionUpdateMeanUpper (reference 0).table (divisionProjectedRowGradient w (D j)) (cutoff j) < 0) :
    ∃ z, (∀ j, D j z < D j w) ∧ ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights 17 (fun _ => 1) 0) :=
  divisionReached_line_decreases_scores_of_split_mean href hline hreg (fun j => (D j).hasFDerivAt) cutoff hneg

end Transformer.Rotate90.CapriMicro
