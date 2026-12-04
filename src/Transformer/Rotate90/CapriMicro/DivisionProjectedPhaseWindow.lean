module

public import Transformer.Rotate90.CapriMicro.DivisionDecayPhaseRegularity
public import Transformer.Rotate90.CapriMicro.DivisionCycleOrbitMeans
public import Transformer.Grokking.AdamW.PeriodicPhaseSpread
public import Transformer.Grokking.AdamW.PeriodicMomentDerivative

/-!
# A short-window test for the two native phase moments

Source: `review/flat_spectrum.md`, *Checking the phase comparison from batch correlations*.
Project each zero-epsilon row gradient onto the score derivative first.
The projected sequence has the native batch averages and first moments.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set Grokking.AdamW
open scoped Topology

/-- One zero-epsilon row gradient projected onto the score derivative. -/
noncomputable def divisionProjectedRowGradient (w : Weights 8 16 4) (D : Weights 8 16 4 →L[ℝ] ℝ)
    (slot : Fin 9312) : ℝ :=
  D (fun i => divisionBatchGradient 0 w [slot] i)

private theorem map_batch_sum (D : Weights 8 16 4 →L[ℝ] ℝ) (row : Fin 9312 → Weights 8 16 4)
    (batch : List (Fin 9312)) :
    D (fun i => (batch.map fun slot => row slot i).sum) = (batch.map fun slot => D (row slot)).sum := by
  induction batch with
  | nil => exact map_zero D
  | cons slot rest ih =>
    change D (row slot + fun i => (rest.map fun s => row s i).sum) = _
    rw [map_add, ih]
    rfl

/-- Projecting the batch gradient commutes with averaging the projected
singleton gradients. This keeps the final short batch at its true size. -/
theorem divisionProjectedBatchGradient_eq_mean (w : Weights 8 16 4) (D : Weights 8 16 4 →L[ℝ] ℝ)
    (batch : List (Fin 9312)) :
    D (fun i => divisionBatchGradient 0 w batch i) = divisionBatchMean (divisionProjectedRowGradient w D) batch := by
  let row (slot : Fin 9312) : Weights 8 16 4 := fun i => divisionBatchGradient 0 w [slot] i
  have hvec : (fun i => divisionBatchGradient 0 w batch i) =
      ((batch.length : ℝ)⁻¹) • (fun i => (batch.map fun slot => row slot i).sum) := by
    funext i
    simp only [Pi.smul_apply, smul_eq_mul, divisionBatchGradient_eq_batchMean 0 w batch i,
      divisionBatchMean, row, div_eq_mul_inv, mul_comm]
  rw [hvec, map_smul, map_batch_sum]
  exact (mul_comm _ _).trans (div_eq_mul_inv _ _).symm

/-- The score derivative of the native frozen first moment is the scalar
periodic first moment of the projected zero-epsilon minibatch gradients. -/
theorem divisionProjectedPhaseMoment_eq_periodicMoment (w : Weights 8 16 4) (D : Weights 8 16 4 →L[ℝ] ℝ)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p) (phase : ℕ) :
    D (divisionZeroEpsilonPhaseMoment w p batch phase) =
      periodicMoment (9 / 10) p (fun t => divisionBatchMean (divisionProjectedRowGradient w D) (batch t))
        (phase + 1) := by
  let weight := periodicMomentWeight (9 / 10) p
  have hphase : divisionZeroEpsilonPhaseMoment w p batch phase =
      ∑ k ∈ range p, weight k • (fun i => divisionBatchGradient 0 w (batch (phase + 1 + k)) i) := by
    funext i
    rw [Finset.sum_apply]
    exact periodicMoment_eq_weighted_sum (beta := 9 / 10) hp (by norm_num) (by norm_num)
      (hper.comp fun b => divisionBatchGradient 0 w b i) _
  rw [hphase, map_sum]
  simp only [map_smul, smul_eq_mul, divisionProjectedBatchGradient_eq_mean]
  exact (periodicMoment_eq_weighted_sum (beta := 9 / 10) hp (by norm_num) (by norm_num)
    (hper.comp (divisionBatchMean (divisionProjectedRowGradient w D))) _).symm

/-- A strict short-window energy inequality for the projected batch stream
gives an actual score-decreasing pair of phases on the exact native sampler.
The zero-RMS-epsilon forward conditions are tested at the normalized weights. -/
theorem divisionReached_line_decreases_score_of_projected_window {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : HasFDerivAt score D w) {L : ℕ}
    (henergy : let g (t : ℕ) := divisionBatchMean (divisionProjectedRowGradient w D) (batch t)
      let μ := cycleMean p g
      (1 + (9 / 10 : ℝ) ^ L) ^ 2 * μ ^ 2 <
        8 * cycleMean p (fun t => momentAt (9 / 10) (fun j => g (t + j) - μ) 0 L ^ 2)) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  obtain ⟨first, second, hcmp⟩ := exists_periodicMoment_factorTwo_of_window_energy hp
    (by norm_num) (by norm_num) (hper.comp (divisionBatchMean (divisionProjectedRowGradient w D))) henergy
  apply divisionReached_line_decreases_score_of_regular_decay_window href hp hper hbatch hline first second hreg hscore
  simpa only [divisionProjectedPhaseMoment_eq_periodicMoment w D hp hper, Function.comp_def] using hcmp

end Transformer.Rotate90.CapriMicro
