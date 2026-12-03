module

public import Transformer.Rotate90.CapriMicro.DivisionProjectedPhaseWindow
public import Transformer.Rotate90.CapriMicro.DivisionCyclePairWindow

/-!
# Sampler orbits for the projected phase comparison

Source: `review/flat_spectrum.md`, *Checking the phase comparison from batch correlations*.
One-position orbits give the projected input mean. Lagged two-position
orbits give the energy of a centered first-moment window on the same seed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Reference Grokking.AdamW
open CapriMini (fullTraining)

/-- The projected short-window test uses only position and lagged pair
orbits of the original sampler. The equality holds for any periodic
description of its eventual batches on the original clock. -/
theorem divisionProjectedWindow_energy_of_orbits {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    {period : ℕ} (hperiod : 0 < period) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch period)
    (hbatch : (fun t => (divisionContinuationSample (state t) t).2) =ᶠ[atTop] batch)
    (w : Weights 8 16 4) (D : Weights 8 16 4 →L[ℝ] ℝ) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin 4656)) (prefixAction : ℕ → Equiv.Perm (Fin 4656)),
      0 < p ∧ cut + p ≤ wordModulus ∧
      let value := divisionProjectedRowGradient w D
      let g (t : ℕ) := divisionBatchMean value (batch t)
      let G := cycleMean period g
      let row (a : Fin 4656) := value ((state 0).table.get
        (((state (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega))))
      let corr := divisionOrbitGradientCorrelation σ prefixAction row p
      G = (∑ r ∈ range (10 * p), let N := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
        (∑ a : Fin N, shuffleOrbitMean σ row (divisionOrbitBatchPosition prefixAction r a)) / N) / ((10 * p : ℕ) : ℝ) ∧
      ∀ L : ℕ, let weight (j : ℕ) := (1 - (9 / 10 : ℝ)) * (9 / 10 : ℝ) ^ (L - 1 - j)
        cycleMean period (fun t => momentAt (9 / 10) (fun j => g (t + j) - G) 0 L ^ 2) =
          ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) * (corr (j - k + (k - j)) - G ^ 2) := by
  let value := divisionProjectedRowGradient w D
  obtain ⟨cut, p, σ, prefixAction, hp, hsize, hqper, htrace⟩ := divisionContinuation_batchMean_orbit_cycle hpath value
  let T := orderOf σ * (10 * p)
  let g (t : ℕ) := divisionBatchMean value (batch t)
  let q (t : ℕ) := divisionBatchMean value (divisionContinuationSample (state (10 * cut + t)) (10 * cut + t)).2
  let row (a : Fin 4656) := value ((state 0).table.get
    (((state (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega))))
  let corr := divisionOrbitGradientCorrelation σ prefixAction row p
  change Function.Periodic q T at hqper
  change (∀ k r : ℕ, let N := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
    q (k * (10 * p) + r) =
      (∑ a : Fin N, row ((σ ^ k) (divisionOrbitBatchPosition prefixAction r a))) / N) at htrace
  have hT : 0 < T := Nat.mul_pos (orderOf_pos σ) (Nat.mul_pos (by decide) hp)
  have hg : Function.Periodic g period := hper.comp (divisionBatchMean value)
  let rotate (f : ℕ → ℝ) (t : ℕ) := f (10 * cut + t)
  have hrotate {f : ℕ → ℝ} (hf : Function.Periodic f period) : Function.Periodic (rotate f) period := by
    intro t
    change f (10 * cut + (t + period)) = f (10 * cut + t)
    rw [← Nat.add_assoc, hf]
  have hcut : q =ᶠ[atTop] rotate g := by
    obtain ⟨n, hn⟩ := eventually_atTop.mp hbatch
    exact eventually_atTop.mpr ⟨n, fun t ht => congrArg (divisionBatchMean value) (hn _ (by omega))⟩
  have hmean : cycleMean T q = cycleMean period g :=
    (cycleMean_eq_of_eventuallyEq_periodic hT hperiod hqper (hrotate hg) hcut).trans
      (cycleMean_shift hg (10 * cut))
  have hpair (lag : ℕ) : cycleMean period (fun t => g t * g (t + lag)) = corr lag := by
    have hq' : Function.Periodic (fun t => q t * q (t + lag)) T := by
      intro t
      change q (t + T) * q (t + T + lag) = q t * q (t + lag)
      rw [hqper t, add_right_comm t T lag, hqper (t + lag)]
    have hg' : Function.Periodic (fun t => g t * g (t + lag)) period := by
      intro t
      change g (t + period) * g (t + period + lag) = g t * g (t + lag)
      rw [hg t, add_right_comm t period lag, hg (t + lag)]
    have hlag : (fun t => q t * q (t + lag)) =ᶠ[atTop] rotate (fun t => g t * g (t + lag)) := by
      obtain ⟨n, hn⟩ := eventually_atTop.mp hcut
      refine eventually_atTop.mpr ⟨n, fun t ht => ?_⟩
      change q t * q (t + lag) = rotate (fun u => g u * g (u + lag)) t
      rw [hn t ht, hn (t + lag) (ht.trans (Nat.le_add_right _ _))]
      simp only [rotate, Nat.add_assoc]
    have hc := (cycleMean_eq_of_eventuallyEq_periodic hT hperiod hq' (hrotate hg') hlag).trans
      (cycleMean_shift hg' (10 * cut))
    exact hc.symm.trans (cycleMean_batch_lag_product_of_orbit_template σ prefixAction row p htrace lag)
  refine ⟨cut, p, σ, prefixAction, hp, hsize, ?_, ?_⟩
  · change cycleMean period g = _
    rw [← hmean]
    change cycleMean (orderOf σ * (10 * p)) q = _
    rw [cycleMean_blocks]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    simp only [htrace]
    simpa only [Fintype.card_fin] using cycleMean_batch_permutation σ row
      (divisionOrbitBatchPosition prefixAction r)
  · intro L
    let G := cycleMean period g
    let weight (j : ℕ) := (1 - (9 / 10 : ℝ)) * (9 / 10 : ℝ) ^ (L - 1 - j)
    change cycleMean period (fun t => momentAt (9 / 10) (fun j => g (t + j) - G) 0 L ^ 2) =
      ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) * (corr (j - k + (k - j)) - G ^ 2)
    have hcenter : Function.Periodic (fun t => g t - G) period := hg.comp (fun x => x - G)
    have hcorr (lag : ℕ) : cycleMean period (fun t => (g t - G) * (g (t + lag) - G)) = corr lag - G ^ 2 :=
      (cycleMean_centered_lag_product hperiod hg lag).trans (by rw [hpair lag])
    rw [cycleMean_window_moment_sq (9 / 10) hcenter L]
    simp only [hcorr, weight]

end Transformer.Rotate90.CapriMicro
