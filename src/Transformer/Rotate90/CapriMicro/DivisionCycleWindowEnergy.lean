module

public import Transformer.Rotate90.CapriMicro.DivisionCycleOrbitMeans
public import Transformer.Grokking.AdamW.PeriodicWindowEnergy

/-!
# Short-window energy on the native division sampler

Source: `review/flat_spectrum.md`, *Lagged squared-gradient correlations*.
The periodic variance estimate uses short-window energy at frozen weights.
Each lag requires only the joint position orbits of two batch templates,
including when the templates straddle an epoch or a word-cycle boundary.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Reference Grokking.AdamW
open CapriMini (fullTraining epsilon)

/-- Product of two squared template means, averaged over the common
position orbits. The two templates may have different batch lengths. -/
noncomputable def divisionOrbitSquaredGradientProduct (σ : Equiv.Perm (Fin 4656))
    (prefixAction : ℕ → Equiv.Perm (Fin 4656)) (row : Fin 4656 → ℝ) (r v : ℕ) : ℝ :=
  let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
  let M := divisionOrbitBatchLength (divisionOrbitBatchPhase v)
  let a := divisionOrbitBatchPosition prefixAction r
  let b := divisionOrbitBatchPosition prefixAction v
  let step := Prod.map (Prod.map σ σ) (Prod.map σ σ)
  let score (x : (Fin 4656 × Fin 4656) × (Fin 4656 × Fin 4656)) :=
    (row x.1.1 * row x.1.2) * (row x.2.1 * row x.2.2)
  (∑ x : (Fin L × Fin L) × (Fin M × Fin M),
    shuffleOrbitMean step score ((a x.1.1, a x.1.2), (b x.2.1, b x.2.2))) /
      ((L : ℝ) ^ 2 * (M : ℝ) ^ 2)

/-- The word-cycle mean of the lagged squared-gradient products. -/
noncomputable def divisionOrbitSquaredGradientCorrelation (σ : Equiv.Perm (Fin 4656))
    (prefixAction : ℕ → Equiv.Perm (Fin 4656)) (row : Fin 4656 → ℝ) (p lag : ℕ) : ℝ :=
  (∑ r ∈ range (10 * p), divisionOrbitSquaredGradientProduct σ prefixAction row r (r + lag)) /
    ((10 * p : ℕ) : ℝ)

/-- Compute all centered short-window energies using lagged products
of frozen batch gradients on the exact seed's sampler. The resulting
radius controls the same mean adaptive direction as the two-moment
reference. -/
theorem divisionContinuation_window_energy_of_orbits {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (w : Weights 8 16 4) (i : Coordinate 8 16 4) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin 4656)) (prefixAction : ℕ → Equiv.Perm (Fin 4656)),
      0 < p ∧ cut + p ≤ wordModulus ∧
      let T := orderOf σ * (10 * p)
      let g (t : ℕ) := divisionBatchGradient epsilon w
        (divisionContinuationSample (state (10 * cut + t)) (10 * cut + t)).2 i
      let row (a : Fin 4656) := divisionBatchGradient epsilon w
        [(state 0).table.get
          (((state (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
      let S := cycleMean T (fun t => g t ^ 2)
      let corr := divisionOrbitSquaredGradientCorrelation σ prefixAction row p
      Function.Periodic g T ∧
      (∀ lag, cycleMean T (fun t => g t ^ 2 * g (t + lag) ^ 2) = corr lag) ∧
      ∀ L : ℕ, let weight (j : ℕ) := (1 - (49 / 50 : ℝ)) * (49 / 50 : ℝ) ^ (L - 1 - j)
        let E := ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) *
          (corr (j - k + (k - j)) - S ^ 2)
        cycleMean T (fun t => momentAt (49 / 50) (fun j => g (t + j) ^ 2 - S) 0 L ^ 2) = E ∧
        (0 < L → 0 < S →
          |cycleMean T (periodicDirection (9 / 10) (49 / 50) (1 / 100000000) T g) -
              cycleMean T g / (√S + 1 / 100000000)| ≤
            (17 / 10) * ((√E / (1 - (49 / 50 : ℝ) ^ L)) / √S) / (√S + 1 / 100000000)) := by
  obtain ⟨cut, p, σ, prefixAction, hp, hsize, hper, htrace⟩ :=
    divisionContinuation_gradient_orbit_cycle hpath w i
  let T := orderOf σ * (10 * p)
  let g (t : ℕ) := divisionBatchGradient epsilon w
    (divisionContinuationSample (state (10 * cut + t)) (10 * cut + t)).2 i
  let row (a : Fin 4656) := divisionBatchGradient epsilon w
    [(state 0).table.get
      (((state (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
  change (∀ k r : ℕ, let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
    g (k * (10 * p) + r) =
      (∑ a : Fin L, row ((σ ^ k) (divisionOrbitBatchPosition prefixAction r a))) / L) at htrace
  let S := cycleMean T (fun t => g t ^ 2)
  let corr := divisionOrbitSquaredGradientCorrelation σ prefixAction row p
  have hT : 0 < T := Nat.mul_pos (orderOf_pos σ) (Nat.mul_pos (by decide) hp)
  have hc (lag : ℕ) : cycleMean T (fun t => g t ^ 2 * g (t + lag) ^ 2) = corr lag := by
    unfold T corr divisionOrbitSquaredGradientCorrelation
    rw [cycleMean_blocks]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    simp only [Nat.add_assoc, htrace, divisionOrbitSquaredGradientProduct]
    simpa only [Fintype.card_fin] using cycleMean_batch_permutation_square_product σ row
      (divisionOrbitBatchPosition prefixAction r) (divisionOrbitBatchPosition prefixAction (r + lag))
  refine ⟨cut, p, σ, prefixAction, hp, hsize, hper, hc, fun L => ?_⟩
  let weight (j : ℕ) := (1 - (49 / 50 : ℝ)) * (49 / 50 : ℝ) ^ (L - 1 - j)
  let E := ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) *
    (corr (j - k + (k - j)) - S ^ 2)
  have hsq : Function.Periodic (fun t => g t ^ 2) T := fun t =>
    congrArg (fun x : ℝ => x ^ 2) (hper t)
  have hcenter : Function.Periodic (fun t => g t ^ 2 - S) T := fun t =>
    congrArg (fun x : ℝ => x - S) (hsq t)
  have he : cycleMean T (fun t => momentAt (49 / 50) (fun j => g (t + j) ^ 2 - S) 0 L ^ 2) = E := by
    rw [cycleMean_window_moment_sq (49 / 50) hcenter L]
    simp only [E, weight, cycleMean_centered_lag_product hT hsq, hc, S]
  refine ⟨he, fun hL hS => ?_⟩
  have hb := abs_cycleMean_periodicDirection_sub_rms_le_of_window_energy hT hL hper
    (1 / 100000000) (by norm_num) hS
  change |cycleMean T (periodicDirection (9 / 10) (49 / 50) (1 / 100000000) T g) -
      cycleMean T g / (√S + 1 / 100000000)| ≤
    (17 / 10) * ((√(cycleMean T (fun t =>
      momentAt (49 / 50) (fun j => g (t + j) ^ 2 - S) 0 L ^ 2)) /
      (1 - (49 / 50 : ℝ) ^ L)) / √S) / (√S + 1 / 100000000) at hb
  rw [he] at hb
  exact hb

example (w : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  divisionContinuation_window_energy_of_orbits
    (fun t => (divisionAdamWContinuation_total (fun _ => 1 / 5) t 11).choose_spec) w i

end Transformer.Rotate90.CapriMicro
