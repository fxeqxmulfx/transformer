module

public import Transformer.Rotate90.CapriMicro.DivisionCycleOrbitMeans
public import Transformer.Rotate90.CapriMicro.DivisionMeanPhaseDirection
public import Transformer.Grokking.AdamW.PeriodicPairWindow

/-!
# Bounding native phase velocity from pairs of sampler positions

Source: `review/flat_spectrum.md`, *Lagged squared-gradient correlations*.
Pair orbits give all lagged products of the ordinary minibatch gradient.
Its short-window energy bounds the error around the same native RMS reference.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Reference Grokking.AdamW
open CapriMini (fullTraining epsilon)

/-- Mean ordinary gradient product at a given lag, using the position
orbits of the two relevant batch templates. -/
noncomputable def divisionOrbitGradientCorrelation (σ : Equiv.Perm (Fin 4656))
    (prefixAction : ℕ → Equiv.Perm (Fin 4656)) (row : Fin 4656 → ℝ) (p lag : ℕ) : ℝ :=
  (∑ r ∈ range (10 * p),
    let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
    let M := divisionOrbitBatchLength (divisionOrbitBatchPhase (r + lag))
    (∑ a : Fin L, ∑ b : Fin M,
      shuffleOrbitMean (Prod.map σ σ) (fun x => row x.1 * row x.2)
        (divisionOrbitBatchPosition prefixAction r a, divisionOrbitBatchPosition prefixAction (r + lag) b)) /
      ((L : ℝ) * M)) / ((10 * p : ℕ) : ℝ)

/-- The lagged product mean of any scalar batch template is determined by
the two-position orbits. The formula includes lags across word boundaries. -/
theorem cycleMean_batch_lag_product_of_orbit_template (σ : Equiv.Perm (Fin 4656))
    (prefixAction : ℕ → Equiv.Perm (Fin 4656)) (row : Fin 4656 → ℝ) (p : ℕ)
    {g : ℕ → ℝ} (htrace : ∀ k r : ℕ, let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
      g (k * (10 * p) + r) =
        (∑ a : Fin L, row ((σ ^ k) (divisionOrbitBatchPosition prefixAction r a))) / L) (lag : ℕ) :
    cycleMean (orderOf σ * (10 * p)) (fun t => g t * g (t + lag)) =
      divisionOrbitGradientCorrelation σ prefixAction row p lag := by
  rw [divisionOrbitGradientCorrelation, cycleMean_blocks]
  congr 1
  refine sum_congr rfl fun r _ => ?_
  simp only [Nat.add_assoc, htrace]
  simpa only [Fintype.card_fin] using cycleMean_batch_permutation_product σ row
    (divisionOrbitBatchPosition prefixAction r) (divisionOrbitBatchPosition prefixAction (r + lag))

/-- For either exact seed, the lagged pair means give an error radius
for the uniform frozen-phase velocity on the true sampler tail. The
center of the error interval keeps the decoupled decay term. -/
theorem divisionContinuation_pair_window_radius_of_orbits {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (w : Weights 8 16 4) (i : Coordinate 8 16 4) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin 4656)) (prefixAction : ℕ → Equiv.Perm (Fin 4656)),
      0 < p ∧ cut + p ≤ wordModulus ∧
      let T := orderOf σ * (10 * p)
      let batch (t : ℕ) := (divisionContinuationSample (state (10 * cut + t)) (10 * cut + t)).2
      let g (t : ℕ) := divisionBatchGradient epsilon w (batch t) i
      let row (a : Fin 4656) := divisionBatchGradient epsilon w
        [(state 0).table.get
          (((state (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
      let G := cycleMean T g
      let S := cycleMean T (fun t => g t ^ 2)
      let corr := divisionOrbitGradientCorrelation σ prefixAction row p
      Function.Periodic g T ∧ (∀ lag, cycleMean T (fun t => g t * g (t + lag)) = corr lag) ∧
      ∀ L : ℕ, let weight (j : ℕ) := (1 - (49 / 50 : ℝ)) * (49 / 50 : ℝ) ^ (L - 1 - j)
        let E := ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) *
          (corr (j - k + (k - j)) - G ^ 2)
        0 < L → 0 < S →
          |divisionMixedPhaseVelocity w batch (divisionUniformPhasePlan T) i -
              (divisionRMSPhaseReference w T batch i).1| ≤
            (17 / 10) * ((2 * |G| * (√E / (1 - (49 / 50 : ℝ) ^ L)) + 2 * (S - G ^ 2)) / √S) /
              (√S + 1 / 100000000) := by
  obtain ⟨cut, p, σ, prefixAction, hp, hsize, hper, htrace⟩ :=
    divisionContinuation_gradient_orbit_cycle hpath w i
  let T := orderOf σ * (10 * p)
  let batch (t : ℕ) := (divisionContinuationSample (state (10 * cut + t)) (10 * cut + t)).2
  let g (t : ℕ) := divisionBatchGradient epsilon w (batch t) i
  change Function.Periodic g T at hper
  let row (a : Fin 4656) := divisionBatchGradient epsilon w
    [(state 0).table.get
      (((state (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
  change (∀ k r : ℕ, let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
    g (k * (10 * p) + r) =
      (∑ a : Fin L, row ((σ ^ k) (divisionOrbitBatchPosition prefixAction r a))) / L) at htrace
  let G := cycleMean T g
  let S := cycleMean T (fun t => g t ^ 2)
  let corr := divisionOrbitGradientCorrelation σ prefixAction row p
  have hT : 0 < T := Nat.mul_pos (orderOf_pos σ) (Nat.mul_pos (by decide) hp)
  have hc (lag : ℕ) : cycleMean T (fun t => g t * g (t + lag)) = corr lag :=
    cycleMean_batch_lag_product_of_orbit_template σ prefixAction row p htrace lag
  refine ⟨cut, p, σ, prefixAction, hp, hsize, hper, hc, fun L hL hS => ?_⟩
  let weight (j : ℕ) := (1 - (49 / 50 : ℝ)) * (49 / 50 : ℝ) ^ (L - 1 - j)
  let E := ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) *
    (corr (j - k + (k - j)) - G ^ 2)
  have hcenter : Function.Periodic (fun t => g t - G) T := fun t =>
    congrArg (fun x : ℝ => x - G) (hper t)
  have hcentered (lag : ℕ) :
      cycleMean T (fun t => (g t - G) * (g (t + lag) - G)) = corr lag - G ^ 2 :=
    (cycleMean_centered_lag_product hT hper lag).trans (by rw [hc lag])
  have he : cycleMean T (fun t => momentAt (49 / 50) (fun j => g (t + j) - G) 0 L ^ 2) = E := by
    rw [cycleMean_window_moment_sq (49 / 50) hcenter L]
    simp only [E, weight, hcentered]
  have hb := abs_cycleMean_periodicDirection_sub_rms_le_of_pair_window_energy hT hL hper
    (1 / 100000000) (by norm_num) hS
  let adaptive := cycleMean T (periodicDirection (9 / 10) (49 / 50) (1 / 100000000) T g)
  change |adaptive - G / (√S + 1 / 100000000)| ≤
    (17 / 10) * ((2 * |G| * (√(cycleMean T (fun t =>
      momentAt (49 / 50) (fun j => g (t + j) - G) 0 L ^ 2)) / (1 - (49 / 50 : ℝ) ^ L)) +
        2 * (S - G ^ 2)) / √S) / (√S + 1 / 100000000) at hb
  rw [he] at hb
  change |divisionMixedPhaseVelocity w batch (divisionUniformPhasePlan T) i -
    (divisionRMSPhaseReference w T batch i).1| ≤ _
  rw [divisionMixedPhaseVelocity_uniform w hT]
  have hmean : cycleMean T (divisionFrozenCycleDirection w T batch i) = adaptive := by
    unfold divisionFrozenCycleDirection
    rw [show (98 / 100 : ℝ) = 49 / 50 by norm_num]
  rw [hmean]
  change |-(w i / 100) - adaptive - (-(w i / 100) - G / (√S + 1 / 100000000))| ≤ _
  rw [show -(w i / 100) - adaptive - (-(w i / 100) - G / (√S + 1 / 100000000)) =
    -(adaptive - G / (√S + 1 / 100000000)) by ring, abs_neg]
  exact hb

example (w : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  divisionContinuation_pair_window_radius_of_orbits
    (fun t => (divisionAdamWContinuation_total (fun _ => 1 / 5) t 17).choose_spec) w i

end Transformer.Rotate90.CapriMicro
