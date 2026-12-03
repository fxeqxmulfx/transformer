module

public import Transformer.Rotate90.CapriMicro.DivisionCycleOrbitMeans
public import Transformer.Rotate90.CapriMicro.DivisionMeanPhaseDirection

/-!
# The native RMS reference from the sampler orbits

Source: `review/flat_spectrum.md`, *The adaptive mean from two input moments*.
The two statistics of the periodic batch stream used by the descent
argument are exactly the statistics on the seed's factored epoch cycle.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Grokking.AdamW Reference

/-- The reference and error radius used in the phase slope tests can be
read from the single-position and pair orbits of the seed's sampler.
The batch stream in the tests may use a different valid period. -/
theorem divisionRMSPhaseReference_of_native_orbits {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hper : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (w : Weights 8 16 4) (i : Coordinate 8 16 4) :
    ∃ (cut n : ℕ) (σ : Equiv.Perm (Fin 4656)) (prefixAction : ℕ → Equiv.Perm (Fin 4656)),
      0 < n ∧ cut + n ≤ wordModulus ∧
      let row (a : Fin 4656) := divisionBatchGradient CapriMini.epsilon w
        [(s 0).table.get
          (((s (10 * cut + 1)).sampler.order.get a).castLE (CapriMini.fullTraining.fits.trans (by omega)))] i
      let G := (∑ r ∈ range (10 * n),
        let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
        (∑ a : Fin L, shuffleOrbitMean σ row (divisionOrbitBatchPosition prefixAction r a)) / L) /
          ((10 * n : ℕ) : ℝ)
      let S := (∑ r ∈ range (10 * n),
        let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
        (∑ a : Fin L, ∑ b : Fin L,
          shuffleOrbitMean (Prod.map σ σ) (fun x => row x.1 * row x.2)
            (divisionOrbitBatchPosition prefixAction r a, divisionOrbitBatchPosition prefixAction r b)) /
              (L : ℝ) ^ 2) / ((10 * n : ℕ) : ℝ)
      let R := √S + 1 / 100000000
      divisionRMSPhaseReference w p batch i =
        (-(w i / 100) - G / R, (17 / 10) * √(2 * S - 2 * √S * |G|) / R) := by
  obtain ⟨cut, n, σ, prefixAction, hn, hlen, hperg, hmeans⟩ :=
    divisionContinuation_raw_moment_means_of_orbits hpath w i
  let T := orderOf σ * (10 * n)
  let g (t : ℕ) := divisionBatchGradient CapriMini.epsilon w
    (divisionContinuationSample (s (10 * cut + t)) (10 * cut + t)).2 i
  let r (t : ℕ) := divisionBatchGradient CapriMini.epsilon w (batch t) i
  let tail (t : ℕ) := r (10 * cut + t)
  have hT : 0 < T := Nat.mul_pos (orderOf_pos σ) (Nat.mul_pos (by decide) hn)
  have hr : Function.Periodic r p := hper.comp (fun b => divisionBatchGradient CapriMini.epsilon w b i)
  have htail : Function.Periodic tail p := by
    intro t
    change r (10 * cut + (t + p)) = r (10 * cut + t)
    rw [← Nat.add_assoc, hr]
  have hsame : g =ᶠ[atTop] tail := by
    obtain ⟨a, ha⟩ := eventually_atTop.mp hbatch
    apply eventually_atTop.mpr
    refine ⟨a, fun t ht => ?_⟩
    exact congrArg (fun b => divisionBatchGradient CapriMini.epsilon w b i)
      (ha _ (ht.trans (Nat.le_add_left _ _)))
  have hG := (cycleMean_eq_of_eventuallyEq_periodic hT hp hperg htail hsame).trans
    (cycleMean_shift hr (10 * cut))
  have hr₂ : Function.Periodic (fun t => r t ^ 2) p :=
    fun t => congrArg (fun x : ℝ => x ^ 2) (hr t)
  have hS := (cycleMean_eq_of_eventuallyEq_periodic hT hp
    (fun t => congrArg (fun x : ℝ => x ^ 2) (hperg t))
    (fun t => congrArg (fun x : ℝ => x ^ 2) (htail t))
    (hsame.mono fun _ h => congrArg (fun x : ℝ => x ^ 2) h)).trans (cycleMean_shift hr₂ (10 * cut))
  have h₁ := (hmeans (9 / 10) (by norm_num) (by norm_num)).1
  have h₂ := (hmeans (49 / 50) (by norm_num) (by norm_num)).2
  rw [cycleMean_periodicMoment (9 / 10) g hT (by norm_num) (by norm_num) hperg] at h₁
  rw [cycleMean_periodicMoment (49 / 50) (fun t => g t ^ 2) hT (by norm_num) (by norm_num)
    (fun t => congrArg (fun x : ℝ => x ^ 2) (hperg t))] at h₂
  refine ⟨cut, n, σ, prefixAction, hn, hlen, ?_⟩
  unfold divisionRMSPhaseReference
  change (-(w i / 100) - cycleMean p r / (√(cycleMean p (fun t => r t ^ 2)) + 1 / 100000000),
    (17 / 10) * √(2 * cycleMean p (fun t => r t ^ 2) -
      2 * √(cycleMean p (fun t => r t ^ 2)) * |cycleMean p r|) /
        (√(cycleMean p (fun t => r t ^ 2)) + 1 / 100000000)) = _
  rw [← hG, ← hS, h₁, h₂]

end Transformer.Rotate90.CapriMicro
