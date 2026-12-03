module

public import Transformer.Rotate90.CapriMicro.DivisionEpochCycle
public import Transformer.Rotate90.Reference.ShuffleOrbitMeans

/-!
# Mean frozen moments on the exact sampler

Source: `review/flat_spectrum.md`, *Moment means from permutation orbits*.
Over the word cycle, each batch template samples positions of one
carried order. The raw mean and mean-square buffers are given by
averages over individual positions and pairs, respectively.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Reference Grokking.AdamW
open CapriMini (fullTraining batchSize batchSlots epsilon)

/-- The native slice number for an update within the word cycle. -/
def divisionOrbitBatchPhase (phase : ℕ) : Fin 10 := ⟨phase % 10, Nat.mod_lt _ (by decide)⟩

/-- Length of the slice, including the short final batch. -/
def divisionOrbitBatchLength (phase : Fin 10) : ℕ :=
  min (phase.val * batchSize + batchSize) fullTraining.rows - phase.val * batchSize

/-- Translate a position inside the slice to its position in the epoch. -/
def divisionOrbitBatchOffset (phase : Fin 10) (a : Fin (divisionOrbitBatchLength phase)) :
    Fin fullTraining.rows :=
  ⟨phase.val * batchSize + a.val, by
    have ha := a.isLt
    unfold divisionOrbitBatchLength at ha
    omega⟩

private theorem batchSlots_eq_template (table : Vector (Fin 9312) 9312)
    (sampler : Shuffle fullTraining.rows) (j : Fin 10) :
    batchSlots fullTraining table sampler j.val =
      List.ofFn (fun a : Fin (divisionOrbitBatchLength j) =>
        table.get ((sampler.order.get (divisionOrbitBatchOffset j a)).castLE (fullTraining.fits.trans (by omega)))) := by
  apply List.ext_getElem
  · simp only [batchSlots, List.length_map, Array.length_toList, Array.size_extract, Vector.size_toArray,
      List.length_ofFn, divisionOrbitBatchLength]
  · intro a ha hb
    simp only [batchSlots, List.getElem_map, Array.getElem_toList, Array.getElem_extract, List.getElem_ofFn]
    rfl

private theorem divisionBatchGradient_template_mean {m : ℕ} (w : Weights 8 16 4)
    (i : Coordinate 8 16 4) (f : Fin m → Fin 9312) :
    divisionBatchGradient epsilon w (List.ofFn f) i =
      (∑ a, divisionBatchGradient epsilon w [f a] i) / m := by
  simp only [divisionBatchGradient, List.length_ofFn, List.map_ofFn, List.sum_ofFn,
    Function.comp_def, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    List.length_cons, List.length_nil, zero_add, Nat.cast_one, div_one]

/-- Read a batch position back through the within-cycle prefix permutation. -/
def divisionOrbitBatchPosition (prefixAction : ℕ → Equiv.Perm (Fin 4656)) (phase : ℕ)
    (a : Fin (divisionOrbitBatchLength (divisionOrbitBatchPhase phase))) : Fin 4656 :=
  prefixAction (phase / 10) (divisionOrbitBatchOffset (divisionOrbitBatchPhase phase) a)

/-- At frozen weights each native gradient is the mean of its batch
template on the appropriate repeat of the return permutation. The
template identity also holds across word-cycle boundaries. -/
theorem divisionContinuation_gradient_orbit_cycle {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (w : Weights 8 16 4) (i : Coordinate 8 16 4) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin 4656)) (prefixAction : ℕ → Equiv.Perm (Fin 4656)),
      0 < p ∧ cut + p ≤ wordModulus ∧
      let T := orderOf σ * (10 * p)
      let g (t : ℕ) := divisionBatchGradient epsilon w
        (divisionContinuationSample (s (10 * cut + t)) (10 * cut + t)).2 i
      let row (a : Fin 4656) := divisionBatchGradient epsilon w
        [(s 0).table.get
          (((s (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
      Function.Periodic g T ∧ ∀ k r : ℕ,
        let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
        g (k * (10 * p) + r) =
          (∑ a : Fin L, row ((σ ^ k) (divisionOrbitBatchPosition prefixAction r a))) / L := by
  obtain ⟨cut, p, σ, prefixAction, hp, hlen, _, horder, hbatch⟩ := divisionContinuation_epoch_cycle hpath
  let T := orderOf σ * (10 * p)
  let g (t : ℕ) := divisionBatchGradient epsilon w
    (divisionContinuationSample (s (10 * cut + t)) (10 * cut + t)).2 i
  let row (a : Fin 4656) := divisionBatchGradient epsilon w
    [(s 0).table.get
      (((s (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
  have hper : Function.Periodic g T := by
    intro t
    let j : Fin 10 := ⟨t % 10, Nat.mod_lt _ (by decide)⟩
    have hj : 10 * (t / 10) + j.val = t := by
      simpa only [j, Nat.add_comm] using Nat.mod_add_div t 10
    have hh := hbatch (cut + t / 10) (Nat.le_add_right _ _) j
    have e₁ : 10 * (cut + t / 10 + orderOf σ * p) + j.val = 10 * cut + (t + T) := by
      calc
        _ = 10 * cut + ((10 * (t / 10) + j.val) + T) := by dsimp only [T]; ring
        _ = _ := by rw [hj]
    have e₂ : 10 * (cut + t / 10) + j.val = 10 * cut + t := by
      rw [Nat.mul_add, Nat.add_assoc, hj]
    dsimp only at hh
    rw [e₁, e₂] at hh
    exact congrArg (fun batch => divisionBatchGradient epsilon w batch i) hh
  have htrace (k r : ℕ) :
      let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
      g (k * (10 * p) + r) =
        (∑ a : Fin L, row ((σ ^ k) (divisionOrbitBatchPosition prefixAction r a))) / L := by
    let j := divisionOrbitBatchPhase r
    have hj : 10 * (r / 10) + j.val = r := by
      simpa only [j, divisionOrbitBatchPhase, Nat.add_comm] using Nat.mod_add_div r 10
    have he : 10 * cut + (k * (10 * p) + r) = 10 * (cut + k * p + r / 10) + j.val := by
      calc
        _ = 10 * cut + (k * (10 * p) + (10 * (r / 10) + j.val)) := by rw [hj]
        _ = _ := by ring
    dsimp only [g]
    rw [he, divisionContinuation_batch_eq_epoch hpath _ j, batchSlots_eq_template _ _ j,
      divisionBatchGradient_template_mean]
    simp only [horder, row, divisionOrbitBatchPosition, j]
  exact ⟨cut, p, σ, prefixAction, hp, hlen, hper, htrace⟩

/-- Both mean raw buffers at frozen weights are determined by short
orbits on one word cycle of the exact seed's sampler. The formula for
the second buffer uses pairs in the same batch and the same epoch. -/
theorem divisionContinuation_raw_moment_means_of_orbits {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (w : Weights 8 16 4) (i : Coordinate 8 16 4) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin 4656)) (prefixAction : ℕ → Equiv.Perm (Fin 4656)),
      0 < p ∧ cut + p ≤ wordModulus ∧
      let T := orderOf σ * (10 * p)
      let g (t : ℕ) := divisionBatchGradient epsilon w
        (divisionContinuationSample (s (10 * cut + t)) (10 * cut + t)).2 i
      let row (a : Fin 4656) := divisionBatchGradient epsilon w
        [(s 0).table.get
          (((s (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
      Function.Periodic g T ∧ ∀ β : ℝ, 0 ≤ β → β < 1 →
        cycleMean T (fun t => periodicMoment β T g (t + 1)) =
          (∑ r ∈ range (10 * p),
            let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
            (∑ a : Fin L, shuffleOrbitMean σ row (divisionOrbitBatchPosition prefixAction r a)) / L) /
            ((10 * p : ℕ) : ℝ) ∧
        cycleMean T (fun t => periodicMoment β T (fun t => g t ^ 2) (t + 1)) =
          (∑ r ∈ range (10 * p),
            let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
            (∑ a : Fin L, ∑ b : Fin L,
              shuffleOrbitMean (Prod.map σ σ) (fun x => row x.1 * row x.2)
                (divisionOrbitBatchPosition prefixAction r a, divisionOrbitBatchPosition prefixAction r b)) /
                  (L : ℝ) ^ 2) / ((10 * p : ℕ) : ℝ) := by
  obtain ⟨cut, p, σ, prefixAction, hp, hlen, hper, htrace⟩ :=
    divisionContinuation_gradient_orbit_cycle hpath w i
  let T := orderOf σ * (10 * p)
  let g (t : ℕ) := divisionBatchGradient epsilon w
    (divisionContinuationSample (s (10 * cut + t)) (10 * cut + t)).2 i
  let row (a : Fin 4656) := divisionBatchGradient epsilon w
    [(s 0).table.get
      (((s (10 * cut + 1)).sampler.order.get a).castLE (fullTraining.fits.trans (by omega)))] i
  change (∀ k r : ℕ, let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
    g (k * (10 * p) + r) =
      (∑ a : Fin L, row ((σ ^ k) (divisionOrbitBatchPosition prefixAction r a))) / L) at htrace
  have hT : 0 < T := Nat.mul_pos (orderOf_pos σ) (Nat.mul_pos (by decide) hp)
  refine ⟨cut, p, σ, prefixAction, hp, hlen, hper, fun β hb hβ => ⟨?_, ?_⟩⟩
  · change cycleMean T (fun t => periodicMoment β T g (t + 1)) = _
    rw [cycleMean_periodicMoment β g hT hb hβ hper, cycleMean_blocks]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
    change cycleMean (orderOf σ) (fun k => g (k * (10 * p) + r)) =
      (∑ a : Fin L, shuffleOrbitMean σ row (divisionOrbitBatchPosition prefixAction r a)) / L
    simp_rw [htrace]
    simpa only [Fintype.card_fin] using cycleMean_batch_permutation σ row
      (divisionOrbitBatchPosition prefixAction r)
  · change cycleMean T (fun t => periodicMoment β T (fun t => g t ^ 2) (t + 1)) = _
    rw [cycleMean_periodicMoment β _ hT hb hβ (fun t => congrArg (fun x : ℝ => x ^ 2) (hper t)),
      cycleMean_blocks]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    let L := divisionOrbitBatchLength (divisionOrbitBatchPhase r)
    change cycleMean (orderOf σ) (fun k => g (k * (10 * p) + r) ^ 2) =
      (∑ a : Fin L, ∑ b : Fin L, shuffleOrbitMean (Prod.map σ σ) (fun x => row x.1 * row x.2)
        (divisionOrbitBatchPosition prefixAction r a, divisionOrbitBatchPosition prefixAction r b)) /
        (L : ℝ) ^ 2
    simp_rw [htrace]
    simpa only [Fintype.card_fin] using cycleMean_batch_permutation_sq σ row
      (divisionOrbitBatchPosition prefixAction r)

example (seed : UInt32) (w : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  divisionContinuation_raw_moment_means_of_orbits
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec) w i

example (seed : UInt32) (w : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  divisionContinuation_gradient_orbit_cycle
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec) w i

end Transformer.Rotate90.CapriMicro
