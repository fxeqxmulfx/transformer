module

public import Transformer.Rotate90.CapriMicro.DivisionBatchCycle

/-!
# The native minibatch cycle belongs to the seed

Source: `review/flat_spectrum.md`, *Rate-independent balance on the periodic sampler*.
The continued SplitMix64 sampler is initialized from the original run.
Its eventual batch cycle is shared by all continuation learning rates
from that seed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter

private theorem continuation_sample_congr {s v : DivisionAdamWState} (t : ℕ)
    (hs : s.sampler = v.sampler) (ht : s.table = v.table) :
    divisionContinuationSample s t = divisionContinuationSample v t := by
  apply Option.some.inj
  calc
    some (divisionContinuationSample s t) = _ :=
      (divisionContinuationSample_spec s t).symm
    _ = CapriMini.scheduledBatch CapriMini.fullTraining (2000 + t) v.table v.sampler := by rw [hs, ht]
    _ = _ := divisionContinuationSample_spec v t

/-- At every continuation update, all choices of learning rates preserve
the seed's split, sampler state, and scheduled batch. -/
theorem divisionContinuation_sampler_independent {seed : UInt32} {a b : ℕ → ℝ}
    {s v : ℕ → DivisionAdamWState}
    (ha : ∀ t, divisionAdamWContinuation a t seed = some (s t))
    (hb : ∀ t, divisionAdamWContinuation b t seed = some (v t)) (t : ℕ) :
    (s t).sampler = (v t).sampler ∧ (s t).table = (v t).table ∧
      divisionContinuationSample (s t) t = divisionContinuationSample (v t) t := by
  have hdata (n : ℕ) : (s n).sampler = (v n).sampler ∧ (s n).table = (v n).table := by
    induction n with
    | zero =>
      have h : s 0 = v 0 := Option.some.inj ((ha 0).symm.trans (hb 0))
      rw [h]
      exact ⟨rfl, rfl⟩
    | succ n ih =>
      obtain ⟨hsa, hta⟩ := divisionContinuation_sampler_table_succ ha n
      obtain ⟨hsb, htb⟩ := divisionContinuation_sampler_table_succ hb n
      have he := continuation_sample_congr n ih.1 ih.2
      exact ⟨hsa.trans ((congrArg Prod.fst he).trans hsb.symm), hta.trans (ih.2.trans htb.symm)⟩
  exact ⟨(hdata t).1, (hdata t).2, continuation_sample_congr t (hdata t).1 (hdata t).2⟩

/-- The eventual batches can be chosen for the seed before choosing any
phase-dependent continuation schedule. -/
theorem divisionContinuation_batch_cycle_for_seed (seed : UInt32) :
    ∃ (p : ℕ) (batch : ℕ → List (Fin 9312)), 0 < p ∧ Function.Periodic batch p ∧
      ∀ {rate : ℕ → ℝ} {s : ℕ → DivisionAdamWState},
        (∀ t, divisionAdamWContinuation rate t seed = some (s t)) →
        (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch := by
  choose baseline hbase using fun t => divisionAdamWContinuation_total (fun _ => 1) t seed
  obtain ⟨p, batch, hp, hperiod, hbatch⟩ := divisionContinuation_batch_eventually_periodic hbase
  refine ⟨p, batch, hp, hperiod, fun {_ _} hpath => ?_⟩
  filter_upwards [hbatch] with t ht
  exact (congrArg Prod.snd (divisionContinuation_sampler_independent hpath hbase t).2.2).trans ht

example (seed : UInt32) :=
  divisionContinuation_sampler_independent
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec)
    (fun t => (divisionAdamWContinuation_total (fun _ => 2) t seed).choose_spec) 1

example := divisionContinuation_batch_cycle_for_seed 11
example := divisionContinuation_batch_cycle_for_seed 17

end Transformer.Rotate90.CapriMicro
