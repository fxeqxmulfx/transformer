module

public import Transformer.Rotate90.CapriMicro.DivisionSamplerWord
public import Transformer.Rotate90.Reference.ShuffleCycle
public import Mathlib.GroupTheory.OrderOfElement

/-!
# The word cycle of the native AdamW sampler

Source: `review/flat_spectrum.md`, *The generator word and the carried order*.
Each seed's carried order evolves by the repeated Fisher–Yates actions
of its generator word. This gives the batch period in terms of one word
cycle and the order of its return permutation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Reference CapriMini

private theorem divisionContinuation_samplerAtUpdate {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) (t : ℕ) :
    samplerAtUpdate (2000 + t) (s t).sampler = some (s (t + 1)).sampler := by
  have hbatch := congrArg (Option.map Prod.fst) (divisionContinuationSample_spec (s t) t)
  rw [(divisionContinuation_sampler_table_succ hpath t).1]
  rw [Option.map_some] at hbatch
  refine Eq.trans ?_ hbatch
  unfold samplerAtUpdate scheduledBatch
  change (if 0 < 2000 + t ∧ (2000 + t) % 10 = 0 then shuffle (s t).sampler else some (s t).sampler) = _
  split
  · rename_i h
    simp only [show batchesPerEpoch fullTraining = 10 by decide, ite_eq_left h]
    cases shuffle (s t).sampler <;> rfl
  · rename_i h
    simp only [show batchesPerEpoch fullTraining = 10 by decide, ite_eq_right h]
    rfl

private theorem divisionContinuation_within_epoch {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) (e j : ℕ) (hj : j < 10) :
    (s (10 * e + j + 1)).sampler = (s (10 * e + 1)).sampler := by
  induction j with
  | zero => simp only [Nat.add_zero]
  | succ j ih =>
    have h := divisionContinuation_samplerAtUpdate hpath (10 * e + (j + 1))
    have hn : (2000 + (10 * e + (j + 1))) % 10 ≠ 0 := by omega
    simp only [samplerAtUpdate, hn, and_false, ite_false] at h
    exact (Option.some.inj h).symm.trans (ih (by omega))

private theorem divisionContinuation_epoch_succ {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) (e : ℕ) :
    shuffle (s (10 * e + 1)).sampler = some (s (10 * (e + 1) + 1)).sampler := by
  have h := divisionContinuation_samplerAtUpdate hpath (10 * (e + 1))
  have hphase : (2000 + 10 * (e + 1)) % 10 = 0 := by omega
  have hpos : 0 < 2000 + 10 * (e + 1) := by omega
  simp only [samplerAtUpdate, hphase, hpos, and_true, ite_true] at h
  have he := divisionContinuation_within_epoch hpath e 9 (by decide)
  rw [show 10 * e + 9 + 1 = 10 * (e + 1) by omega] at he
  rwa [← he]

/-- Every update reads its batch from the same carried order within
the epoch, including the short final slice. -/
theorem divisionContinuation_batch_eq_epoch {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) (e : ℕ) (j : Fin 10) :
    (divisionContinuationSample (s (10 * e + j.val)) (10 * e + j.val)).2 =
      batchSlots fullTraining (s 0).table (s (10 * e + 1)).sampler j.val := by
  have htable (t : ℕ) : (s t).table = (s 0).table := by
    induction t with
    | zero => rfl
    | succ t ih => exact (divisionContinuation_sampler_table_succ hpath t).2.trans ih
  let t := 10 * e + j.val
  have h := scheduledBatch_slots (next := (divisionContinuationSample (s t) t).1)
    (batch := (divisionContinuationSample (s t) t).2) (divisionContinuationSample_spec (s t) t)
  have hphase : (2000 + t) % batchesPerEpoch fullTraining = j.val := by
    change (2000 + (10 * e + j.val)) % 10 = j.val
    omega
  change (divisionContinuationSample (s t) t).2 = _
  rw [h, hphase, ← (divisionContinuation_sampler_table_succ hpath t).1, htable]
  exact congrArg (fun sampler => batchSlots fullTraining (s 0).table sampler j.val)
    (divisionContinuation_within_epoch hpath e j.val j.isLt)

private theorem divisionContinuation_batch_repeat_of_positions {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {cut p : ℕ} {σ : Equiv.Perm (Fin 4656)} {prefixAction : ℕ → Equiv.Perm (Fin 4656)}
    (horder : ∀ k r i, (s (10 * (cut + k * p + r) + 1)).sampler.order.get i =
      (s (10 * cut + 1)).sampler.order.get ((σ ^ k) (prefixAction r i)))
    (e : ℕ) (he : cut ≤ e) (j : Fin 10) :
    let t := 10 * (e + orderOf σ * p) + j.val
    (divisionContinuationSample (s t) t).2 = (divisionContinuationSample (s (10 * e + j.val)) (10 * e + j.val)).2 := by
  let sampler (k : ℕ) := (s (10 * k + 1)).sampler
  have hE : cut + 0 * p + (e - cut) = e := by omega
  have hP : cut + orderOf σ * p + (e - cut) = e + orderOf σ * p := by omega
  have heqOrd : (sampler (e + orderOf σ * p)).order = (sampler e).order := by
    apply Vector.ext
    intro i hi
    change (sampler (e + orderOf σ * p)).order.get ⟨i, hi⟩ = (sampler e).order.get ⟨i, hi⟩
    have ha := horder (orderOf σ) (e - cut) ⟨i, hi⟩
    have hb := horder 0 (e - cut) ⟨i, hi⟩
    rw [hP, pow_orderOf_eq_one] at ha
    rw [hE, pow_zero] at hb
    exact ha.trans hb.symm
  have h₁ := divisionContinuation_batch_eq_epoch hpath (e + orderOf σ * p) j
  have h₂ := divisionContinuation_batch_eq_epoch hpath e j
  dsimp only
  rw [h₁, h₂]
  change batchSlots fullTraining (s 0).table (sampler (e + orderOf σ * p)) j.val =
    batchSlots fullTraining (s 0).table (sampler e) j.val
  simp only [batchSlots, heqOrd]

/-- At the start of a continuation epoch the next shuffle uses the
carried generator word and order from the boundary. -/
theorem divisionContinuation_boundary_shuffle {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) (e : ℕ) :
    shuffle (n := 4656) (s (10 * e)).sampler = some (s (10 * e + 1)).sampler := by
  have h := divisionContinuation_samplerAtUpdate hpath (10 * e)
  have he : 0 < 2000 + 10 * e ∧ (2000 + 10 * e) % 10 = 0 := by omega
  simpa only [samplerAtUpdate, ite_eq_left he] using h

/-- If the generator word repeats at two epoch boundaries, the batches
are periodic from the earlier boundary with the induced return permutation.
The witness compares generator words while the exact sampler carries its order. -/
theorem divisionContinuation_batch_repeat_of_word_return {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {cut p : ℕ} (hreturn : (s (10 * (cut + p))).sampler.state = (s (10 * cut)).sampler.state) :
    ∃ σ : Equiv.Perm (Fin 4656), ∀ e, cut ≤ e → ∀ j : Fin 10,
      let t := 10 * (e + orderOf σ * p) + j.val
      (divisionContinuationSample (s t) t).2 = (divisionContinuationSample (s (10 * e + j.val)) (10 * e + j.val)).2 := by
  let sampler (e : ℕ) : Shuffle 4656 := (s (10 * e + 1)).sampler
  obtain ⟨perm, hperm⟩ := shuffle_position_action (divisionContinuation_boundary_shuffle hpath cut)
  have hstart := hperm (s (10 * (cut + p))).sampler.order
  rw [← hreturn] at hstart
  have heq : (sampler (cut + p)).state = (sampler cut).state := by
    have hw : shuffle (n := 4656) (s (10 * (cut + p))).sampler =
        some ⟨(sampler cut).state, Vector.ofFn (fun i => (s (10 * (cut + p))).sampler.order.get (perm i))⟩ := hstart
    rw [divisionContinuation_boundary_shuffle hpath (cut + p)] at hw
    have hw' := congrArg (Option.map (fun out : Shuffle 4656 => out.state)) hw
    change some (sampler (cut + p)).state = some (sampler cut).state at hw'
    exact Option.some.inj hw'
  obtain ⟨σ, prefixAction, _, horder⟩ := shuffle_cycle_of_word_return
    (fun word => shuffle_total (n := 4656) (by decide) ⟨word, Vector.ofFn id⟩)
    sampler (divisionContinuation_epoch_succ hpath) heq
  exact ⟨σ, divisionContinuation_batch_repeat_of_positions hpath horder⟩

/-- The native batch period factors into a generator-word cycle and its
return permutation. The within-cycle prefixes and powers of that
permutation recover the exact order for every later epoch. -/
theorem divisionContinuation_epoch_cycle {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin 4656)) (prefixAction : ℕ → Equiv.Perm (Fin 4656)),
      0 < p ∧ cut + p ≤ wordModulus ∧
      (∀ e, cut ≤ e → (s (10 * (e + p) + 1)).sampler.state = (s (10 * e + 1)).sampler.state) ∧
      (∀ k r i, (s (10 * (cut + k * p + r) + 1)).sampler.order.get i =
        (s (10 * cut + 1)).sampler.order.get ((σ ^ k) (prefixAction r i))) ∧
      ∀ e, cut ≤ e → ∀ j : Fin 10,
        let t := 10 * (e + orderOf σ * p) + j.val
        (divisionContinuationSample (s t) t).2 =
          (divisionContinuationSample (s (10 * e + j.val)) (10 * e + j.val)).2 := by
  let sampler (e : ℕ) := (s (10 * e + 1)).sampler
  obtain ⟨cut, p, σ, part, hp, hsize, hword, horder⟩ := shuffle_cycle_from_words
    (fun word => shuffle_total (n := 4656) (by decide) ⟨word, Vector.ofFn id⟩)
    sampler (fun e => divisionContinuation_sampler_word_lt hpath (10 * e))
    (divisionContinuation_epoch_succ hpath)
  exact ⟨cut, p, σ, part, hp, hsize, hword, horder, divisionContinuation_batch_repeat_of_positions hpath horder⟩

example (seed : UInt32) :=
  divisionContinuation_epoch_cycle
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec)

end Transformer.Rotate90.CapriMicro
