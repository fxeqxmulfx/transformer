module

public import Transformer.Rotate90.CapriMicro.DivisionEpochCycle
public import Mathlib.Algebra.Ring.Periodic

/-!
# Eventual periodicity of the native Capri Micro batches

Source: `review/flat_spectrum.md`, *The generator word and the carried order*.
The epoch period is the product of the word cycle length and the order
of one return permutation. Extend its repeating tail to absolute
update indices so the phase is unchanged in the AdamW moment formulas.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter

private theorem divisionContinuation_batch_extension_of_epoch_repeat
    (s : ℕ → DivisionAdamWState) {cut epochPeriod : ℕ} (hposEpoch : 0 < epochPeriod)
    (hbatch : ∀ e, cut ≤ e → ∀ j : Fin 10, let t := 10 * (e + epochPeriod) + j.val
      (divisionContinuationSample (s t) t).2 =
        (divisionContinuationSample (s (10 * e + j.val)) (10 * e + j.val)).2) :
    ∃ batch : ℕ → List (Fin 9312), Function.Periodic batch (10 * epochPeriod) ∧
      ∀ t, 10 * cut ≤ t → (divisionContinuationSample (s t) t).2 = batch t := by
  let period := 10 * epochPeriod
  have hpos : 0 < period := Nat.mul_pos (by decide) hposEpoch
  let f (t : ℕ) := (divisionContinuationSample (s t) t).2
  have htail (t : ℕ) (ht : 10 * cut ≤ t) : f (t + period) = f t := by
    let e := t / 10
    let j : Fin 10 := ⟨t % 10, by omega⟩
    have hindex : 10 * e + j.val = t := by
      simpa only [e, j, add_comm] using Nat.mod_add_div t 10
    have he : cut ≤ e := by dsimp only [e]; omega
    have h := hbatch e he j
    change f (10 * (e + epochPeriod) + j.val) = f (10 * e + j.val) at h
    rwa [Nat.mul_add, add_right_comm (10 * e), hindex] at h
  let start := 10 * cut
  let shift := period - start % period
  have hshift : start + shift = (start / period + 1) * period := by
    change start + (period - start % period) = (start / period + 1) * period
    rw [Nat.add_mul, Nat.one_mul]
    have hd := Nat.mod_add_div start period
    have hm := Nat.mod_lt start hpos
    rw [Nat.mul_comm period] at hd
    omega
  let batch (t : ℕ) := f (start + (t + shift) % period)
  have hPeriod : Function.Periodic batch period := by
    intro n
    simp only [batch, add_right_comm n period shift, Nat.add_mod_right]
  have hm (n k : ℕ) (hn : start ≤ n) : f (n + k * period) = f n := by
    induction k with
    | zero => simp
    | succ k ih => rw [Nat.succ_mul, ← Nat.add_assoc, htail _ (by omega), ih]
  refine ⟨batch, hPeriod, fun t ht => ?_⟩
  have hr : (t + shift) % period = (t - start) % period := by
    rw [show t + shift = (t - start) + (start + shift) by omega, hshift, Nat.add_mul_mod_self_right]
  have hrepr : t = (start + (t - start) % period) + ((t - start) / period) * period := by
    have h := Nat.mod_add_div (t - start) period
    rw [Nat.mul_comm period] at h
    omega
  change f t = f (start + (t + shift) % period)
  rw [hr]
  exact (congrArg f hrepr).trans (hm _ _ (Nat.le_add_right _ _))

/-- The word cycle gives a periodic batch extension in the original
update clock. It agrees from the first epoch of that cycle. -/
theorem divisionContinuation_batch_cycle_factored {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin 4656)) (batch : ℕ → List (Fin 9312)),
      0 < p ∧ cut + p ≤ Reference.wordModulus ∧
      Function.Periodic batch (10 * (orderOf σ * p)) ∧
      ∀ t, 10 * cut ≤ t → (divisionContinuationSample (s t) t).2 = batch t := by
  obtain ⟨cut, p, σ, _, hp, hlen, _, _, hbatch⟩ := divisionContinuation_epoch_cycle hpath
  obtain ⟨batch, hperiod, htail⟩ := divisionContinuation_batch_extension_of_epoch_repeat s
    (Nat.mul_pos (orderOf_pos σ) hp) hbatch
  exact ⟨cut, p, σ, batch, hp, hlen, hperiod, htail⟩

/-- A known repeat of the sampler word at epoch boundaries gives a
periodic batch stream from the earlier boundary, on the original clock. -/
theorem divisionContinuation_batch_cycle_of_word_return {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {cut p : ℕ} (hp : 0 < p) (hreturn : (s (10 * (cut + p))).sampler.state = (s (10 * cut)).sampler.state) :
    ∃ (σ : Equiv.Perm (Fin 4656)) (batch : ℕ → List (Fin 9312)),
      Function.Periodic batch (10 * (orderOf σ * p)) ∧
      ∀ t, 10 * cut ≤ t → (divisionContinuationSample (s t) t).2 = batch t := by
  obtain ⟨σ, hbatch⟩ := divisionContinuation_batch_repeat_of_word_return hpath hreturn
  obtain ⟨batch, hperiod, htail⟩ := divisionContinuation_batch_extension_of_epoch_repeat s
    (Nat.mul_pos (orderOf_pos σ) hp) hbatch
  exact ⟨σ, batch, hperiod, htail⟩

/-- The exact scheduled batch sequence of any seeded continuation agrees
eventually with a periodic sequence, with its original phase. -/
theorem divisionContinuation_batch_eventually_periodic {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) :
    ∃ (period : ℕ) (batch : ℕ → List (Fin 9312)),
      0 < period ∧ Function.Periodic batch period ∧
      (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch := by
  obtain ⟨cut, p, σ, batch, hp, _, hperiod, hbatch⟩ := divisionContinuation_batch_cycle_factored hpath
  exact ⟨10 * (orderOf σ * p), batch, Nat.mul_pos (by decide) (Nat.mul_pos (orderOf_pos σ) hp),
    hperiod, eventually_atTop.mpr ⟨10 * cut, hbatch⟩⟩

example (seed : UInt32) :=
  divisionContinuation_batch_eventually_periodic
    (fun t => (divisionAdamWContinuation_total (fun _ => (1 / 5 : ℝ)) t seed).choose_spec)

end Transformer.Rotate90.CapriMicro
