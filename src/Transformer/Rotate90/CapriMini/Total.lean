module

public import Transformer.Rotate90.CapriMini.Training
public import Mathlib.Data.Nat.ModEq

/-!
# Totality of capri-mini's seeded optimizer trajectory

The reference SplitMix64 sampler in `experiments/rotate90_analytic/src/data.rs`
rejects words below the index threshold. In the Lean sampler the fuel is
one complete period. The additive state reaches a state whose mixed word
exceeds every threshold used by training, so no draw exhausts the fuel.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Reference
open Transformer.Grokking.FlatSpectrum.TablePart.E6 (mix)

private theorem stateAfter_succ (s n : ℕ) :
    stateAfter (stateAfter s 1) n = stateAfter s (n + 1) := by
  unfold stateAfter
  rw [Nat.mod_add_mod, Nat.add_mul]
  congr 1
  ac_rfl

private theorem reachesOne (s : ℕ) :
    ∃ n < wordModulus, stateAfter s (n + 1) = 1 := by
  let s₁ := stateAfter s 1
  let d := wordModulus + 1 - s₁
  let inv := 0xF1DE83E19937733D
  let stride := 0x9E3779B97F4A7C15
  let n := (d * inv) % wordModulus
  have hs₁ : s₁ < wordModulus := Nat.mod_lt _ (by decide)
  have hsum : s₁ + d = wordModulus + 1 := by
    dsimp only [d]
    omega
  have hinv : inv * stride ≡ 1 [MOD wordModulus] := by decide
  have hmod : n * stride ≡ d [MOD wordModulus] := by
    have h := (Nat.mod_modEq (d * inv) wordModulus).mul_right stride
    exact h.trans (by simpa [Nat.mul_assoc] using hinv.mul_left d)
  refine ⟨n, Nat.mod_lt _ (by decide), ?_⟩
  rw [← stateAfter_succ]
  change (s₁ + n * stride) % wordModulus = 1
  rw [show (s₁ + n * stride) % wordModulus = (s₁ + d) % wordModulus from hmod.add_left s₁,
    hsum]
  decide

private theorem drawIndex_some_of_accepts {bound : ℕ} (hb : 0 < bound)
    (fuel s n : ℕ) (hn : n < fuel)
    (ha : wordModulus % bound ≤ mix (stateAfter s (n + 1))) :
    ∃ result, drawIndex bound hb fuel s = some result := by
  induction fuel generalizing s n with
  | zero => omega
  | succ fuel ih =>
      by_cases hReject : mix (stateAfter s 1) < wordModulus % bound
      · simp only [drawIndex, ite_eq_left hReject]
        cases n with
        | zero =>
            change wordModulus % bound ≤ mix (stateAfter s 1) at ha
            exact False.elim ((not_lt_of_ge ha) hReject)
        | succ n =>
            apply ih (stateAfter s 1) n (by omega)
            rw [stateAfter_succ]
            exact ha
      · simp [drawIndex, hReject]

/-- Every source index draw with a bound used by the division protocol returns. -/
private theorem drawIndex_total {bound : ℕ} (hb : 0 < bound) (hbound : bound ≤ 9312) (s : ℕ) :
    ∃ result, drawIndex bound hb wordModulus s = some result := by
  obtain ⟨n, hn, hone⟩ := reachesOne s
  apply drawIndex_some_of_accepts hb _ s n hn
  rw [hone]
  exact (Nat.mod_lt _ hb).le.trans (hbound.trans (by decide))

private theorem shufflePrefix_total {n : ℕ} (size : ℕ) (h : size ≤ n)
    (hsize : size ≤ 9312) (s : Shuffle n) :
    ∃ next, shufflePrefix size h s = some next := by
  induction size using Nat.strong_induction_on generalizing s with
  | ind size ih =>
      match size with
      | 0 => exact ⟨s, rfl⟩
      | 1 => exact ⟨s, rfl⟩
      | k + 2 =>
          obtain ⟨⟨next, j⟩, hj⟩ := drawIndex_total (bound := k + 2) (by omega) hsize s.state
          simpa [shufflePrefix, hj] using
            ih (k + 1) (by omega) (by omega) (by omega)
              ⟨next, s.order.swap (k + 1) j.val (by omega)
                (lt_of_lt_of_le j.isLt h)⟩

/-- Every shuffle of a division table or a prefix of one terminates. -/
theorem shuffle_total {n : ℕ} (h : n ≤ 9312) (s : Shuffle n) :
    ∃ next, shuffle s = some next :=
  shufflePrefix_total n (Nat.le_refl n) h s

example (seed : ℕ) := shuffle_total (n := 1) (by decide) ⟨seed, Vector.ofFn id⟩

/-- The schedule always returns its next batch and sampler. The only
potential failure is the epoch shuffle, which terminates by `shuffle_total`. -/
theorem scheduledBatch_total (size : TrainingSize) (completed : ℕ)
    (table : Vector (Fin 9312) 9312) (sampler : Shuffle size.rows) :
    ∃ batch, scheduledBatch size completed table sampler = some batch := by
  obtain ⟨next, hnext⟩ := shuffle_total (size.fits.trans (by decide)) sampler
  by_cases h : 0 < completed ∧ completed % batchesPerEpoch size = 0
  all_goals simp [scheduledBatch, h, hnext]

example (table : Vector (Fin 9312) 9312) (sampler : Shuffle fullTraining.rows) :=
  scheduledBatch_total fullTraining 2000 table sampler

private theorem initial_total (cfg : RunConfig) : ∃ s, initial cfg = some s := by
  obtain ⟨split, hs⟩ := shuffle_total (n := 9312) (by decide)
    ⟨cfg.splitSeed.toNat ^^^ 0x73706C6974730002, Vector.ofFn id⟩
  obtain ⟨sampler, hb⟩ := shuffle_total
    (cfg.trainingSize.fits.trans (by decide))
    ⟨cfg.trainingSeed.toNat ^^^ 0x6261746368657303, Vector.ofFn id⟩
  simp [initial, splitOrder, firstShuffle, hs, hb]

private theorem step_total {cfg : RunConfig} (completed : ℕ) (s : RunState cfg) :
    ∃ first, step completed s = some first := by
  obtain ⟨batch, hbatch⟩ := scheduledBatch_total cfg.trainingSize completed s.table s.sampler
  simp [step, nextBatch, hbatch]

/-- The seeded split and all epoch shuffles terminate on every trajectory
of the stated capri-mini modular division protocol. -/
theorem run_total (cfg : RunConfig) (completed : ℕ) :
    ∃ s, run cfg completed = some s := by
  induction completed with
  | zero => exact initial_total cfg
  | succ t ih =>
      obtain ⟨s, hs⟩ := ih
      simpa only [run, hs, Option.bind_some] using step_total t s

end Transformer.Rotate90.CapriMini
