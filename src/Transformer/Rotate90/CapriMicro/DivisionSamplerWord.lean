module

public import Transformer.Rotate90.CapriMicro.DivisionEpochCompensation

/-!
# The native AdamW sampler word

Source: `review/flat_spectrum.md`, *The generator word and the carried order*.
Every exact continuation advances its own sampler without changing the
split. After the first continuation batch the generator state is a
64-bit word.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

private theorem drawIndex_word_lt {b : ℕ} (hb : 0 < b) (fuel word : ℕ)
    (out : ℕ × Fin b) (h : Reference.drawIndex b hb fuel word = some out) :
    out.1 < Reference.wordModulus := by
  induction fuel generalizing word with
  | zero => simp [Reference.drawIndex] at h
  | succ fuel ih =>
    simp only [Reference.drawIndex] at h
    split at h
    · exact ih _ h
    · have he := congrArg Prod.fst (Option.some.inj h)
      dsimp only at he
      rw [← he]
      exact Nat.mod_lt _ (by decide)

private theorem shufflePrefix_word_lt {n : ℕ} (k : ℕ) (hk : k ≤ n)
    (s out : Reference.Shuffle n) (hs : 2 ≤ k ∨ s.state < Reference.wordModulus)
    (h : Reference.shufflePrefix k hk s = some out) : out.state < Reference.wordModulus := by
  induction k generalizing s with
  | zero =>
    have he : s = out := Option.some.inj h
    exact he ▸ hs.resolve_left (by omega)
  | succ k ih =>
    cases k with
    | zero =>
      have he : s = out := Option.some.inj h
      exact he ▸ hs.resolve_left (by omega)
    | succ k =>
      simp only [Reference.shufflePrefix] at h
      cases he : Reference.drawIndex (k + 2) (by omega) Reference.wordModulus s.state with
      | none => rw [he] at h; contradiction
      | some chosen =>
        rw [he] at h
        exact ih _ _ (Or.inr (drawIndex_word_lt (by omega) _ _ _ he)) h

/-- Each continuation advances the exact sampler and preserves its split. -/
theorem divisionContinuation_sampler_table_succ {seed : UInt32} {rate : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) (t : ℕ) :
    (s (t + 1)).sampler = (divisionContinuationSample (s t) t).1 ∧
      (s (t + 1)).table = (s t).table := by
  have he := Option.some.inj ((divisionAdamWContinuation_step hpath t).symm.trans
    (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ (divisionContinuationSample_spec (s t) t)))
  have ht := congrArg DivisionAdamWState.table he
  exact ⟨congrArg DivisionAdamWState.sampler he, ht⟩

private theorem division_scheduled_word_lt (t : ℕ) (s : DivisionAdamWState)
    (hs : t = 0 ∨ s.sampler.state < Reference.wordModulus) :
    (divisionContinuationSample s t).1.state < Reference.wordModulus := by
  have hb := divisionContinuationSample_spec s t
  have hsize : CapriMini.batchesPerEpoch CapriMini.fullTraining = 10 := by decide
  simp only [CapriMini.scheduledBatch, hsize] at hb
  split at hb
  next h =>
    cases he : Reference.shuffle s.sampler with
    | none => simp [he] at hb
    | some out =>
      rw [he] at hb
      change some (out, _) = some (divisionContinuationSample s t) at hb
      rw [← congrArg Prod.fst (Option.some.inj hb)]
      exact shufflePrefix_word_lt _ _ _ _ (Or.inl (by decide)) he
  next h =>
    change some (s.sampler, _) = some (divisionContinuationSample s t) at hb
    rw [← congrArg Prod.fst (Option.some.inj hb)]
    exact hs.resolve_left (by intro ht; subst t; exact h (by decide))

/-- After consuming at least one continuation batch, the sampler word
lies in the 64-bit word space. -/
theorem divisionContinuation_sampler_word_lt {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) (t : ℕ) :
    (s (t + 1)).sampler.state < Reference.wordModulus := by
  induction t with
  | zero =>
    rw [(divisionContinuation_sampler_table_succ hpath 0).1]
    exact division_scheduled_word_lt _ _ (Or.inl rfl)
  | succ t ih =>
    rw [(divisionContinuation_sampler_table_succ hpath (t + 1)).1]
    exact division_scheduled_word_lt _ _ (Or.inr ih)

example (seed : UInt32) :=
  divisionContinuation_sampler_word_lt
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec) 0

end Transformer.Rotate90.CapriMicro
