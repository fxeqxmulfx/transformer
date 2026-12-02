module

public import Transformer.Rotate90.CapriMicro.DivisionEpochCompensation
public import Mathlib.Data.Fintype.Pigeonhole
public import Mathlib.Algebra.Ring.Periodic

/-!
# Eventual periodicity of the native Capri Micro batches

Source: `review/flat_spectrum.md`, *The periodic sampler and a necessary AdamW limit equation*.
The actual SplitMix64 word and the order of the training slots form a
finite state together with the position within an epoch. This gives an
eventual batch period without calculating its length.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter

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

private theorem shuffle_eq_of_fields {n : ℕ} {a b : Reference.Shuffle n}
    (hs : a.state = b.state) (ho : a.order = b.order) : a = b := by
  cases a
  cases b
  congr

private theorem cycle_of_finite_keys {K : Type*} [Finite K] (key : ℕ → K)
    (hnext : ∀ a b, key a = key b → key (a + 1) = key (b + 1)) :
    ∃ cut period : ℕ, 0 < period ∧ ∀ n, cut ≤ n → key (n + period) = key n := by
  obtain ⟨a, b, hne, h⟩ := Finite.exists_ne_map_eq_of_infinite key
  let cut := min a b
  let endIndex := max a b
  have hlt : cut < endIndex := by dsimp [cut, endIndex]; omega
  have hseed : key endIndex = key cut := by
    rcases le_total a b with hab | hba
    · simpa only [cut, endIndex, max_eq_right hab, min_eq_left hab] using h.symm
    · simpa only [cut, endIndex, max_eq_left hba, min_eq_right hba] using h
  have he (k : ℕ) : key (endIndex + k) = key (cut + k) := by
    induction k with
    | zero => simpa only [Nat.add_zero] using hseed
    | succ k ih => exact hnext _ _ ih
  refine ⟨cut, endIndex - cut, by omega, ?_⟩
  intro n hn
  have hd : n + (endIndex - cut) = endIndex + (n - cut) := by omega
  have hs : n = cut + (n - cut) := by omega
  rw [hd, he, ← hs]

/-- The exact scheduled batch sequence of any seeded continuation agrees
eventually with a periodic sequence. The period is obtained from the
retained sampler and the position in the ten-batch epoch. -/
theorem divisionContinuation_batch_eventually_periodic {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) :
    ∃ (period : ℕ) (batch : ℕ → List (Fin 9312)),
      0 < period ∧ Function.Periodic batch period ∧
      (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch := by
  have hword (t : ℕ) : (s (t + 1)).sampler.state < Reference.wordModulus := by
    induction t with
    | zero => rw [(divisionContinuation_sampler_table_succ hpath 0).1]; exact division_scheduled_word_lt _ _ (Or.inl rfl)
    | succ t ih => rw [(divisionContinuation_sampler_table_succ hpath (t + 1)).1]; exact division_scheduled_word_lt _ _ (Or.inr ih)
  have htable (t : ℕ) : (s t).table = (s 0).table := by
    induction t with
    | zero => rfl
    | succ t ih => exact (divisionContinuation_sampler_table_succ hpath t).2.trans ih
  let rows := CapriMini.fullTraining.rows
  let phase (t : ℕ) := (2000 + t) % 10
  let key (t : ℕ) : Fin Reference.wordModulus × (Fin rows → Fin rows) × Fin 10 :=
    (⟨(s (t + 1)).sampler.state, hword t⟩, (s (t + 1)).sampler.order.get,
      ⟨phase (t + 1), Nat.mod_lt _ (by decide)⟩)
  have hfields (a b : ℕ) (he : key a = key b) :
      (s (a + 1)).sampler = (s (b + 1)).sampler ∧ phase (a + 1) = phase (b + 1) := by
    have hw := congrArg (fun x => x.1.val) he
    have ho := congrArg (fun x => x.2.1) he
    have hp := congrArg (fun x => x.2.2.val) he
    refine ⟨shuffle_eq_of_fields hw ?_, hp⟩
    apply Vector.ext
    intro i hi
    exact congrFun ho (⟨i, hi⟩ : Fin rows)
  have hsample (a b : ℕ) (h : key a = key b) :
      divisionContinuationSample (s (a + 1)) (a + 1) =
        divisionContinuationSample (s (b + 1)) (b + 1) := by
    obtain ⟨hs, hp⟩ := hfields a b h
    have hsize : CapriMini.batchesPerEpoch CapriMini.fullTraining = 10 := by decide
    have hpos (t : ℕ) : 0 < 2000 + (t + 1) := by omega
    have he : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + (a + 1))
          (s (a + 1)).table (s (a + 1)).sampler =
        CapriMini.scheduledBatch CapriMini.fullTraining (2000 + (b + 1))
          (s (b + 1)).table (s (b + 1)).sampler := by
      simp only [CapriMini.scheduledBatch, hsize, hpos, true_and, hs, htable]
      change (do
        let next ← if phase (a + 1) = 0 then Reference.shuffle (s (b + 1)).sampler else some _
        return (next, CapriMini.batchSlots _ _ next (phase (a + 1)))) = _
      rw [hp]
    exact Option.some.inj ((divisionContinuationSample_spec (s (a + 1)) (a + 1)).symm.trans
      (he.trans (divisionContinuationSample_spec (s (b + 1)) (b + 1))))
  have hnext (a b : ℕ) (h : key a = key b) : key (a + 1) = key (b + 1) := by
    have hs := congrArg Prod.fst (hsample a b h)
    have hp := (hfields a b h).2
    have hp' : phase (a + 1 + 1) = phase (b + 1 + 1) := by
      have he (t : ℕ) : phase (t + 1) = (phase t + 1) % 10 := by
        unfold phase
        omega
      rw [he (a + 1), he (b + 1), hp]
    have hsam : (s (a + 1 + 1)).sampler = (s (b + 1 + 1)).sampler :=
      (divisionContinuation_sampler_table_succ hpath (a + 1)).1.trans (hs.trans (divisionContinuation_sampler_table_succ hpath (b + 1)).1.symm)
    exact Prod.ext (Fin.ext (congrArg Reference.Shuffle.state hsam))
      (Prod.ext (congrArg (fun sh : Reference.Shuffle rows => sh.order.get) hsam) (Fin.ext hp'))
  obtain ⟨cut, period, hp, hcyc⟩ := cycle_of_finite_keys key hnext
  let f (t : ℕ) := (divisionContinuationSample (s t) t).2
  have htail (t : ℕ) (ht : cut + 1 ≤ t) : f (t + period) = f t := by
    obtain ⟨n, rfl⟩ : ∃ n, t = n + 1 := ⟨t - 1, by omega⟩
    have he := congrArg Prod.snd (hsample (n + period) n (hcyc n (by omega)))
    simpa only [f, add_right_comm n period 1] using he
  let start := (cut + 1) * period
  have hstart : cut + 1 ≤ start := by
    exact Nat.le_mul_of_pos_right _ hp
  let g (t : ℕ) := f (t % period + start)
  have hPeriod : Function.Periodic g period := by
    intro n
    dsimp only [g]
    rw [Nat.add_mod_right]
  refine ⟨period, g, hp, hPeriod, eventually_atTop.mpr ⟨start, ?_⟩⟩
  intro t ht
  have hm (n k : ℕ) (hn : start ≤ n) : f (n + k * period) = f n := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Nat.succ_mul, ← Nat.add_assoc, htail _ (by omega), ih]
  have hrepr : t = (t % period + start) + ((t - start) / period) * period := by
    have he : start + (t - start) = t := by omega
    have hr : (t - start) % period = t % period := by
      conv_rhs => rw [← he, Nat.add_mod, Nat.mul_mod_left, zero_add, Nat.mod_mod]
    have hh := Nat.mod_add_div (t - start) period
    rw [hr, Nat.mul_comm] at hh
    omega
  exact (congrArg f hrepr).trans (hm _ _ (Nat.le_add_left _ _))

example (seed : UInt32) :=
  divisionContinuation_batch_eventually_periodic
    (fun t => (divisionAdamWContinuation_total (fun _ => (1 / 5 : ℝ)) t seed).choose_spec)

end Transformer.Rotate90.CapriMicro
