module

public import Transformer.Rotate90.CapriMicro.DivisionProjectedPhaseWindow
public import Transformer.Grokking.AdamW.PeriodicMomentInterval

/-!
# Comparing two actual scheduled minibatch windows

Source: `review/flat_spectrum.md`, *Checking two native minibatch windows*.
Each seed's training prefix supplies a common bound on the projected inputs.
Once two windows are known to belong to the periodic tail, the bound on
the older moment is enough to certify the strict phase comparison.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Reference Grokking.AdamW
open CapriMini (fullTraining batchSlots)

/-- A periodic batch stream on the original clock agrees from a
cutoff bounded by ten times the generator word space. -/
theorem divisionContinuation_batch_cycle_agrees_by_wordBound {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t)) :
    ∃ (p : ℕ) (batch : ℕ → List (Fin 9312)), 0 < p ∧ Function.Periodic batch p ∧
      ∀ t, 10 * wordModulus ≤ t → (divisionContinuationSample (s t) t).2 = batch t := by
  obtain ⟨cut, p, σ, batch, hp, hsize, hper, hbatch⟩ := divisionContinuation_batch_cycle_factored hpath
  refine ⟨10 * (orderOf σ * p), batch, Nat.mul_pos (by decide) (Nat.mul_pos (orderOf_pos σ) hp), hper, ?_⟩
  intro t ht
  exact hbatch t ((Nat.mul_le_mul_left _ (by omega : cut ≤ wordModulus)).trans ht)

private theorem batchMean_mem_Icc {g : Fin 9312 → ℝ} {lower upper : ℝ} {batch : List (Fin 9312)}
    (hsize : 0 < batch.length) (hrow : ∀ slot ∈ batch, g slot ∈ Icc lower upper) :
    divisionBatchMean g batch ∈ Icc lower upper := by
  have hsum : lower * batch.length ≤ (batch.map g).sum ∧ (batch.map g).sum ≤ upper * batch.length := by
    clear hsize
    induction batch with
    | nil => simp
    | cons slot rest ih =>
      obtain ⟨hl, hu⟩ := hrow slot (List.mem_cons_self ..)
      obtain ⟨hl', hu'⟩ := ih fun s hs => hrow s (List.mem_cons_of_mem slot hs)
      simp only [List.length_cons, List.map_cons, List.sum_cons, Nat.cast_succ, mul_add, mul_one]
      constructor <;> linarith only [hl, hu, hl', hu']
  have hn : 0 < (batch.length : ℝ) := by exact_mod_cast hsize
  exact ⟨(le_div_iff₀ hn).2 hsum.1, (div_le_iff₀ hn).2 hsum.2⟩

/-- Singleton bounds on a seed's training prefix enclose every projected
native batch mean, including the final short batch of each epoch. -/
theorem divisionNativeProjectedBatch_mem_Icc {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (w : Weights 8 16 4) (D : Weights 8 16 4 →L[ℝ] ℝ) {lower upper : ℝ}
    (hbound : ∀ i : Fin fullTraining.rows,
      divisionProjectedRowGradient w D ((state 0).table.get (i.castLE (by decide))) ∈ Icc lower upper)
    (t : ℕ) : divisionBatchMean (divisionProjectedRowGradient w D) (divisionContinuationSample (state t) t).2 ∈
      Icc lower upper := by
  let e := t / 10
  let j : Fin 10 := ⟨t % 10, Nat.mod_lt _ (by decide)⟩
  have ht : 10 * e + (j : ℕ) = t := by simpa only [e, j, Nat.add_comm] using Nat.mod_add_div t 10
  apply batchMean_mem_Icc
  · have hlength := division_scheduledEpochBatch_length e j.val j.isLt (s := state t)
      (sampler := (divisionContinuationSample (state t) t).1) (batch := (divisionContinuationSample (state t) t).2)
      (by rw [ht]; exact divisionContinuationSample_spec (state t) t)
    rw [hlength, divisionEpochSampleCount]
    have hj := j.isLt
    omega
  · rw [← ht, divisionContinuation_batch_eq_epoch hpath e j]
    intro slot h
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp h
    exact hbound i

/-- The projected first-moment sum over a window that starts at an actual
continuation update, with zero used only in the finite sum. -/
noncomputable def divisionNativeProjectedWindow (state : ℕ → DivisionAdamWState)
    (w : Weights 8 16 4) (D : Weights 8 16 4 →L[ℝ] ℝ) (start length : ℕ) : ℝ :=
  momentAt (9 / 10) (fun j => divisionBatchMean (divisionProjectedRowGradient w D)
    (divisionContinuationSample (state (start + j)) (start + j)).2) 0 length

/-- Two windows of the actual sampler suffice for a native descent step.
Their asymmetric margins account for the entire inherited first moment.
The proof needs agreement with the periodic tail on the windows, their
training-row interval, and the same strict normalized forward conditions. -/
theorem divisionReached_line_decreases_score_of_native_windows {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cutoff : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p)
    (hbatch : ∀ t, cutoff ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    {lower upper : ℝ}
    (hbound : ∀ i : Fin fullTraining.rows,
      divisionProjectedRowGradient w D ((reference 0).table.get (i.castLE (by decide))) ∈ Icc lower upper)
    {first second Lfirst Lsecond : ℕ} (hfirst : cutoff ≤ first) (hsecond : cutoff ≤ second)
    (hLfirst : 0 < Lfirst) (hLsecond : 0 < Lsecond)
    (hcmp : 2 * (divisionNativeProjectedWindow reference w D second Lsecond + (9 / 10 : ℝ) ^ Lsecond * upper) <
      divisionNativeProjectedWindow reference w D first Lfirst + (9 / 10 : ℝ) ^ Lfirst * lower) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let g (t : ℕ) := divisionBatchMean (divisionProjectedRowGradient w D) (batch t)
  have hg : Function.Periodic g p := hper.comp (divisionBatchMean (divisionProjectedRowGradient w D))
  have hinterval (t : ℕ) : g t ∈ Icc lower upper := by
    have ht : cutoff ≤ t + cutoff * p :=
      (Nat.le_mul_of_pos_right cutoff hp).trans (Nat.le_add_left _ _)
    rw [← hg.nat_mul cutoff t]
    have heq : divisionBatchMean (divisionProjectedRowGradient w D)
        (divisionContinuationSample (reference (t + cutoff * p)) (t + cutoff * p)).2 = g (t + cutoff * p) :=
      congrArg (divisionBatchMean (divisionProjectedRowGradient w D)) (hbatch (t + cutoff * p) ht)
    exact heq ▸ divisionNativeProjectedBatch_mem_Icc href w D hbound (t + cutoff * p)
  have hwindow (start length : ℕ) (hs : cutoff ≤ start) :
      momentAt (9 / 10) (fun j => g (start + j)) 0 length =
        divisionNativeProjectedWindow reference w D start length := by
    unfold divisionNativeProjectedWindow
    congr 1
    funext j
    exact congrArg (divisionBatchMean (divisionProjectedRowGradient w D)) (hbatch _ (by omega)).symm
  have ha := (periodicMoment_mem_Icc_of_selected_window (β := 9 / 10) hp
    (by norm_num) (by norm_num) hg hinterval first Lfirst).1
  have hb := (periodicMoment_mem_Icc_of_selected_window (β := 9 / 10) hp
    (by norm_num) (by norm_num) hg hinterval second Lsecond).2
  rw [hwindow _ _ hfirst] at ha
  rw [hwindow _ _ hsecond] at hb
  apply divisionReached_line_decreases_score_of_regular_decay_window href hp hper
    (eventually_atTop.mpr ⟨cutoff, hbatch⟩) hline (first + Lfirst - 1) (second + Lsecond - 1) hreg hscore
  rw [divisionProjectedPhaseMoment_eq_periodicMoment w D hp hper,
    divisionProjectedPhaseMoment_eq_periodicMoment w D hp hper,
    show first + Lfirst - 1 + 1 = first + Lfirst by omega,
    show second + Lsecond - 1 + 1 = second + Lsecond by omega]
  exact ((mul_le_mul_of_nonneg_left hb (by norm_num)).trans_lt hcmp).trans_le ha

example (w : Weights 8 16 4) (t : ℕ) :
    let state (j : ℕ) := (divisionAdamWContinuation_total (fun _ => 1) j 17).choose
    divisionBatchMean (divisionProjectedRowGradient w 0) (divisionContinuationSample (state t) t).2 ∈ Icc 0 0 :=
  divisionNativeProjectedBatch_mem_Icc
    (fun j => (divisionAdamWContinuation_total (fun _ => 1) j 17).choose_spec) w 0
    (fun _ => by simp [divisionProjectedRowGradient]) t

end Transformer.Rotate90.CapriMicro
