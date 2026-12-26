module

public import Transformer.CapriMilli.V3.StaysRun

/-!
# Training keeps the right answers: how far a number moves

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `wsd`, which Capri-Milli v3
shares.

An update moves a number by at most its rate times `decay |x| + size`, where `size` bounds the
corrected directions. For `β = (0.9, 0.98)` this is `1.7`, whatever the gradients are
(`native_original_direction_ceiling`). So, for any batches and with the sum of the rates between two
updates:

* a number grows by at most `size` times this sum (`abs_path_le_add`), so a number without decay is
  below a chosen bound until the rates have added up to enough (`abs_undecayed_le`);
* a number shrinks by at most `decay |x| + size` times it, for the `x` after the first of the two
  updates (`abs_path_sub_le`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.AdamW (historyDirection native_original_direction_ceiling)
open Grokking.Protocol.AdamConvergence

variable {ι : Type*} {rates : ℕ → ℝ} {decayOf : ι → ℝ} {beta1 beta2 eps decay size : ℝ}
  {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ} {coordinate : ι}

/-- **A number grows by at most `size` times the sum of the rates** between two updates. -/
theorem abs_path_le_add (run : IsMinibatchPath rates decayOf beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (decay_nonneg : 0 ≤ decayOf coordinate)
    (keep : ∀ update, rates update * decayOf coordinate ≤ 1)
    (directions_le : ∀ step, |historyDirection beta1 beta2 eps
      (seenGradient fields path coordinate) (step + 1)| ≤ size) {first later : ℕ}
    (after : first ≤ later) : |path later coordinate| ≤
      |path first coordinate| + size * ∑ past ∈ Finset.Ico first later, rates (past + 1) := by
  induction later, after using Nat.le_induction with
  | base => simp
  | succ later after previous =>
    rw [Finset.sum_Ico_succ_top after, run later coordinate, show path later coordinate -
      rates (later + 1) * (decayOf coordinate * path later coordinate + historyDirection beta1 beta2
        eps (seenGradient fields path coordinate) (later + 1)) =
      (1 - rates (later + 1) * decayOf coordinate) * path later coordinate - rates (later + 1) *
        historyDirection beta1 beta2 eps (seenGradient fields path coordinate) (later + 1) by ring]
    have rate_nonneg := rates_nonneg (later + 1)
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.2 (keep (later + 1))),
      abs_of_nonneg rate_nonneg]
    have pushed := mul_le_mul_of_nonneg_left (directions_le later) rate_nonneg
    have shrunk := mul_nonneg (mul_nonneg rate_nonneg decay_nonneg)
      (abs_nonneg (path later coordinate))
    linarith

/-- **A number loses at most `decay |x| + size` times the sum of the rates** between two updates,
with its size `|x|` after the first of them. -/
theorem abs_path_sub_le (run : IsMinibatchPath rates decayOf beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (decay_nonneg : 0 ≤ decayOf coordinate)
    (keep : ∀ update, rates update * decayOf coordinate ≤ 1)
    (directions_le : ∀ step, |historyDirection beta1 beta2 eps
      (seenGradient fields path coordinate) (step + 1)| ≤ size) {first later : ℕ}
    (after : first ≤ later) : |path first coordinate| - |path later coordinate| ≤
      (decayOf coordinate * |path first coordinate| + size) *
        ∑ past ∈ Finset.Ico first later, rates (past + 1) := by
  have size_nonneg : 0 ≤ size := (abs_nonneg _).trans (directions_le 0)
  induction later, after using Nat.le_induction with
  | base => simp
  | succ later after previous =>
    have moved := mul_le_mul_of_nonneg_left (directions_le later) (rates_nonneg (later + 1))
    have triangle := abs_sub_abs_le_abs_sub
      ((1 - rates (later + 1) * decayOf coordinate) * path later coordinate)
      (path (later + 1) coordinate)
    rw [show (1 - rates (later + 1) * decayOf coordinate) * path later coordinate -
      path (later + 1) coordinate = rates (later + 1) * historyDirection beta1 beta2 eps
        (seenGradient fields path coordinate) (later + 1) by rw [run later coordinate]; ring,
      abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.2 (keep (later + 1))),
      abs_of_nonneg (rates_nonneg (later + 1))] at triangle
    rw [Finset.sum_Ico_succ_top after]
    set total := ∑ past ∈ Finset.Ico first later, rates (past + 1)
    have total_nonneg : 0 ≤ total := Finset.sum_nonneg fun past _ => rates_nonneg (past + 1)
    set speed := decayOf coordinate * |path first coordinate| + size
    have speed_nonneg : 0 ≤ speed := by positivity
    have shrunk := mul_le_mul_of_nonneg_left (sub_le_comm.1 previous)
      (sub_nonneg.2 (keep (later + 1)))
    have small := mul_nonneg (mul_nonneg (rates_nonneg (later + 1)) decay_nonneg)
      (mul_nonneg speed_nonneg total_nonneg)
    simp only [speed] at shrunk small ⊢
    linarith

/-- **No number without decay leaves a chosen bound early**: it is at most what it can be at the
start plus `size · total`, while the rates have added up to at most `total`. -/
theorem abs_undecayed_le {decays : ι → Bool}
    (run : IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update)
    (directions_le : ∀ coordinate step, |historyDirection beta1 beta2 eps
      (seenGradient fields path coordinate) (step + 1)| ≤ size) {freeRadius total : ℝ}
    (start_le : ∀ coordinate, ¬ decays coordinate → |path 0 coordinate| ≤ freeRadius) {later : ℕ}
    (short : ∑ past ∈ Finset.range later, rates (past + 1) ≤ total) :
    ∀ past ≤ later, ∀ coordinate, ¬ decays coordinate →
      |path past coordinate| ≤ freeRadius + size * total := by
  intro past before coordinate undecayed
  have own : coordinateDecay decay decays coordinate = 0 := by simp [coordinateDecay, undecayed]
  refine (abs_path_le_add run rates_nonneg own.ge (fun update => by simp [own])
    (directions_le coordinate) (Nat.zero_le past)).trans (add_le_add (start_le _ undecayed)
      (mul_le_mul_of_nonneg_left ?_ ((abs_nonneg _).trans (directions_le coordinate 0))))
  rw [← Finset.range_eq_Ico]
  exact (Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono before)
    fun update _ _ => rates_nonneg (update + 1)).trans short

/-! The witnesses: two numbers from `(1, 1)`, of which the first has the decay `1/2`, with the rate
`1 / (10 t)` at update `t` and batches that ask for `1` and for `-1` in turn. -/

example := abs_path_le_add (coordinate := (0 : Fin 2)) (size := 17 / 10)
  (isMinibatchPath_scheduledAdamRun
  (fun step => 1 / (10 * (step : ℝ))) (coordinateDecay (1 / 2) fun index : Fin 2 => index = 0)
  (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun step point => point - fun _ => (-1) ^ step) 1)
  (fun _ => by positivity) (by norm_num [coordinateDecay]) (fun update => by
    rcases update.eq_zero_or_pos with rfl | positive
    · norm_num
    have : (1 : ℝ) ≤ update := by exact_mod_cast positive
    rw [div_mul_eq_mul_div, div_le_one (by positivity)]
    norm_num [coordinateDecay]
    linarith)
  (fun step => (native_original_direction_ceiling _ _ _ (by norm_num) (Nat.succ_pos step)).le)
  (Nat.zero_le 7)

example := abs_path_sub_le (coordinate := (0 : Fin 2)) (size := 17 / 10)
  (isMinibatchPath_scheduledAdamRun
  (fun step => 1 / (10 * (step : ℝ))) (coordinateDecay (1 / 2) fun index : Fin 2 => index = 0)
  (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun step point => point - fun _ => (-1) ^ step) 1)
  (fun _ => by positivity) (by norm_num [coordinateDecay]) (fun update => by
    rcases update.eq_zero_or_pos with rfl | positive
    · norm_num
    have : (1 : ℝ) ≤ update := by exact_mod_cast positive
    rw [div_mul_eq_mul_div, div_le_one (by positivity)]
    norm_num [coordinateDecay]
    linarith)
  (fun step => (native_original_direction_ceiling _ _ _ (by norm_num) (Nat.succ_pos step)).le)
  (Nat.zero_le 7)

example := abs_undecayed_le (size := 17 / 10) (isMinibatchPath_scheduledAdamRun
  (fun step => 1 / (10 * (step : ℝ))) (coordinateDecay (1 / 2) fun index : Fin 2 => index = 0)
  (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun step point => point - fun _ => (-1) ^ step) 1)
  (fun _ => by positivity)
  (fun _ step => (native_original_direction_ceiling _ _ _ (by norm_num) (Nat.succ_pos step)).le)
  (freeRadius := 1) (fun _ _ => by simp [scheduledAdamRun]) (later := 7) le_rfl

end Transformer.CapriMilli.V3
