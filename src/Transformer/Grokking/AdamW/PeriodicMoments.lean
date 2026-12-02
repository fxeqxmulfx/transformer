module

public import Transformer.Grokking.AdamW.MomentLimits
public import Mathlib.Algebra.Ring.Periodic

/-!
# Exponential moments on a periodic input

Source: `review/flat_spectrum.md`, *The periodic sampler and a necessary AdamW limit equation*.
The exact steady moment is obtained by solving the scalar affine return
map across one period. An actual buffer approaches the corresponding
phase when its input approaches the periodic input.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter
open scoped Topology

/-- The initial moment that returns to itself after the input cycle,
computed from one cycle started with a zero moment. -/
noncomputable def periodicMoment (beta : ℝ) (period : ℕ) (input : ℕ → ℝ) : ℕ → ℝ :=
  momentAt beta input (momentAt beta input 0 period / (1 - beta ^ period))

/-- The initial moment exactly closes the affine return map after one period. -/
theorem periodicMoment_periodic (beta : ℝ) (period : ℕ) (input : ℕ → ℝ)
    (hp : 0 < period) (hb : 0 ≤ beta) (hβ : beta < 1) (hg : Function.Periodic input period) :
    Function.Periodic (periodicMoment beta period input) period := by
  let start := momentAt beta input 0 period / (1 - beta ^ period)
  have hd : 1 - beta ^ period ≠ 0 := (sub_pos.mpr (pow_lt_one₀ hb hβ hp.ne')).ne'
  have hid : momentAt beta input start period = start := by
    have H := moment_initial_difference beta input start 0 period
    have hstart : start * (1 - beta ^ period) = momentAt beta input 0 period :=
      div_mul_cancel₀ _ hd
    rw [sub_zero] at H
    linarith only [H, hstart]
  intro n
  change momentAt beta input start (n + period) = momentAt beta input start n
  rw [Nat.add_comm, moment_continue, hid]
  have hshift : (fun j => input (period + j)) = input :=
    funext fun j => by rw [Nat.add_comm, hg j]
  rw [hshift]

private theorem momentAt_sub (beta : ℝ) (g f : ℕ → ℝ) (s u : ℝ) (n : ℕ) :
    momentAt beta g s n - momentAt beta f u n =
      momentAt beta (fun k => g k - f k) (s - u) n := by
  induction n with
  | zero => simp only [momentAt]
  | succ n ih =>
    simp only [momentAt, ← ih]
    ring

/-- Any retained finite initial moment tracks the periodic reference
when the difference between the actual and reference inputs tends to zero. -/
theorem momentAt_sub_periodicMoment_tendsto (beta : ℝ) (period : ℕ) (g f : ℕ → ℝ) (s : ℝ)
    (hb : 0 ≤ beta) (hβ : beta < 1)
    (hg : Tendsto (fun n => g n - f n) atTop (𝓝 0)) :
    Tendsto (fun n => momentAt beta g s n - periodicMoment beta period f n) atTop (𝓝 0) := by
  simp only [periodicMoment, momentAt_sub]
  exact moment_tendsto_of_input_tendsto _ _ 0 _ hb hβ hg

/-- At a fixed residue in the period, the finite-history moment
converges to the steady moment of that residue. -/
theorem momentAt_tendsto_phase (beta : ℝ) (period : ℕ) (g f : ℕ → ℝ) (s : ℝ)
    (hp : 0 < period) (hb : 0 ≤ beta) (hβ : beta < 1) (hf : Function.Periodic f period)
    (hg : Tendsto (fun n => g n - f n) atTop (𝓝 0)) (r : ℕ) :
    Tendsto (fun n => momentAt beta g s (n * period + r)) atTop
      (𝓝 (periodicMoment beta period f r)) := by
  have he : Tendsto (fun n : ℕ => n * period + r) atTop atTop :=
    tendsto_atTop_mono (fun _ => Nat.le_add_right _ _) (tendsto_id.atTop_mul_const' hp)
  have hperiod := periodicMoment_periodic beta period f hp hb hβ hf
  have ht := (momentAt_sub_periodicMoment_tendsto beta period g f s hb hβ hg).comp he
  have hconst (n : ℕ) : periodicMoment beta period f (n * period + r) =
      periodicMoment beta period f r := by
    rw [Nat.add_comm]
    exact hperiod.nat_mul n r
  change Tendsto (fun n => momentAt beta g s (n * period + r) -
    periodicMoment beta period f (n * period + r)) atTop (𝓝 0) at ht
  simp only [hconst] at ht
  simpa only [zero_add, sub_add_cancel] using ht.add_const (periodicMoment beta period f r)

example (initial : ℝ) :
    Tendsto (fun n => momentAt (9 / 10) (fun _ => 1) initial (2 * n + 1)) atTop
      (𝓝 (periodicMoment (9 / 10) 2 (fun _ => 1) 1)) := by
  simpa only [Nat.mul_comm 2] using momentAt_tendsto_phase (9 / 10) 2
    (fun _ => 1) (fun _ => 1) initial (by decide) (by norm_num) (by norm_num)
    (fun _ => rfl) (by simpa only [sub_self] using (tendsto_const_nhds (x := (0 : ℝ)))) 1

end Transformer.Grokking.AdamW
