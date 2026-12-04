module

public import Transformer.Grokking.AdamW.PeriodicDirection
public import Transformer.Grokking.AdamW.PeriodicNormalization
public import Transformer.Grokking.AdamW.SquareDirection

/-!
# Short histories for a frozen AdamW phase

Source: `review/flat_spectrum.md`, *A finite history for each selected phase*.
A window ending at the same phase has an exact missing-buffer term.
Its coefficient depends on the window length and memory parameter.
The native optimizer still carries its ordinary buffers.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

/-- Start of a window ending just after the requested phase.
Adding whole periods provides enough nonnegative history. -/
def periodicWindowStart (p phase length : ℕ) : ℕ :=
  phase + 1 + length * p - length

/-- The recent window ends at a copy of the requested buffer phase. -/
theorem periodicWindowStart_add_length {p : ℕ} (hp : 0 < p) (phase length : ℕ) :
    periodicWindowStart p phase length + length = phase + 1 + length * p :=
  Nat.sub_add_cancel ((Nat.le_mul_of_pos_right length hp).trans (Nat.le_add_left _ _))

/-- The discrepancy of the window moment is exactly the contribution
of the frozen buffer before the window began. -/
theorem periodicMoment_sub_window {beta : ℝ} {p : ℕ} {g : ℕ → ℝ}
    (hp : 0 < p) (hb : 0 ≤ beta) (hb' : beta < 1) (hperiod : Function.Periodic g p)
    (phase length : ℕ) :
    let start := periodicWindowStart p phase length
    periodicMoment beta p g (phase + 1) - momentAt beta (fun j => g (start + j)) 0 length =
      beta ^ length * periodicMoment beta p g start := by
  let start := periodicWindowStart p phase length
  have hshift : periodicMoment beta p g (start + length) = periodicMoment beta p g (phase + 1) := by
    rw [periodicWindowStart_add_length hp]
    exact (periodicMoment_periodic beta p g hp hb hb' hperiod).nat_mul length (phase + 1)
  change periodicMoment beta p g (phase + 1) - momentAt beta (fun j => g (start + j)) 0 length = _
  rw [← hshift]
  have hblock : periodicMoment beta p g (start + length) =
      momentAt beta (fun j => g (start + j)) (periodicMoment beta p g start) length :=
    moment_continue beta _ g start length
  rw [hblock, moment_initial_difference, sub_zero]

/-- If the inputs are uniformly bounded, a recent window gives an
error of at most one memory power times this bound. -/
theorem abs_periodicMoment_sub_window_le {beta B : ℝ} {p : ℕ} {g : ℕ → ℝ}
    (hp : 0 < p) (hb : 0 ≤ beta) (hb' : beta < 1) (hperiod : Function.Periodic g p)
    (hB : ∀ j, |g j| ≤ B) (phase length : ℕ) :
    let start := periodicWindowStart p phase length
    |periodicMoment beta p g (phase + 1) - momentAt beta (fun j => g (start + j)) 0 length| ≤
      beta ^ length * B := by
  dsimp only
  rw [periodicMoment_sub_window hp hb hb' hperiod, abs_mul, abs_of_nonneg (pow_nonneg hb _)]
  exact mul_le_mul_of_nonneg_left (abs_periodicMoment_le g hp hb hb' hB _) (pow_nonneg hb _)

/-- The normalized direction estimated from the two raw window moments. -/
noncomputable def periodicWindowDirection (b₁ b₂ epsilon : ℝ) (p : ℕ)
    (g : ℕ → ℝ) (phase length : ℕ) : ℝ :=
  let input (j : ℕ) := g (periodicWindowStart p phase length + j)
  firstMomentAt b₁ input length / (Real.sqrt (secondMomentAt b₂ input length) + epsilon)

/-- The first raw moment on a finite native window is bounded by
1.7 times the root of its second moment. -/
theorem abs_native_window_firstMoment_le (input : ℕ → ℝ) (length : ℕ) :
    |firstMomentAt (9 / 10) input length| ≤
      (17 / 10) * Real.sqrt (secondMomentAt (98 / 100) input length) := by
  let m := firstMomentAt (9 / 10) input length
  let v := secondMomentAt (98 / 100) input length
  have hv : 0 ≤ v := second_moment_nonneg _ _ _ (by norm_num) (by norm_num)
  have hs : m ^ 2 ≤ nativeHistorySquareBudget (9 / 10) (98 / 100) length * v :=
    native_initialized_history_square _ _ input (by norm_num) (by norm_num) (by norm_num) length
  have hbudget : nativeHistorySquareBudget (9 / 10) (98 / 100) length ≤ (17 / 10 : ℝ) ^ 2 := by
    unfold nativeHistorySquareBudget nativeMomentSquareScale
    norm_num
    have hn : 0 ≤ (81 / 98 : ℝ) ^ length := by positivity
    linarith only [hn]
  have hsq := hs.trans (mul_le_mul_of_nonneg_right hbudget hv)
  have hprod : (17 / 10 : ℝ) * Real.sqrt v ≥ 0 := by positivity
  have hright : ((17 / 10 : ℝ) * Real.sqrt v) ^ 2 = (17 / 10 : ℝ) ^ 2 * v := by
    rw [mul_pow, Real.sq_sqrt hv]
  change |m| ≤ (17 / 10 : ℝ) * Real.sqrt v
  nlinarith only [hsq, hright, hprod, abs_nonneg m, sq_abs m]

private theorem abs_window_native_direction_le (epsilon : ℝ) (he : 0 < epsilon)
    (input : ℕ → ℝ) (length : ℕ) :
    |firstMomentAt (9 / 10) input length / (Real.sqrt (secondMomentAt (98 / 100) input length) + epsilon)| ≤
      17 / 10 := by
  let m := firstMomentAt (9 / 10) input length
  let v := secondMomentAt (98 / 100) input length
  have hm : |m| ≤ (17 / 10 : ℝ) * Real.sqrt v := abs_native_window_firstMoment_le input length
  change |m / (Real.sqrt v + epsilon)| ≤ _
  have hD := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg v) he
  rw [abs_div, abs_of_pos hD]
  exact (div_le_iff₀ hD).mpr (by linarith only [hm, he])

/-- For the native memory parameters, the window error decays
geometrically with a variance square root and a single epsilon
factor. The period length enters only the window's alignment. -/
theorem abs_periodicDirection_sub_window_le {p : ℕ} {g : ℕ → ℝ} {B epsilon : ℝ}
    (hp : 0 < p) (hperiod : Function.Periodic g p) (he : 0 < epsilon)
    (hB : ∀ j, |g j| ≤ B) (phase length : ℕ) :
    |periodicDirection (9 / 10) (98 / 100) epsilon p g phase -
      periodicWindowDirection (9 / 10) (98 / 100) epsilon p g phase length| ≤
      B * ((9 / 10) ^ length + (17 / 10) * Real.sqrt ((98 / 100) ^ length)) / epsilon := by
  let start := periodicWindowStart p phase length
  let input (j : ℕ) := g (start + j)
  let m := periodicMoment (9 / 10) p g (phase + 1)
  let v := periodicMoment (98 / 100) p (fun j => g j ^ 2) (phase + 1)
  let m' := firstMomentAt (9 / 10) input length
  let v' := secondMomentAt (98 / 100) input length
  have hB₀ : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hsquare : ∀ j, |g j ^ 2| ≤ B ^ 2 := by
    intro j
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs (g j)]
    exact pow_le_pow_left₀ (abs_nonneg _) (hB j) _
  have hm : |m - m'| ≤ (9 / 10 : ℝ) ^ length * B :=
    abs_periodicMoment_sub_window_le hp (by norm_num) (by norm_num) hperiod hB phase length
  have hv : |v - v'| ≤ (98 / 100 : ℝ) ^ length * B ^ 2 :=
    abs_periodicMoment_sub_window_le hp (by norm_num) (by norm_num)
      (fun j => congrArg (fun x => x ^ 2) (hperiod j)) hsquare phase length
  have hv₀ : 0 ≤ v := periodicMoment_sq_nonneg _ hp (by norm_num) (by norm_num) _
  have hv'₀ : 0 ≤ v' := second_moment_nonneg _ _ _ (by norm_num) (by norm_num)
  change |m / (Real.sqrt v + epsilon) - m' / (Real.sqrt v' + epsilon)| ≤ _
  rw [abs_sub_comm]
  refine (abs_normalized_direction_sub_le_of_direction_bound he hv'₀ hv₀
    (abs_window_native_direction_le epsilon he input length)).trans ?_
  rw [abs_sub_comm m' m, abs_sub_comm v' v]
  have hroot := Real.sqrt_le_sqrt hv
  rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hB₀] at hroot
  apply div_le_div_of_nonneg_right _ he.le
  refine (add_le_add hm (mul_le_mul_of_nonneg_left hroot (by norm_num))).trans_eq ?_
  ring

example : periodicWindowStart 7 2 3 + 3 = 2 + 1 + 3 * 7 :=
  periodicWindowStart_add_length (by decide) 2 3

end Transformer.Grokking.AdamW
