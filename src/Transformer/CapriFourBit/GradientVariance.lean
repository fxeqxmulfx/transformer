module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Linarith

/-!
# Which backward products contribute to the final gradient error?

Capri experiment README, “How much noise reaches the full gradient?”.
Fix the forward pass and a batch. The state stores all live derivatives
and parameter accumulators. At each cut the remaining exact reverse
operations followed by parameter readout give a linear map. Applying it
to the current state error measures the final error if rounding stops here.

For finite draws, group outcomes by the incoming state error. Conditional
centering says the mass-weighted sum of the new local error in each group
is zero. It does not require independent coordinates or independent layers.
The identities are homogeneous in the masses, so they apply to both counts
and normalized probabilities.
-/

@[expose] public section

namespace Transformer.CapriFourBit

open scoped RealInnerProductSpace

variable {State Parameters Sample : Type*}
  [AddCommGroup State] [Module ℝ State] [DecidableEq State]
  [NormedAddCommGroup Parameters] [InnerProductSpace ℝ Parameters]
  [Fintype Sample]

/-- Capri experiment README, “How much noise reaches the full gradient?”.
Conditional centering kills the cross term even when the sensitivity of
the preceding error depends on the incoming state. -/
theorem centered_error_inner_sum (mass : Sample → ℝ) (prior noise : Sample → State)
    (earlier : State → Parameters) (remaining : State →ₗ[ℝ] Parameters)
    (centered : ∀ value, ∑ sample with prior sample = value,
      mass sample • noise sample = 0) :
    ∑ sample, mass sample * ⟪earlier (prior sample), remaining (noise sample)⟫ = 0 := by
  have included : ∀ sample ∈ Finset.univ, prior sample ∈ Finset.univ.image prior :=
    fun sample membership => Finset.mem_image_of_mem prior membership
  rw [← Finset.sum_fiberwise_of_maps_to included]
  apply Finset.sum_eq_zero
  intro value membership
  have cancel := congrArg (fun error => ⟪earlier value, remaining error⟫) (centered value)
  simp only [map_sum, map_smul, inner_sum, real_inner_smul_right, map_zero,
    inner_zero_right] at cancel
  refine Eq.trans (Finset.sum_congr rfl ?_) cancel
  intro sample belongs
  rw [(Finset.mem_filter.mp belongs).2]

/-- New local error relative to the exact rule evaluated at the *actual*
incoming state. Subtracting the reference path cancels by linearity. -/
noncomputable def localError (step : ℕ → State →ₗ[ℝ] State)
    (difference : ℕ → Sample → State) (index : ℕ) (sample : Sample) : State :=
  difference (index + 1) sample - step index (difference index sample)

/-- Capri experiment README, “How much noise reaches the full gradient?”.
With a common starting derivative, expected squared full-gradient error
is the sum of the squared local errors after exact propagation to the
parameters. The maps at consecutive cuts compose with each exact step. -/
theorem gradient_error_squared_sum (mass : Sample → ℝ) (step : ℕ → State →ₗ[ℝ] State)
    (remaining : ℕ → State →ₗ[ℝ] Parameters) (difference : ℕ → Sample → State) (depth : ℕ)
    (start : ∀ sample, difference 0 sample = 0)
    (consistent : ∀ index < depth, ∀ value,
      remaining index value = remaining (index + 1) (step index value))
    (centered : ∀ index < depth, ∀ value,
      ∑ sample with difference index sample = value,
        mass sample • localError step difference index sample = 0) :
    ∑ sample, mass sample * ‖remaining depth (difference depth sample)‖ ^ 2 =
      ∑ index ∈ Finset.range depth, ∑ sample,
        mass sample * ‖remaining (index + 1) (localError step difference index sample)‖ ^ 2 := by
  induction depth with
  | zero => simp [start]
  | succ index previous =>
    have orthogonal := centered_error_inner_sum mass (difference index)
      (localError step difference index) (remaining index) (remaining (index + 1))
      (centered index (Nat.lt_succ_self index))
    have split (sample : Sample) :
        mass sample * ‖remaining (index + 1) (difference (index + 1) sample)‖ ^ 2 =
          mass sample * ‖remaining index (difference index sample)‖ ^ 2 +
          2 * (mass sample * ⟪remaining index (difference index sample),
            remaining (index + 1) (localError step difference index sample)⟫) +
          mass sample * ‖remaining (index + 1) (localError step difference index sample)‖ ^ 2 := by
      have identity : remaining (index + 1) (difference (index + 1) sample) =
          remaining index (difference index sample) +
            remaining (index + 1) (localError step difference index sample) := by
        rw [consistent index (Nat.lt_succ_self index), localError, map_sub, add_sub_cancel]
      rw [identity, norm_add_sq_real]
      ring
    simp_rw [split]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, orthogonal,
      mul_zero, add_zero, Finset.sum_range_succ,
      previous (fun earlier bound => consistent earlier (Nat.lt_succ_of_lt bound))
        (fun earlier bound => centered earlier (Nat.lt_succ_of_lt bound))]

/-- Capri experiment README, “How much noise reaches the full gradient?”.
An integer count of upper endpoints cannot have smaller variance than a
lottery between adjacent counts bracketing its mean. Use the lower count
as the pivot. The inequality also holds for every other natural pivot. -/
theorem count_variance_lower_bound (mass : Sample → ℝ) (count : Sample → ℕ)
    (mean : ℝ) (pivot : ℕ) (nonnegative : ∀ sample, 0 ≤ mass sample)
    (normalized : ∑ sample, mass sample = 1)
    (average : ∑ sample, mass sample * count sample = mean) :
    (mean - pivot) * (pivot + 1 - mean) ≤
      ∑ sample, mass sample * (count sample - mean) ^ 2 := by
  have gap (sample : Sample) :
      0 ≤ ((count sample : ℝ) - pivot) * (count sample - (pivot + 1 : ℝ)) := by
    rcases Nat.lt_or_ge pivot (count sample) with larger | smaller
    · have bound : (pivot : ℝ) + 1 ≤ count sample := by
        exact_mod_cast Nat.succ_le_of_lt larger
      exact mul_nonneg (sub_nonneg.mpr (by linarith)) (sub_nonneg.mpr bound)
    · have bound : (count sample : ℝ) ≤ pivot := by exact_mod_cast smaller
      exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr bound) (sub_nonpos.mpr (by linarith))
  have lower := Finset.sum_nonneg (s := Finset.univ)
    (fun sample membership => mul_nonneg (nonnegative sample) (gap sample))
  have identity (sample : Sample) :
      mass sample * (count sample - mean) ^ 2 =
        mass sample * (((count sample : ℝ) - pivot) * (count sample - (pivot + 1 : ℝ))) +
        (2 * pivot + 1 - 2 * mean) * (mass sample * count sample) +
        (mean ^ 2 - pivot * (pivot + 1)) * mass sample := by ring
  simp_rw [identity]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    normalized, average]
  linarith

-- A fair signed perturbation after a deterministic step.
example :
    ∑ sample : Bool, (1 / 2 : ℝ) * ⟪(3 : ℝ), if sample then (1 : ℝ) else -1⟫ = 0 := by
  apply centered_error_inner_sum (fun _ => 1 / 2) (fun _ => (3 : ℝ))
    (fun sample : Bool => if sample then (1 : ℝ) else -1) id LinearMap.id
  intro value
  by_cases equal : (3 : ℝ) = value <;> simp [equal]

example :
    let difference := fun index : ℕ => fun sample : Bool =>
      if index = 0 then (0 : ℝ) else if sample then 1 else -1
    let identity := fun _ : ℕ => (LinearMap.id : ℝ →ₗ[ℝ] ℝ)
    ∑ sample, (1 / 2 : ℝ) * ‖difference 1 sample‖ ^ 2 =
      ∑ index ∈ Finset.range 1, ∑ sample,
        (1 / 2 : ℝ) * ‖localError identity difference index sample‖ ^ 2 := by
  intro difference identity
  apply gradient_error_squared_sum (fun _ => 1 / 2) identity identity difference 1
  · intro sample
    simp [difference]
  · intro index bound value
    rfl
  · intro index bound value
    have first : index = 0 := by omega
    by_cases equal : (0 : ℝ) = value
    · subst value
      simp [first, difference, identity, localError]
    · simp [first, difference, identity, localError, equal]

-- Two adjacent counts attain the bound at a half-integer mean.
example : ((1 / 2 : ℝ) - (0 : ℕ)) * ((0 : ℕ) + 1 - (1 / 2 : ℝ)) ≤
    ∑ sample : Bool, (1 / 2 : ℝ) * ((if sample then 1 else 0 : ℕ) - (1 / 2 : ℝ)) ^ 2 := by
  apply count_variance_lower_bound (fun _ => 1 / 2) (fun sample : Bool => if sample then 1 else 0)
    (1 / 2) 0 <;> norm_num [Fintype.sum_bool]

end Transformer.CapriFourBit
