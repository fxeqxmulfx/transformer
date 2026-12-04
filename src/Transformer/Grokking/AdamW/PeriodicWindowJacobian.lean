module

public import Transformer.Grokking.AdamW.NormalizedDerivativeError
public import Transformer.Grokking.AdamW.PeriodicDirectionDerivative
public import Transformer.Grokking.AdamW.WeightedMomentDerivativeBounds

/-!
# A period-independent bound for the Jacobian of one AdamW phase

Source: `review/flat_spectrum.md`, *A finite-history bound for the cycle Jacobian*.
The memory errors in the two values and the two derivatives give a
geometric operator-norm bound for the normalized derivative. The
estimate includes coordinates with zero variance.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The Jacobian calculated from a finite native window. The gradient
values and derivatives are supplied at the same frozen weights. -/
noncomputable def periodicWindowDirectionDerivative (epsilon : ℝ) (p : ℕ) (g : ℕ → ℝ)
    (G : ℕ → E →L[ℝ] ℝ) (phase length : ℕ) : E →L[ℝ] ℝ :=
  let start := periodicWindowStart p phase length
  let input (k : ℕ) := g (start + k)
  normalizedMomentDerivative epsilon (firstMomentAt (9 / 10) input length)
    (Real.sqrt (secondMomentAt (98 / 100) input length))
    (windowMomentDerivative (9 / 10) G start length)
    (windowMomentDerivative (98 / 100) (fun k => (2 * g k) • G k) start length)

/-- An error bound for the native phase Jacobian in terms of a
gradient bound, a gradient derivative bound and the window length. -/
noncomputable def periodicWindowJacobianError (epsilon B L : ℝ) (length : ℕ) : ℝ :=
  epsilon⁻¹ * (9 / 10 : ℝ) ^ length * L + epsilon⁻¹ ^ 2 * B * L *
    ((9 / 10 : ℝ) ^ length + (17 / 10) * (98 / 100 : ℝ) ^ length +
      (1 + 3 * (17 / 10 : ℝ)) * Real.sqrt ((98 / 100 : ℝ) ^ length))

/-- A finite window controls the complete normalized Jacobian of a
phase, even when its exact or estimated variance is zero. -/
theorem norm_periodicDirectionDerivative_sub_window_le {p : ℕ} {g : ℕ → E → ℝ}
    {G : ℕ → E →L[ℝ] ℝ} {center : E} {epsilon B L : ℝ}
    (hp : 0 < p) (he : 0 < epsilon) (hperiod : ∀ w, Function.Periodic (fun k => g k w) p)
    (hg : ∀ k, HasFDerivAt (g k) (G k) center) (hB : ∀ k, |g k center| ≤ B)
    (hL : ∀ k, ‖G k‖ ≤ L) (phase length : ℕ) :
    ‖periodicDirectionDerivative (9 / 10) (98 / 100) epsilon p (fun k => g k center) G phase -
      periodicWindowDirectionDerivative epsilon p (fun k => g k center) G phase length‖ ≤
        periodicWindowJacobianError epsilon B L length := by
  let start := periodicWindowStart p phase length
  let input (k : ℕ) := g (start + k) center
  let squareDeriv (k : ℕ) := (2 * g k center) • G k
  let m := periodicMoment (9 / 10) p (fun k => g k center) (phase + 1)
  let v := periodicMoment (98 / 100) p (fun k => g k center ^ 2) (phase + 1)
  let M := periodicMomentDerivative (9 / 10) p G (phase + 1)
  let V := periodicMomentDerivative (98 / 100) p squareDeriv (phase + 1)
  let m' := firstMomentAt (9 / 10) input length
  let v' := secondMomentAt (98 / 100) input length
  let M' := windowMomentDerivative (9 / 10) G start length
  let V' := windowMomentDerivative (98 / 100) squareDeriv start length
  have hL₀ : 0 ≤ L := (norm_nonneg _).trans (hL 0)
  have hB₀ : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hsq : Function.Periodic (fun k => g k center ^ 2) p :=
    fun k => congrArg (fun x => x ^ 2) (hperiod center k)
  have hv' : 0 ≤ v' := second_moment_nonneg _ _ _ (by norm_num) (by norm_num)
  have hle : v' ≤ v := by
    apply sub_nonneg.mp
    have h := periodicMoment_sub_window hp (by norm_num : (0 : ℝ) ≤ 98 / 100)
      (by norm_num) hsq phase length
    change v - v' = _ at h
    rw [h]
    exact mul_nonneg (by positivity) (periodicMoment_sq_nonneg _ hp (by norm_num) (by norm_num) _)
  have hV : ‖V‖ ≤ 2 * Real.sqrt v * L := by
    simp only [v, periodicMoment_eq_weighted_sum hp (by norm_num : (0 : ℝ) ≤ 98 / 100) (by norm_num) hsq]
    exact norm_weightedVarianceDerivative_le (range p) (periodicMomentWeight (98 / 100) p)
      (fun k => g (phase + 1 + k) center) (fun k => G (phase + 1 + k)) hL₀
      (fun k _ => (periodicMomentWeight_pos hp (by norm_num) (by norm_num) k).le)
      (sum_periodicMomentWeight_eq_one hp (by norm_num) (by norm_num)).le (fun k _ => hL _)
  have hV' : ‖V'‖ ≤ 2 * Real.sqrt v' * L := by
    simp only [v', secondMomentAt, momentAt_eq_input_sum, mul_zero, zero_add, input]
    exact norm_weightedVarianceDerivative_le (range length)
      (fun k => (1 - (98 / 100 : ℝ)) * (98 / 100 : ℝ) ^ (length - 1 - k))
      (fun k => g (start + k) center) (fun k => G (start + k)) hL₀
      (fun k _ => mul_nonneg (by norm_num) (by positivity))
      (sum_windowMomentWeight_le_one (by norm_num) length) (fun k _ => hL _)
  have hM' : ‖M'‖ ≤ L := norm_windowMomentDerivative_le (by norm_num) (by norm_num) hL₀ G hL start length
  have hm' : |m'| ≤ (17 / 10 : ℝ) * Real.sqrt v' := abs_native_window_firstMoment_le input length
  have hderr := norm_normalizedMomentDerivative_sub_le (m := m) (M := M) he (Real.sqrt_nonneg v')
    (Real.sqrt_le_sqrt hle) hL₀ (by norm_num) hM' hV hV' hm'
  have hm : |m - m'| ≤ (9 / 10 : ℝ) ^ length * B :=
    abs_periodicMoment_sub_window_le hp (by norm_num) (by norm_num) (hperiod center) hB phase length
  have hsqB (k : ℕ) : |g k center ^ 2| ≤ B ^ 2 := by
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs (g k center)]
    exact pow_le_pow_left₀ (abs_nonneg _) (hB k) _
  have hv : |v - v'| ≤ (98 / 100 : ℝ) ^ length * B ^ 2 :=
    abs_periodicMoment_sub_window_le hp (by norm_num) (by norm_num) hsq hsqB phase length
  have hs : Real.sqrt v - Real.sqrt v' ≤ B * Real.sqrt ((98 / 100 : ℝ) ^ length) := by
    refine (le_abs_self _).trans ((abs_sqrt_sub_le_sqrt_abs (hv'.trans hle) hv').trans ?_)
    have h := Real.sqrt_le_sqrt hv
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hB₀, mul_comm] at h
    exact h
  have hdM : ‖M - M'‖ ≤ (9 / 10 : ℝ) ^ length * L :=
    norm_periodicMomentDerivative_sub_window_le hp (by norm_num) (by norm_num) hperiod hg hL phase length
  have hdV : ‖V - V'‖ ≤ (98 / 100 : ℝ) ^ length * (2 * B * L) :=
    norm_periodicVarianceDerivative_sub_window_le hp (by norm_num) (by norm_num) hperiod hg hB hL phase length
  have hD : periodicDirectionDerivative (9 / 10) (98 / 100) epsilon p (fun k => g k center) G phase =
      normalizedMomentDerivative epsilon m (Real.sqrt v) M V := by
    rw [normalizedMomentDerivative_eq_formula]
    by_cases hvpos : 0 < v
    · simp only [periodicDirectionDerivative, v, m, M, V, periodicMomentDerivative, squareDeriv, ite_eq_left hvpos]
    · have hz := Real.sqrt_eq_zero_of_nonpos (le_of_not_gt hvpos)
      simp only [periodicDirectionDerivative, v, m, M, periodicMomentDerivative, ite_eq_right hvpos,
        hz, zero_add, mul_zero, zero_mul, div_zero, zero_smul, sub_zero]
  rw [hD]
  refine hderr.trans ?_
  calc
    _ ≤ epsilon⁻¹ * ((9 / 10 : ℝ) ^ length * L) + epsilon⁻¹ ^ 2 *
        (((9 / 10 : ℝ) ^ length * B) * L + (17 / 10) * ((98 / 100 : ℝ) ^ length * (2 * B * L) / 2) +
          (1 + 3 * (17 / 10 : ℝ)) * L * (B * Real.sqrt ((98 / 100 : ℝ) ^ length))) := by gcongr
    _ = _ := by unfold periodicWindowJacobianError; ring

example (length : ℕ) :
    ‖periodicDirectionDerivative (9 / 10) (98 / 100) 1 1 (fun _ => 0)
        (fun _ => ContinuousLinearMap.id ℝ ℝ) 0 -
      periodicWindowDirectionDerivative 1 1 (fun _ => 0)
        (fun _ => ContinuousLinearMap.id ℝ ℝ) 0 length‖ ≤
      periodicWindowJacobianError 1 0 1 length :=
  norm_periodicDirectionDerivative_sub_window_le (g := fun _ (w : ℝ) => w)
    (center := (0 : ℝ)) (by decide) zero_lt_one (fun _ _ => rfl)
    (fun _ => hasFDerivAt_id 0) (fun _ => by norm_num)
    (fun _ => ContinuousLinearMap.norm_id_le) 0 length

end Transformer.Grokking.AdamW
