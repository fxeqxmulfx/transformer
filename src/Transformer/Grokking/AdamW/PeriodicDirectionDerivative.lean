module

public import Transformer.Grokking.AdamW.PeriodicDirection
public import Transformer.Grokking.AdamW.PeriodicMomentDerivative
public import Transformer.Grokking.AdamW.NormalizedDerivative
public import Transformer.Grokking.AdamW.PeriodicTracking

/-!
# Derivative of the frozen adaptive direction on a periodic input

Source: `review/flat_spectrum.md`, *Differentiating the native cycle target*.
At positive second moment, the denominator contributes a signed correction.
At zero second moment, all the gradients for that coordinate vanish at the
center, so only the derivative of the first moment remains.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Form the derivative from the phase gradient values and their
derivatives. The moment at `phase + 1` already includes this batch. -/
noncomputable def periodicDirectionDerivative (b₁ b₂ epsilon : ℝ) (p : ℕ)
    (g : ℕ → ℝ) (G : ℕ → E →L[ℝ] ℝ) (phase : ℕ) : E →L[ℝ] ℝ :=
  let t := phase + 1
  let m := periodicMoment b₁ p g t
  let v := periodicMoment b₂ p (fun k => g k ^ 2) t
  let M := ∑ k ∈ range p, periodicMomentWeight b₁ p k • G (t + k)
  let V := ∑ k ∈ range p, periodicMomentWeight b₂ p k • ((2 * g (t + k)) • G (t + k))
  if 0 < v then
    (Real.sqrt v + epsilon)⁻¹ • M - (m / (2 * Real.sqrt v * (Real.sqrt v + epsilon) ^ 2)) • V
  else epsilon⁻¹ • M

/-- The derivative expression holds on the exact periodic moment
return map, including coordinates with zero second moment. -/
theorem hasFDerivAt_periodicDirection {b₁ b₂ epsilon : ℝ} {p : ℕ}
    {g : ℕ → E → ℝ} {G : ℕ → E →L[ℝ] ℝ} {center : E}
    (hp : 0 < p) (h₁ : 0 ≤ b₁ ∧ b₁ < 1) (h₂ : 0 < b₂ ∧ b₂ < 1) (he : 0 < epsilon)
    (hperiod : ∀ w, Function.Periodic (fun k => g k w) p)
    (hg : ∀ k, HasFDerivAt (g k) (G k) center) (phase : ℕ) :
    HasFDerivAt (fun w => periodicDirection b₁ b₂ epsilon p (fun k => g k w) phase)
      (periodicDirectionDerivative b₁ b₂ epsilon p (fun k => g k center) G phase) center := by
  let t := phase + 1
  let m (w : E) := periodicMoment b₁ p (fun k => g k w) t
  let v (w : E) := periodicMoment b₂ p (fun k => g k w ^ 2) t
  have hm := hasFDerivAt_periodicMoment hp h₁.1 h₁.2 hperiod hg t
  have hsq (k : ℕ) : HasFDerivAt (fun w => g k w ^ 2) ((2 * g k center) • G k) center := by
    rw [show (fun w => g k w ^ 2) = fun w => g k w * g k w by funext w; rw [pow_two]]
    rw [two_mul, add_smul]
    exact (hg k).fun_mul (hg k)
  have hv := hasFDerivAt_periodicMoment hp h₂.1.le h₂.2
    (fun w k => congrArg (fun x => x ^ 2) (hperiod w k)) hsq t
  by_cases hpos : 0 < v center
  · simpa only [periodicDirectionDerivative, ite_eq_left hpos, periodicDirection, t, m, v] using
      hasFDerivAt_normalized_of_variance_pos he hpos hm hv
  · have hv₀ : v center = 0 := le_antisymm (le_of_not_gt hpos)
      (periodicMoment_sq_nonneg (fun k => g k center) hp h₂.1.le h₂.2 t)
    have hzero := (periodicMoment_sq_eq_zero_iff hp h₂.1 h₂.2 (hperiod center) t).mp hv₀
    have hm₀ : m center = 0 := by
      dsimp only [m]
      rw [periodicMoment_eq_weighted_sum hp h₁.1 h₁.2 (hperiod center)]
      exact sum_eq_zero fun k hk => by rw [hzero k (mem_range.mp hk), mul_zero]
    simpa only [periodicDirectionDerivative, ite_eq_right hpos, periodicDirection, t, m, v] using
      hasFDerivAt_normalized_of_moments_zero he hm₀ hv₀ hm hv.continuousAt

example :
    HasFDerivAt (fun w : ℝ => periodicDirection (9 / 10) (98 / 100) 1 1 (fun _ => w) 0)
      (periodicDirectionDerivative (9 / 10) (98 / 100) 1 1 (fun _ => 0)
        (fun _ => ContinuousLinearMap.id ℝ ℝ) 0) 0 :=
  hasFDerivAt_periodicDirection (by decide) (by norm_num) (by norm_num) zero_lt_one
    (fun _ _ => rfl) (fun _ => hasFDerivAt_id 0) 0

end Transformer.Grokking.AdamW
