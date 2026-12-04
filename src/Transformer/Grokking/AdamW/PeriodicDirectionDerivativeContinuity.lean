module

public import Transformer.Grokking.AdamW.PeriodicDirectionDerivative

/-!
# Continuity of the derivative of a frozen adaptive direction

Source: `review/flat_spectrum.md`, *The cycle Jacobian at zero variance*.
The derivative of the squared moment is bounded by its square root
times a continuous estimate from the batch derivatives. This cancels
the square root in the denominator derivative.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter Finset
open scoped Topology

variable {E F : Type*} [NormedAddCommGroup E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The square-root denominator correction is continuous even when
the variance vanishes, if the numerator vanishes there and the
variance derivative carries a compensating square-root factor. -/
theorem continuousAt_adaptiveVarianceCorrection {m v L : E → ℝ} {V : E → F} {center : E}
    {epsilon : ℝ} (he : 0 < epsilon) (hm : ContinuousAt m center) (hv : ContinuousAt v center)
    (hV : ContinuousAt V center) (hL : ContinuousAt L center)
    (hL₀ : ∀ w, 0 ≤ L w) (hv₀ : 0 ≤ v center) (hm₀ : v center = 0 → m center = 0)
    (hbound : ∀ w, ‖V w‖ ≤ 2 * Real.sqrt (v w) * L w) :
    ContinuousAt (fun w => (m w / (2 * Real.sqrt (v w) * (Real.sqrt (v w) + epsilon) ^ 2)) • V w)
      center := by
  let denom (w : E) := 2 * Real.sqrt (v w) * (Real.sqrt (v w) + epsilon) ^ 2
  let correction (w : E) := (m w / denom w) • V w
  change ContinuousAt correction center
  have hdenom (w : E) (hw : 0 < v w) : 0 < denom w := by
    have hs := Real.sqrt_pos.mpr hw
    dsimp only [denom]
    positivity
  rcases hv₀.eq_or_lt with hzero | hpos
  · have hz : correction center = 0 := by simp [correction, denom, ← hzero]
    have ht := ((hm.abs.mul hL).div_const (epsilon ^ 2)).tendsto
    change Tendsto correction (𝓝 center) (𝓝 (correction center))
    rw [hz]
    refine squeeze_zero_norm (a := fun w => |m w| * L w / epsilon ^ 2) ?_ ?_
    · intro w
      by_cases hw : 0 < v w
      · let s := Real.sqrt (v w)
        have hs : 0 < s := Real.sqrt_pos.mpr hw
        have hD : 0 < denom w := hdenom w hw
        have hfloor : epsilon ^ 2 ≤ (s + epsilon) ^ 2 := by
          nlinarith only [hs.le, mul_nonneg hs.le he.le, sq_nonneg s]
        change ‖(m w / denom w) • V w‖ ≤ _
        calc
          _ = |m w| * ‖V w‖ / denom w := by
            rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos hD, div_mul_eq_mul_div]
          _ ≤ |m w| * (2 * s * L w) / denom w := div_le_div_of_nonneg_right
            (mul_le_mul_of_nonneg_left (hbound w) (abs_nonneg _)) hD.le
          _ = |m w| * L w / (s + epsilon) ^ 2 := by
            change |m w| * (2 * s * L w) / (2 * s * (s + epsilon) ^ 2) = _
            rw [show |m w| * (2 * s * L w) = (2 * s) * (|m w| * L w) by ring,
              mul_div_mul_left _ _ (mul_ne_zero (by norm_num) hs.ne')]
          _ ≤ _ := div_le_div_of_nonneg_left (mul_nonneg (abs_nonneg _) (hL₀ w)) (sq_pos_of_pos he) hfloor
      · simp only [correction, denom, Real.sqrt_eq_zero_of_nonpos (le_of_not_gt hw), mul_zero,
          zero_mul, div_zero, zero_smul, norm_zero]
        exact div_nonneg (mul_nonneg (abs_nonneg _) (hL₀ w)) (sq_nonneg _)
    · simpa only [Pi.mul_apply, hm₀ hzero.symm, abs_zero, zero_mul, zero_div] using ht
  · have hs := Real.continuous_sqrt.continuousAt.comp hv
    have hd : ContinuousAt denom center := (hs.const_mul 2).mul ((hs.add_const epsilon).pow 2)
    exact (hm.div hd (hdenom center hpos).ne').smul hV

variable [NormedSpace ℝ E]

private theorem norm_periodicVarianceDerivative_le {beta : ℝ} {p : ℕ} (hp : 0 < p)
    (hb : 0 < beta) (hb' : beta < 1) {g : ℕ → ℝ} (hperiod : Function.Periodic g p)
    (G : ℕ → E →L[ℝ] ℝ) (t : ℕ) :
    ‖∑ k ∈ range p, periodicMomentWeight beta p k • ((2 * g (t + k)) • G (t + k))‖ ≤
      2 * Real.sqrt (periodicMoment beta p (fun k => g k ^ 2) t) *
        (∑ k ∈ range p, Real.sqrt (periodicMomentWeight beta p k) * ‖G (t + k)‖) := by
  let v := periodicMoment beta p (fun k => g k ^ 2) t
  let b := periodicMomentWeight beta p
  rw [mul_sum]
  refine (norm_sum_le _ _).trans (sum_le_sum fun k hk => ?_)
  have hbₖ : 0 ≤ b k := (periodicMomentWeight_pos hp hb hb' k).le
  have hterm : b k * g (t + k) ^ 2 ≤ v := by
    dsimp only [v]
    rw [periodicMoment_eq_weighted_sum hp hb.le hb' (fun j => congrArg (fun x => x ^ 2) (hperiod j))]
    exact single_le_sum (f := fun j => b j * g (t + j) ^ 2)
      (fun j _ => mul_nonneg (periodicMomentWeight_pos hp hb hb' j).le (sq_nonneg _)) hk
  have hg : Real.sqrt (b k) * |g (t + k)| ≤ Real.sqrt v := by
    simpa only [Real.sqrt_mul hbₖ, Real.sqrt_sq_eq_abs] using Real.sqrt_le_sqrt hterm
  change ‖b k • ((2 * g (t + k)) • G (t + k))‖ ≤
    2 * Real.sqrt v * (Real.sqrt (b k) * ‖G (t + k)‖)
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hbₖ,
    abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  calc
    _ = (2 * (Real.sqrt (b k) * ‖G (t + k)‖)) * (Real.sqrt (b k) * |g (t + k)|) := by
      conv_lhs => rw [← Real.sq_sqrt hbₖ]
      ring
    _ ≤ (2 * (Real.sqrt (b k) * ‖G (t + k)‖)) * Real.sqrt v :=
      mul_le_mul_of_nonneg_left hg (by positivity)
    _ = _ := by ring

/-- For continuous gradients and gradient derivatives, the exact
periodic Jacobian formula is continuous, including the zero-variance
branch. -/
theorem continuousAt_periodicDirectionDerivative {b₁ b₂ epsilon : ℝ} {p : ℕ}
    {g : ℕ → E → ℝ} {G : ℕ → E → (E →L[ℝ] ℝ)} {center : E}
    (hp : 0 < p) (h₁ : 0 ≤ b₁ ∧ b₁ < 1) (h₂ : 0 < b₂ ∧ b₂ < 1) (he : 0 < epsilon)
    (hperiod : ∀ w, Function.Periodic (fun k => g k w) p)
    (hg : ∀ k, ContinuousAt (g k) center) (hG : ∀ k, ContinuousAt (G k) center) (phase : ℕ) :
    ContinuousAt (fun w => periodicDirectionDerivative b₁ b₂ epsilon p
      (fun k => g k w) (fun k => G k w) phase) center := by
  let t := phase + 1
  let m (w : E) := periodicMoment b₁ p (fun k => g k w) t
  let v (w : E) := periodicMoment b₂ p (fun k => g k w ^ 2) t
  let M (w : E) := ∑ k ∈ range p, periodicMomentWeight b₁ p k • G (t + k) w
  let V (w : E) := ∑ k ∈ range p, periodicMomentWeight b₂ p k • ((2 * g (t + k) w) • G (t + k) w)
  let L (w : E) := ∑ k ∈ range p, Real.sqrt (periodicMomentWeight b₂ p k) * ‖G (t + k) w‖
  have hm : ContinuousAt m center := by
    simp only [m, periodicMoment_eq_weighted_sum hp h₁.1 h₁.2 (hperiod _)]
    exact tendsto_finsetSum _ fun k _ => (hg (t + k)).const_mul _
  have hv : ContinuousAt v center := by
    have hpv (w : E) : Function.Periodic (fun k => g k w ^ 2) p :=
      fun j => congrArg (fun x => x ^ 2) (hperiod w j)
    simp only [v, periodicMoment_eq_weighted_sum hp h₂.1.le h₂.2 (hpv _)]
    exact tendsto_finsetSum _ fun k _ => ((hg (t + k)).pow 2).const_mul _
  have hM : ContinuousAt M center :=
    tendsto_finsetSum _ fun k _ => (hG (t + k)).tendsto.const_smul _
  have hV : ContinuousAt V center :=
    tendsto_finsetSum _ fun k _ =>
      (((hg (t + k)).const_mul 2).tendsto.smul (hG (t + k)).tendsto).const_smul _
  have hL : ContinuousAt L center :=
    tendsto_finsetSum _ fun k _ => (hG (t + k)).norm.const_mul _
  have hv₀ := periodicMoment_sq_nonneg (fun k => g k center) hp h₂.1.le h₂.2 t
  have hm₀ (hz : v center = 0) : m center = 0 := by
    have hz' := (periodicMoment_sq_eq_zero_iff hp h₂.1 h₂.2 (hperiod center) t).mp hz
    dsimp only [m]
    rw [periodicMoment_eq_weighted_sum hp h₁.1 h₁.2 (hperiod center)]
    exact sum_eq_zero fun k hk => by rw [hz' k (mem_range.mp hk), mul_zero]
  have ha := ((hv.sqrt.add_const epsilon).inv₀
    (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he).ne').fun_smul hM
  have hb := continuousAt_adaptiveVarianceCorrection he hm hv hV hL
    (fun w => sum_nonneg fun _ _ => by positivity) hv₀ hm₀
    (fun w => norm_periodicVarianceDerivative_le hp h₂.1 h₂.2 (hperiod w) (fun k => G k w) t)
  apply (ha.sub hb).congr
  apply Eventually.of_forall
  intro w
  by_cases hpos : 0 < v w
  · simp only [periodicDirectionDerivative, t, m, v, M, V, ite_eq_left hpos, Pi.sub_apply, Pi.inv_apply]
  · simp only [periodicDirectionDerivative, t, m, v, M, V, ite_eq_right hpos, Pi.sub_apply, Pi.inv_apply,
      Real.sqrt_eq_zero_of_nonpos (le_of_not_gt hpos), zero_add, mul_zero, zero_mul, div_zero, zero_smul, sub_zero]

example : ContinuousAt (fun w : ℝ => periodicDirectionDerivative (9 / 10) (98 / 100) 1 1
    (fun _ => w) (fun _ => ContinuousLinearMap.id ℝ ℝ) 0) 0 :=
  continuousAt_periodicDirectionDerivative (g := fun _ (w : ℝ) => w)
    (by decide) (by norm_num) (by norm_num) zero_lt_one (fun _ _ => rfl)
      (fun _ => continuousAt_id) (fun _ => continuousAt_const) 0

end Transformer.Grokking.AdamW
