module

public import Transformer.Grokking.AdamW.PeriodicDirection

/-!
# Periodic AdamW at small gradient scale

Source: `review/flat_spectrum.md`, *A rescaled pair of selected AdamW phases*.
With positive optimizer epsilon, the leading term of the periodic direction
is the first moment divided by epsilon. The second moment enters through a
term that tends to zero in the denominator.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter
open scoped Topology

private theorem momentAt_scale (beta c : ℝ) (g : ℕ → ℝ) (m : ℝ) (n : ℕ) :
    momentAt beta (fun t => c * g t) (c * m) n = c * momentAt beta g m n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [momentAt, ih, momentAt]
    ring

/-- The frozen periodic moment is linear under uniform input scaling. -/
theorem periodicMoment_scale (beta c : ℝ) (p : ℕ) (g : ℕ → ℝ) (n : ℕ) :
    periodicMoment beta p (fun t => c * g t) n = c * periodicMoment beta p g n := by
  unfold periodicMoment
  have hstart : momentAt beta (fun t => c * g t) 0 p = c * momentAt beta g 0 p := by
    simpa only [mul_zero] using momentAt_scale beta c g 0 p
  rw [hstart, mul_div_assoc, momentAt_scale]

private theorem tendsto_momentAt {X : Type*} {l : Filter X} (beta : ℝ) {g : X → ℕ → ℝ} {G : ℕ → ℝ}
    (hg : ∀ t, Tendsto (fun x => g x t) l (𝓝 (G t))) {m : X → ℝ} {M : ℝ}
    (hm : Tendsto m l (𝓝 M)) (n : ℕ) :
    Tendsto (fun x => momentAt beta (g x) (m x) n) l (𝓝 (momentAt beta G M n)) := by
  induction n with
  | zero => exact hm
  | succ n ih => exact (ih.const_mul beta).add ((hg n).const_mul (1 - beta))

/-- Pointwise gradient limits commute with the frozen finite-period moment. -/
theorem tendsto_periodicMoment {X : Type*} {l : Filter X} (beta : ℝ) (p n : ℕ)
    {g : X → ℕ → ℝ} {G : ℕ → ℝ} (hg : ∀ t, Tendsto (fun x => g x t) l (𝓝 (G t))) :
    Tendsto (fun x => periodicMoment beta p (g x) n) l (𝓝 (periodicMoment beta p G n)) :=
  tendsto_momentAt beta hg ((tendsto_momentAt beta hg tendsto_const_nhds p).div_const _) n

/-- If every normalized gradient tends to a finite value as the common
scale tends to zero, the normalized AdamW direction tends to the limiting
first moment divided by the unchanged positive optimizer epsilon. -/
theorem tendsto_periodicDirection_div_scale {X : Type*} {l : Filter X}
    (b₁ b₂ epsilon : ℝ) (he : 0 < epsilon) (p phase : ℕ) {c : X → ℝ}
    (hc : Tendsto c l (𝓝 0)) (hc' : ∀ᶠ x in l, c x ≠ 0)
    {g : X → ℕ → ℝ} {G : ℕ → ℝ} (hg : ∀ t, Tendsto (fun x => g x t / c x) l (𝓝 (G t))) :
    Tendsto (fun x => periodicDirection b₁ b₂ epsilon p (g x) phase / c x) l
      (𝓝 (periodicMoment b₁ p G (phase + 1) / epsilon)) := by
  let normalized (x : X) (t : ℕ) := g x t / c x
  have heq : ∀ᶠ x in l, g x = fun t => c x * normalized x t := by
    filter_upwards [hc'] with x hx
    funext t
    dsimp only [normalized]
    field_simp
  have hraw (t : ℕ) : Tendsto (fun x => g x t) l (𝓝 0) := by
    simpa only [zero_mul] using (hc.mul (hg t)).congr'
      (heq.mono fun x hx => (congrFun hx t).symm)
  have hzero : periodicMoment b₂ p (fun _ => (0 : ℝ)) (phase + 1) = 0 := by
    simpa only [zero_mul] using periodicMoment_scale b₂ 0 p G (phase + 1)
  have hv := tendsto_periodicMoment b₂ p (phase + 1) (fun t => (hraw t).pow 2)
  simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), hzero] at hv
  have hden := hv.sqrt.add_const epsilon
  simp only [Real.sqrt_zero, zero_add] at hden
  have hm := tendsto_periodicMoment b₁ p (phase + 1) hg
  apply (hm.div hden he.ne').congr'
  filter_upwards [hc', heq] with x hx hx'
  unfold periodicDirection
  change periodicMoment b₁ p (normalized x) (phase + 1) /
      (Real.sqrt (periodicMoment b₂ p (fun t => (g x t) ^ 2) (phase + 1)) + epsilon) = _
  rw [show periodicMoment b₁ p (g x) (phase + 1) = c x *
      periodicMoment b₁ p (normalized x) (phase + 1) by rw [hx', periodicMoment_scale]]
  have hd : Real.sqrt (periodicMoment b₂ p (fun t => (g x t) ^ 2) (phase + 1)) + epsilon ≠ 0 :=
    (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he).ne'
  field_simp

example (p phase : ℕ) :
    Tendsto (fun x : ℝ => periodicDirection (9 / 10) (98 / 100) 1 p (fun _ => x) phase / x)
      (𝓝[>] (0 : ℝ)) (𝓝 (periodicMoment (9 / 10) p (fun _ => 1) (phase + 1) / 1)) := by
  have hx : ∀ᶠ x : ℝ in 𝓝[>] (0 : ℝ), 0 < x := self_mem_nhdsWithin
  have hc : Tendsto (fun x : ℝ => x) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    continuous_id.continuousAt.continuousWithinAt
  apply tendsto_periodicDirection_div_scale _ _ _ one_pos _ _ hc (hx.mono fun _ h => h.ne')
  intro t
  exact tendsto_const_nhds.congr' (hx.mono fun _ h => (div_self h.ne').symm)

end Transformer.Grokking.AdamW
