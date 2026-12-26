module

public import Transformer.TwoBases.SelfFound.AdamRises

/-!
# Any number of updates of AdamW without a rise, at small enough rates

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the update.

At the rate `0` a run stands still, and its moments are means of gradients at the start. A run with
a small rate is close to that for any fixed number of updates.

* `continuous_path`: a run of AdamW depends continuously on its rate, step by step.
* `eventually_fresh`: let the gradients of the batches be continuous. If the moments of the run that
  stands still are fresh, with something to spare, for the updates before `last`, then all these
  updates meet the hypotheses of `adam_run_stays_right` at every small enough rate.

`AdamLongRun` has the runs on all questions, and one of them with right answers.

**What this does not say**: that one rate does for all numbers of updates, or how small it has to
be.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- A moment depends continuously on the numbers that it has seen. -/
lemma continuous_momentAt {beta : ℝ} {input : ℝ → ℕ → ℝ} {step : ℕ}
    (seen : ∀ past < step, Continuous fun rate => input rate past) :
    Continuous fun rate => momentAt beta (input rate) 0 step := by
  induction step with
  | zero => exact continuous_const
  | succ step previous =>
    exact ((previous fun past before => seen past (Nat.lt_succ_of_lt before)).const_mul beta).add
      ((seen step step.lt_succ_self).const_mul (1 - beta))

variable {k l : Type*} {decay wear beta1 beta2 eps : ℝ}
  {fields : ℕ → (Part k l → ℝ) → Part k l → ℝ} {path : ℝ → ℕ → Part k l → ℝ}

section Continuous

variable (smooth : ∀ time, Continuous (fields time)) {step : ℕ}
  (before : ∀ past ≤ step, Continuous fun rate => path rate past)

include smooth before in
lemma continuous_seenGradient (part : Part k l) : ∀ past < step + 1,
    Continuous fun rate => seenGradient fields (path rate) part past := fun past early =>
  (continuous_apply part).comp ((smooth (past + 1)).comp (before past (Nat.le_of_lt_succ early)))

include smooth before in
lemma continuous_adamSpread (part : Part k l) :
    Continuous fun rate => adamSpread beta2 eps fields (path rate) step part :=
  ((continuous_momentAt fun past early =>
    (continuous_seenGradient smooth before part past early).pow 2).div_const _).sqrt.add_const _

include smooth before in
lemma continuous_adamDirection (eps_pos : 0 < eps) (part : Part k l) :
    Continuous fun rate => adamDirection wear beta1 beta2 eps fields (path rate) step part :=
  (((continuous_apply part).comp (before step le_rfl)).const_mul wear).add
    (((continuous_momentAt (continuous_seenGradient smooth before part)).div_const _).div
      (continuous_adamSpread smooth before part) fun rate =>
        (adamSpread_pos eps_pos fields (path rate) step part).ne')

end Continuous

/-- **A run of AdamW depends continuously on its rate**, step by step. -/
lemma continuous_path (eps_pos : 0 < eps) (smooth : ∀ time, Continuous (fields time))
    (updates : ∀ rate, IsMinibatchPath (fun _ => rate) (fun _ => wear) beta1 beta2 eps fields
      (path rate)) {start : Part k l → ℝ} (starts : ∀ rate, path rate 0 = start) (step : ℕ) :
    Continuous fun rate => path rate step := by
  induction step using Nat.strong_induction_on with
  | _ step previous =>
    cases step with
    | zero => simpa only [starts] using continuous_const
    | succ step =>
      refine continuous_pi fun part => ?_
      have same (rate : ℝ) : path rate (step + 1) part = path rate step part -
          rate * adamDirection wear beta1 beta2 eps fields (path rate) step part :=
        updates rate step part
      simp only [same]
      exact ((continuous_apply part).comp (previous step step.lt_succ_self)).sub (continuous_id.mul
        (continuous_adamDirection smooth (fun past early => previous past
          (Nat.lt_succ_of_le early)) eps_pos part))

lemma continuous_fromParts : Continuous (fromParts : (Part k l → ℝ) → AllWeights k l) := by
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun place => ?_)
  have split (parts : Part k l → ℝ) : (⟨parts (place, 0), parts (place, 1)⟩ : ℂ) =
      parts (place, 0) + parts (place, 1) * Complex.I := by
    apply Complex.ext <;> simp
  simp only [split]
  fun_prop

variable [Fintype k] [Fintype l]

lemma continuous_wholeSlope (decay : ℝ) :
    Continuous (wholeSlope decay : (Part k l → ℝ) → Part k l → ℝ) := by
  have slope : Continuous fun parts : Part k l → ℝ =>
      gradient (jointLoss decay) (fromParts parts) :=
    (Transformer.Landscape.SaddleAvoidance.contDiff_gradient
      (analyticOnNhd_jointLoss decay).contDiff).continuous.comp continuous_fromParts
  refine continuous_pi fun part => ?_
  obtain ⟨place, part⟩ := part
  have entry : Continuous fun parts : Part k l → ℝ =>
      gradient (jointLoss decay) (fromParts parts) place :=
    (PiLp.continuous_apply 2 _ place).comp slope
  fin_cases part
  exacts [Complex.continuous_re.comp entry, Complex.continuous_im.comp entry]

variable [DecidableEq k] [DecidableEq l]

/-- **At small rates the first updates of AdamW are safe**, if the moments of the run that stands
still are fresh with something to spare. -/
theorem eventually_fresh (eps_pos : 0 < eps) (smooth : ∀ time, Continuous (fields time))
    (updates : ∀ rate, IsMinibatchPath (fun _ => rate) (fun _ => wear) beta1 beta2 eps fields
      (path rate)) {start : Part k l → ℝ} (starts : ∀ rate, path rate 0 = start) (step : ℕ)
    (fresh : ∑ part, adamSpread beta2 eps fields (fun _ => start) step part *
        adamDirection wear beta1 beta2 eps fields (fun _ => start) step part ^ 2 <
      2 * ∑ part, wholeSlope decay start part *
        adamDirection wear beta1 beta2 eps fields (fun _ => start) step part) :
    ∀ᶠ rate in 𝓝[>] (0 : ℝ),
      HasFreshMoments decay wear beta1 beta2 eps fields (path rate) step ∧
      rate * ‖fromParts (adamDirection wear beta1 beta2 eps fields (path rate) step)‖ ≤ 1 ∧
      rate * bendOf ((seenSize (fromParts (path rate step)) + 1) ^ 2 / 6)
        (jointLoss decay (fromParts (path rate step))) decay *
          ∑ part, adamDirection wear beta1 beta2 eps fields (path rate) step part ^ 2 ≤
            ∑ part, adamSpread beta2 eps fields (path rate) step part *
              adamDirection wear beta1 beta2 eps fields (path rate) step part ^ 2 := by
  have before (past : ℕ) (_ : past ≤ step) := continuous_path eps_pos smooth updates starts past
  have rest : path 0 = fun _ => start := by
    funext past
    induction past with
    | zero => exact starts 0
    | succ past previous =>
      funext part
      rw [updates 0 past part, zero_mul, sub_zero, previous]
  have directions (part : Part k l) := continuous_adamDirection (wear := wear) (beta1 := beta1)
    (beta2 := beta2) smooth before eps_pos part
  have spreads (part : Part k l) :=
    continuous_adamSpread (beta2 := beta2) (eps := eps) smooth before part
  have here : Continuous fun rate => path rate step := before step le_rfl
  have speeds : ∀ᶠ rate in 𝓝 (0 : ℝ), ∑ part, adamSpread beta2 eps fields (path rate) step part *
        adamDirection wear beta1 beta2 eps fields (path rate) step part ^ 2 <
      2 * ∑ part, wholeSlope decay (path rate step) part *
        adamDirection wear beta1 beta2 eps fields (path rate) step part := by
    refine Tendsto.eventually_lt (Continuous.tendsto ?_ 0) (Continuous.tendsto ?_ 0)
      (by simpa only [rest] using fresh)
    · exact continuous_finsetSum _ fun part _ => (spreads part).mul ((directions part).pow 2)
    · exact (continuous_finsetSum _ fun part _ => ((continuous_apply part).comp
        ((continuous_wholeSlope decay).comp here)).mul (directions part)).const_mul 2
  have lengths : ∀ᶠ rate in 𝓝 (0 : ℝ), rate *
      ‖fromParts (adamDirection wear beta1 beta2 eps fields (path rate) step)‖ < 1 :=
    ((continuous_id.mul (continuous_fromParts.comp (continuous_pi directions)).norm).tendsto
      0).eventually_lt_const (by simp)
  set bend := bendOf ((seenSize (fromParts start) + 2) ^ 2 / 6)
    (jointLoss decay (fromParts start) + 1) decay
  have cheap : ∀ᶠ rate in 𝓝 (0 : ℝ), rate * bend < eps :=
    ((continuous_id.mul continuous_const).tendsto 0).eventually_lt_const (by simpa using eps_pos)
  have low : ∀ᶠ rate in 𝓝 (0 : ℝ), jointLoss decay (fromParts (path rate step)) <
      jointLoss decay (fromParts start) + 1 := by
    refine Tendsto.eventually_lt_const (lt_add_one _) (((((analyticOnNhd_jointLoss decay).contDiff
      (n := 0)).continuous.comp (continuous_fromParts.comp here)).tendsto 0).trans_eq ?_)
    rw [Function.comp_apply, Function.comp_apply, rest]
  have near : ∀ᶠ rate in 𝓝 (0 : ℝ),
      ‖fromParts (path rate step) - fromParts start‖ < 1 :=
    ((continuous_fromParts.comp here).sub continuous_const).norm.tendsto 0
      |>.eventually_lt_const (by simp [rest])
  filter_upwards [(speeds.and (lengths.and (cheap.and (low.and near)))).filter_mono
    nhdsWithin_le_nhds, self_mem_nhdsWithin] with rate ⟨speed, short, small, lower, close⟩ positive
  have rate_pos : 0 < rate := positive
  refine ⟨(hasFreshMoments_iff eps_pos).mpr speed.le, short.le, slow_of_each fun part _ => ?_⟩
  have seen : seenSize (fromParts (path rate step)) ≤ seenSize (fromParts start) + 1 := by
    have h := seenSize_add_le (fromParts start) (fromParts (path rate step) - fromParts start)
    rw [add_sub_cancel] at h
    linarith
  have wide := pow_le_pow_left₀ (add_nonneg (seenSize_nonneg _) one_pos.le)
    (show seenSize (fromParts (path rate step)) + 1 ≤ seenSize (fromParts start) + 2 by linarith) 2
  calc _ ≤ rate * bend :=
        mul_le_mul_of_nonneg_left (bendOf_mono (by positivity) (by linarith) lower.le) rate_pos.le
    _ ≤ eps := small.le
    _ ≤ _ := le_add_of_nonneg_left (Real.sqrt_nonneg _)

end Transformer.TwoBases.SelfFound
