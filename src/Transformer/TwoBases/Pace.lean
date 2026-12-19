module

public import Mathlib.Analysis.ODE.ExistUnique
public import Mathlib.Analysis.Calculus.ContDiff.RCLike
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.Deriv.Prod

/-!
# The decay sets how fast training goes, not where

Source: `experiments/capri_milli_mixed/README.md`, §§ *How the decay does it: by the size of the
steps* and *How long the switch takes without the decay*. The model: what the scores are made of is
a point `state` of a space, and training moves it along a field that the decay is no part of, at the
speed `pace = (step / weights)²`, which is `kick / size` of `WeightSize.lean`. The square is
measured there, at steps of half, once and twice the size, and `Valley.lean` has it on one wall.
That the speed goes by it in a network is the model's assumption, not a theorem about AdamW.

* `IsPaced.comp`: a change of clock turns one pace into another.
* `IsPaced.unique`: two runs of pace 1 from one start are the same run.
* `IsPaced.faster_step`: steps `factor` times as large against the weights do at `t` what the others
  do at `factor² t`.
* `IsPaced.without_decay`: if the weights are at rest with the decay, the run without it does at
  `(e^(rest · t) − 1) / rest` what the run with the decay does at `t`, `rest = kick / start` being
  the decay's `2 · rate · decay` there.
* `later_without_decay`: that is later than `t` by `rest · t² / 2` at least.

So the decay makes no switch, and to take it away prevents none: the switch comes exponentially
later. In Capri-Milli `rest` is 2 · 10⁻⁴, and no number is left to fit. From the hidden pairs at 50%
in the run with the decay, 3,835 and 13,835 updates after the cuts at 120,000 and 110,000, it gives
5,800 and 74,500 updates without it, and 5,700 and 97,700 came.
-/

@[expose] public section

namespace Transformer.TwoBases

open Set

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {field : E → E}

/-- A run that moves along `field` at the speed `pace`. -/
def IsPaced (field : E → E) (pace : ℝ → ℝ) (state : ℝ → E) : Prop :=
  ∀ t, 0 ≤ t → HasDerivAt state (pace t • field (state t)) t

/-- **A change of clock turns one pace into another**: read at `back u`, where `back` runs at the
ratio of the two, a run of pace `pace` is a run of pace `other`. -/
theorem IsPaced.comp {pace other : ℝ → ℝ} {state : ℝ → E} (h : IsPaced field pace state)
    {back : ℝ → ℝ} (hback : ∀ u, 0 ≤ u → 0 ≤ back u) (hpace : ∀ u, 0 ≤ u → pace (back u) ≠ 0)
    (hderiv : ∀ u, 0 ≤ u → HasDerivAt back (other u / pace (back u)) u) :
    IsPaced field other fun u => state (back u) := fun u hu => by
  have := (h (back u) (hback u hu)).scomp u (hderiv u hu)
  rwa [smul_smul, div_mul_cancel₀ _ (hpace u hu)] at this

/-- **One road**: two runs of pace 1 from one start are the same, the field being `C¹`. -/
theorem IsPaced.unique [FiniteDimensional ℝ E] (hfield : ContDiff ℝ 1 field) {first second : ℝ → E}
    (hfirst : IsPaced field (fun _ => 1) first) (hsecond : IsPaced field (fun _ => 1) second)
    (hstart : first 0 = second 0) {t : ℝ} (ht : 0 ≤ t) : first t = second t := by
  have hcontinuous : ∀ {state : ℝ → E}, IsPaced field (fun _ => 1) state →
      ContinuousOn state (Icc 0 t) := fun h s hs => (h s hs.1).continuousAt.continuousWithinAt
  have hright : ∀ {state : ℝ → E}, IsPaced field (fun _ => 1) state → ∀ s ∈ Ico 0 t,
      HasDerivWithinAt state (field (state s)) (Ici s) s := fun h s hs => by
    simpa using (h s hs.1).hasDerivWithinAt
  -- A ball that holds both runs up to `t`.
  obtain ⟨radius, hradius⟩ := ((isCompact_Icc.image_of_continuousOn (hcontinuous hfirst)).union
    (isCompact_Icc.image_of_continuousOn (hcontinuous hsecond))).isBounded.subset_closedBall 0
  obtain ⟨constant, hlipschitz⟩ := hfield.contDiffOn.exists_lipschitzOnWith one_ne_zero
    (convex_closedBall (0 : E) radius) (isCompact_closedBall 0 radius)
  exact ODE_solution_unique_of_mem_Icc_right (v := fun _ => field)
    (s := fun _ => Metric.closedBall 0 radius) (fun _ _ => hlipschitz) (hcontinuous hfirst)
    (hright hfirst) (fun s hs => hradius (Or.inl (mem_image_of_mem _ (Ico_subset_Icc_self hs))))
    (hcontinuous hsecond) (hright hsecond)
    (fun s hs => hradius (Or.inr (mem_image_of_mem _ (Ico_subset_Icc_self hs)))) hstart
    (right_mem_Icc.mpr ht)

/-- A run of a constant pace, read in a clock of that pace, is of pace 1. -/
lemma IsPaced.of_const {pace : ℝ} (hpace : 0 < pace) {state : ℝ → E}
    (h : IsPaced field (fun _ => pace) state) :
    IsPaced field (fun _ => 1) fun u => state (u / pace) :=
  h.comp (fun _ hu => div_nonneg hu hpace.le) (fun _ _ => hpace.ne') fun u _ =>
    (hasDerivAt_id u).div_const pace

/-- A run without the decay, whose weights' size is `start + kick · t`, read in the clock that
counts `kick / size`, is of pace 1. -/
lemma IsPaced.of_line {start kick : ℝ} (hstart : 0 < start) (hkick : 0 < kick) {state : ℝ → E}
    (h : IsPaced field (fun t => kick / (start + kick * t)) state) :
    IsPaced field (fun _ => 1) fun u => state ((Real.exp u - 1) / (kick / start)) := by
  have hsize : ∀ u, start + kick * ((Real.exp u - 1) / (kick / start)) = start * Real.exp u := by
    intro u
    field_simp
    ring
  refine h.comp (fun u hu => ?_) (fun u _ => ?_) fun u _ => ?_
  · exact div_nonneg (sub_nonneg.mpr (Real.one_le_exp hu)) (div_pos hkick hstart).le
  · rw [hsize]
    positivity
  · rw [hsize]
    refine (((Real.hasDerivAt_exp u).sub_const 1).div_const (kick / start)).congr_deriv ?_
    field_simp

section Runs

variable [FiniteDimensional ℝ E] {withDecay without slow fast : ℝ → E}

/-- **The speed goes by the square of the step**: steps `factor` times as large against the weights
do at `t` what the others do at `factor² t`. -/
theorem IsPaced.faster_step (hfield : ContDiff ℝ 1 field) {pace factor : ℝ} (hpace : 0 < pace)
    (hfactor : 0 < factor) (hslow : IsPaced field (fun _ => pace) slow)
    (hfast : IsPaced field (fun _ => factor ^ 2 * pace) fast) (hstart : fast 0 = slow 0) {t : ℝ}
    (ht : 0 ≤ t) : fast t = slow (factor ^ 2 * t) := by
  have := IsPaced.unique hfield (hfast.of_const (by positivity)) (hslow.of_const hpace)
    (by simpa using hstart) (t := factor ^ 2 * pace * t) (by positivity)
  rwa [mul_div_cancel_left₀ _ (by positivity), mul_right_comm,
    mul_div_cancel_right₀ _ hpace.ne'] at this

/-- **Without the decay the same road takes exponentially longer.** At rest with the decay, the size
`start` gives the pace `kick / start`; without it the size grows from there by `kick` an update. -/
theorem IsPaced.without_decay (hfield : ContDiff ℝ 1 field) {start kick : ℝ} (hstart : 0 < start)
    (hkick : 0 < kick) (hwith : IsPaced field (fun _ => kick / start) withDecay)
    (hwithout : IsPaced field (fun t => kick / (start + kick * t)) without)
    (hsame : without 0 = withDecay 0) {t : ℝ} (ht : 0 ≤ t) :
    without ((Real.exp (kick / start * t) - 1) / (kick / start)) = withDecay t := by
  have hpace := div_pos hkick hstart
  have := IsPaced.unique hfield (hwithout.of_line hstart hkick) (hwith.of_const hpace)
    (by simpa using hsame) (t := kick / start * t) (by positivity)
  rwa [mul_div_cancel_left₀ _ hpace.ne'] at this

end Runs

/-- That is later by `rest · t² / 2` at least. -/
theorem later_without_decay {rest t : ℝ} (hrest : 0 < rest) (ht : 0 ≤ t) :
    t + rest * t ^ 2 / 2 ≤ (Real.exp (rest * t) - 1) / rest := by
  rw [le_div_iff₀ hrest]
  nlinarith [Real.quadratic_le_exp_of_nonneg (mul_nonneg hrest.le ht)]

/-- The field `x ↦ x`: the run with the decay is `e^(2t)`, the one without it `1 + 2t`. -/
lemma isPaced_exp : IsPaced (fun x : ℝ => x) (fun _ => 2 / 1) fun t => Real.exp (2 * t) :=
  fun t _ => ((hasDerivAt_const_mul (2 : ℝ)).exp).congr_deriv (by simp [mul_comm])

lemma isPaced_line : IsPaced (fun x : ℝ => x) (fun t => 2 / (1 + 2 * t)) fun t => 1 + 2 * t :=
  fun t ht => ((hasDerivAt_const_mul (2 : ℝ)).const_add 1).congr_deriv (by
    rw [smul_eq_mul, div_mul_cancel₀ _ (by positivity)])

example : 1 + 2 * ((Real.exp (2 / 1 * 3) - 1) / (2 / 1)) = Real.exp (2 * 3) :=
  IsPaced.without_decay contDiff_id one_pos two_pos isPaced_exp isPaced_line (by simp) (by norm_num)

example : Real.exp (8 * 1) = Real.exp (2 * (2 ^ 2 * 1)) :=
  IsPaced.faster_step (field := fun x : ℝ => x) (fast := fun t => Real.exp (8 * t)) contDiff_id
    (pace := 2 / 1) (by norm_num) two_pos isPaced_exp
    (fun t _ => ((hasDerivAt_const_mul (8 : ℝ)).exp).congr_deriv (by norm_num [mul_comm]))
    (by simp) zero_le_one

example : (1 : ℝ) + 2 * 1 ^ 2 / 2 ≤ (Real.exp (2 * 1) - 1) / 2 :=
  later_without_decay two_pos zero_le_one

end Transformer.TwoBases
