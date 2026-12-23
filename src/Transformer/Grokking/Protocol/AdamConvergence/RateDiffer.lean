module

public import Transformer.Grokking.Protocol.AdamConvergence.RateApprox

/-!
# The parameters of two runs of AdamW near a rest point

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). Two states near a rest point go through the same late update.
The directions `m / c₁ / (w / c₂ + ε)` of the two differ by `dm / s - g dw / s²` up to a small error
(`isLittleO_direction`), where `c₁` and `c₂` are the bias corrections and `s = |g| + ε`. So the
parameters follow the linear part (`isLittleO_params`), and with `RateApprox` the whole kept state
does (`isLittleO_rootStep`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Asymptotics

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {decay : ι → ℝ} {field : (ι → ℝ) → ι → ℝ}
  {derivative : (ι → ℝ) →L[ℝ] ι → ℝ} {point : ι → ℝ}

/-- The direction of an update, with the bias corrections of update `step`. -/
noncomputable def directionPart (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (step : ℕ)
    (state : MomentSpace ι) (i : ι) : ℝ :=
  firstPart hyper field state i / (1 - hyper.beta1 ^ step) /
    (rootPart hyper field state i / √(1 - hyper.beta2 ^ step) + hyper.eps)

/-- A quotient of two pairs of numbers: its change through the changes of both. -/
lemma quotient_sub {first second one two correction memory eps : ℝ} (correction_ne : correction ≠ 0)
    (memory_ne : memory ≠ 0) (one_ne : one / memory + eps ≠ 0) (two_ne : two / memory + eps ≠ 0) :
    first / correction / (one / memory + eps) - second / correction / (two / memory + eps) =
      1 / (correction * (one / memory + eps)) * (first - second) -
        second / (correction * memory * (one / memory + eps) * (two / memory + eps)) *
          (one - two) := by
  have change : one - two = memory * ((one / memory + eps) - (two / memory + eps)) := by
    field_simp
    ring
  rw [change]
  generalize one / memory + eps = large at *
  generalize two / memory + eps = small at *
  field_simp
  ring

omit [Fintype ι] in
/-- A value that settles as the updates go on. -/
lemma tendsto_late {limit : ℝ} {value : ℕ → ℝ} (tends : Tendsto value atTop (𝓝 limit)) :
    Tendsto (fun entry : ℕ × MomentSpace ι × MomentSpace ι => value entry.1)
      (latePairs field point) (𝓝 limit) := tends.comp tendsto_fst

/-- The bias corrections tend to one. -/
lemma tendsto_correction {beta : ℝ} (nonneg : 0 ≤ beta) (less : beta < 1) :
    Tendsto (fun step : ℕ => 1 - beta ^ step) atTop (𝓝 1) := by
  simpa using tendsto_const_nhds (x := (1 : ℝ)).sub
    (tendsto_pow_atTop_nhds_zero_of_lt_one nonneg less)

/-- **The directions of two states** differ by the derivative of `m / (w + ε)`. -/
lemma isLittleO_direction (steady : SteadyHyper hyper) (continuous : Continuous field)
    {changeFirst changeRoot : ℕ × MomentSpace ι × MomentSpace ι → ℝ} (i : ι)
    (first_big : (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      firstPart hyper field entry.2.1 i - firstPart hyper field entry.2.2 i)
      =O[latePairs field point] pairSize)
    (root_big : (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      rootPart hyper field entry.2.1 i - rootPart hyper field entry.2.2 i)
      =O[latePairs field point] pairSize)
    (first_near : (fun entry => firstPart hyper field entry.2.1 i -
      firstPart hyper field entry.2.2 i - changeFirst entry) =o[latePairs field point] pairSize)
    (root_near : (fun entry => field point i * (rootPart hyper field entry.2.1 i -
      rootPart hyper field entry.2.2 i - changeRoot entry)) =o[latePairs field point] pairSize) :
    (fun entry => directionPart hyper field entry.1 entry.2.1 i -
      directionPart hyper field entry.1 entry.2.2 i -
        (changeFirst entry / (|field point i| + hyper.eps) -
          field point i * changeRoot entry / (|field point i| + hyper.eps) ^ 2))
      =o[latePairs field point] pairSize := by
  have scale_pos := steady.scale_pos (field point i)
  have correction := tendsto_late (field := field) (point := point)
    (tendsto_correction steady.beta1_pos.le steady.beta1_lt)
  have memory := tendsto_late (field := field) (point := point)
    ((tendsto_correction steady.beta2_pos.le steady.beta2_lt).sqrt)
  rw [Real.sqrt_one] at memory
  have scale_one := ((tendsto_first (tendsto_rootPart (hyper := hyper) continuous point i)).div
    memory one_ne_zero).add_const hyper.eps
  have scale_two := ((tendsto_second (tendsto_rootPart (hyper := hyper) continuous point i)).div
    memory one_ne_zero).add_const hyper.eps
  rw [div_one] at scale_one scale_two
  have by_first := (tendsto_const_nhds (x := (1 : ℝ))).div (correction.mul scale_one)
    (by simpa using scale_pos.ne')
  have by_root := (tendsto_second (tendsto_firstPart (hyper := hyper) continuous point i)).div
    (((correction.mul memory).mul scale_one).mul scale_two) (by simpa using scale_pos.ne')
  rw [one_mul] at by_first
  rw [one_mul, one_mul, ← sq] at by_root
  refine ((((isLittleO_factor by_first first_big).add
    (first_near.const_mul_left (1 / (|field point i| + hyper.eps)))).sub
      (isLittleO_factor by_root root_big)).sub
        (root_near.const_mul_left (1 / (|field point i| + hyper.eps) ^ 2))).congr' ?_
          EventuallyEq.rfl
  filter_upwards [correction.eventually_ne one_ne_zero, memory.eventually_ne one_ne_zero,
    scale_one.eventually_ne scale_pos.ne', scale_two.eventually_ne scale_pos.ne']
    with entry first_ne second_ne one_ne two_ne
  rw [directionPart, directionPart, quotient_sub first_ne second_ne one_ne two_ne]
  simp only [Pi.div_apply]
  ring

/-- The change of the first moment is at most a multiple of the distance of the states. -/
lemma isBigO_firstPart (strict : HasStrictFDerivAt field derivative point) (i : ι) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      firstPart hyper field entry.2.1 i - firstPart hyper field entry.2.2 i)
      =O[latePairs field point] pairSize := by
  have old : (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      entry.2.1.2.1 i - entry.2.2.2.1 i) =O[latePairs field point] pairSize := by
    refine IsBigO.of_bound 1 (Eventually.of_forall fun entry => ?_)
    rw [norm_pairSize, one_mul]
    exact (norm_le_pi_norm (entry.2.1 - entry.2.2).2.1 i).trans
      ((norm_fst_le _).trans (norm_snd_le _))
  refine ((old.const_mul_left hyper.beta1).add
    ((isBigO_field strict i).const_mul_left (1 - hyper.beta1))).congr_left fun entry => ?_
  rw [firstPart, firstPart]
  ring

/-- **The parameters follow the linear part.** -/
lemma isLittleO_params (steady : SteadyHyper hyper) (continuous : Continuous field)
    (strict : HasStrictFDerivAt field derivative point) (i : ι) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      (rootStep hyper decay field entry.1 entry.2.1).1 i -
      (rootStep hyper decay field entry.1 entry.2.2).1 i -
        (linearUpdate hyper decay (field point) derivative (entry.2.1 - entry.2.2)).1 i)
      =o[latePairs field point] pairSize := by
  have first_near := isLittleO_firstPart (hyper := hyper) (decay := decay) strict i
  have first_big := isBigO_firstPart (hyper := hyper) strict i
  have root_near : (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      field point i * (rootPart hyper field entry.2.1 i - rootPart hyper field entry.2.2 i -
        (linearUpdate hyper decay (field point) derivative (entry.2.1 - entry.2.2)).2.2 i))
      =o[latePairs field point] pairSize := by
    rcases eq_or_ne (field point i) 0 with zero | nonzero
    · simp only [zero, zero_mul]
      exact isLittleO_zero _ _
    · exact (isLittleO_rootPart steady continuous strict nonzero).const_mul_left _
  have direction := isLittleO_direction steady continuous i first_big
    (isBigO_rootPart steady strict i) first_near root_near
  refine (direction.const_mul_left (-hyper.rate)).congr' ?_ EventuallyEq.rfl
  have started : ∀ᶠ entry in latePairs field point, hyper.warmup + 1 < entry.1 :=
    tendsto_fst.eventually (eventually_gt_atTop (hyper.warmup + 1))
  have late : ∀ᶠ entry in latePairs field point, hyper.warmup < entry.1 - 1 :=
    started.mono fun entry after => by omega
  filter_upwards [late] with entry after
  rw [linearUpdate_params, rootStep, rootStep, Hyper.rateAt_of_lt after, directionPart,
    directionPart]
  simp only [Prod.fst_sub, Pi.sub_apply]
  ring

/-- **The difference of two updated states follows the linear part**, up to the roots of the
coordinates whose gradient at the rest point is zero. -/
theorem isLittleO_rootStep (steady : SteadyHyper hyper) (continuous : Continuous field)
    (strict : HasStrictFDerivAt field derivative point) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      keptPart (field point) (rootStep hyper decay field entry.1 entry.2.1 -
        rootStep hyper decay field entry.1 entry.2.2) -
          linearUpdate hyper decay (field point) derivative (entry.2.1 - entry.2.2))
      =o[latePairs field point] pairSize := by
  refine isLittleO_prod_left.2 ⟨isLittleO_pi.2 fun i => isLittleO_params steady continuous strict i,
    isLittleO_prod_left.2 ⟨isLittleO_pi.2 fun i => isLittleO_firstPart strict i,
      isLittleO_pi.2 fun i => ?_⟩⟩
  rcases eq_or_ne (field point i) 0 with zero | nonzero
  · refine (isLittleO_zero _ _).congr_left fun entry => ?_
    simp [keptPart, linearUpdate_root, zero]
  · refine (isLittleO_rootPart (decay := decay) steady continuous strict nonzero).congr_left
      fun entry => ?_
    simp only [keptPart, Prod.snd_sub, Pi.sub_apply, nonzero, ite_false]
    rfl

/-! The witnesses: the constants of the source on one coordinate with the gradient `x`, at the
points `0` and `1`. -/

example := isLittleO_params (decay := 0) (field := fun point : Unit → ℝ => point) (point := 0)
  steadyHyper_source continuous_id (hasStrictFDerivAt_id 0) ()

example := isLittleO_rootStep (decay := 0) (field := fun point : Unit → ℝ => point) (point := 1)
  steadyHyper_source continuous_id (hasStrictFDerivAt_id 1)

example := quotient_sub (first := 1) (second := 2) (one := 3) (two := 4) (correction := 1)
  (memory := 1) (eps := 1) one_ne_zero one_ne_zero (by norm_num) (by norm_num)

example := tendsto_late (field := fun point : Unit → ℝ => point) (point := 0)
  (tendsto_correction (beta := 9 / 10) (by norm_num) (by norm_num))

example := isLittleO_direction (field := fun point : Unit → ℝ => point) (point := 1)
  (changeFirst := fun entry => firstPart (Hyper.source 1) (fun point => point) entry.2.1 () -
    firstPart (Hyper.source 1) (fun point => point) entry.2.2 ())
  (changeRoot := fun entry => rootPart (Hyper.source 1) (fun point => point) entry.2.1 () -
    rootPart (Hyper.source 1) (fun point => point) entry.2.2 ()) steadyHyper_source continuous_id ()
  (isBigO_firstPart (hasStrictFDerivAt_id 1) ())
  (isBigO_rootPart steadyHyper_source (hasStrictFDerivAt_id 1) ())
  (by simpa only [sub_self] using Asymptotics.isLittleO_zero _ _)
  (by simpa only [sub_self, mul_zero] using Asymptotics.isLittleO_zero _ _)

end Transformer.Grokking.Protocol.AdamConvergence
