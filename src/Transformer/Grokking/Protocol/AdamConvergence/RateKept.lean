module

public import Transformer.Grokking.Protocol.AdamConvergence.RateDiffer

/-!
# Which roots of the second moments an update of AdamW keeps in its linear part

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). A state near a rest point splits into the part that the linear
part of an update moves (`keptPart`) and the roots of the coordinates whose gradient at the rest
point is zero (`droppedPart`). The linear part does not see the dropped roots
(`linearUpdate_keptPart`), and a mode has none (`mode_root_eq_zero`).

For two states near the rest point and one late update of both (`exists_near`), the kept part of
the difference follows the linear part up to a small relative error, and the dropped roots of the
difference fade by `√β₂` up to a multiple of the kept part.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Metric

variable {ι : Type*} {hyper : Hyper} {decay : ι → ℝ} {field : (ι → ℝ) → ι → ℝ}

/-- The roots of the coordinates whose gradient at the rest point is zero. -/
noncomputable def droppedPart (slope : ι → ℝ) (state : MomentSpace ι) : ι → ℝ :=
  fun i => if slope i = 0 then state.2.2 i else 0

variable [Fintype ι] {derivative : (ι → ℝ) →L[ℝ] ι → ℝ} {point : ι → ℝ}

lemma norm_keptPart_le (slope : ι → ℝ) (state : MomentSpace ι) :
    ‖keptPart slope state‖ ≤ ‖state‖ := by
  refine norm_prod_le_iff.2 ⟨norm_fst_le state, norm_prod_le_iff.2
    ⟨(norm_fst_le state.2).trans (norm_snd_le state), (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
      fun i => ?_⟩⟩
  simp only [keptPart]
  split_ifs
  · simp
  · exact (norm_le_pi_norm _ i).trans ((norm_snd_le _).trans (norm_snd_le state))

lemma norm_le_kept_add_dropped (slope : ι → ℝ) (state : MomentSpace ι) :
    ‖state‖ ≤ ‖keptPart slope state‖ + ‖droppedPart slope state‖ := by
  have kept := norm_nonneg (keptPart slope state)
  have dropped := norm_nonneg (droppedPart slope state)
  refine norm_prod_le_iff.2 ⟨(norm_fst_le (keptPart slope state)).trans (by linarith),
    norm_prod_le_iff.2 ⟨((norm_fst_le _).trans (norm_snd_le (keptPart slope state))).trans
      (by linarith), (pi_norm_le_iff_of_nonneg (by linarith)).2 fun i => ?_⟩⟩
  have one : ‖if slope i = 0 then 0 else state.2.2 i‖ ≤ ‖keptPart slope state‖ :=
    (norm_le_pi_norm (keptPart slope state).2.2 i).trans
      ((norm_snd_le _).trans (norm_snd_le (keptPart slope state)))
  have two : ‖if slope i = 0 then state.2.2 i else 0‖ ≤ ‖droppedPart slope state‖ :=
    norm_le_pi_norm (droppedPart slope state) i
  by_cases zero : slope i = 0
  · rw [ite_eq_left zero] at two
    linarith
  · rw [ite_eq_right zero] at one
    linarith

omit [Fintype ι] in
lemma keptPart_smul (slope : ι → ℝ) (factor : ℝ) (state : MomentSpace ι) :
    keptPart slope (factor • state) = factor • keptPart slope state := by
  refine Prod.ext rfl (Prod.ext rfl (funext fun i => ?_))
  simp only [keptPart, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, mul_ite, mul_zero]

/-- The linear part does not see the dropped roots, and gives none. -/
lemma linearUpdate_keptPart (slope : ι → ℝ) (state : MomentSpace ι) :
    linearUpdate hyper decay slope derivative (keptPart slope state) =
      linearUpdate hyper decay slope derivative state := by
  have root : (linearUpdate hyper decay slope derivative (keptPart slope state)).2.2 =
      (linearUpdate hyper decay slope derivative state).2.2 := funext fun i => by
    rw [linearUpdate_root, linearUpdate_root]
    by_cases zero : slope i = 0 <;> simp [keptPart, zero]
  refine Prod.ext (funext fun i => ?_) (Prod.ext rfl root)
  rw [linearUpdate_params, linearUpdate_params, root]
  rfl

/-- A mode with a nonzero factor has no dropped roots. -/
lemma mode_root_eq_zero {slope : ι → ℝ} {factor : ℝ} (factor_ne : factor ≠ 0)
    {mode : MomentSpace ι} (stretched : linearUpdate hyper decay slope derivative mode =
      factor • mode) {i : ι} (zero : slope i = 0) : mode.2.2 i = 0 := by
  have entry := congrFun (congrArg (fun state : MomentSpace ι => state.2.2) stretched) i
  simp only [linearUpdate_root, zero, abs_zero, div_zero, Prod.smul_snd, Pi.smul_apply,
    smul_eq_mul] at entry
  exact (mul_eq_zero.1 entry.symm).resolve_left factor_ne

lemma keptPart_mode {slope : ι → ℝ} {factor : ℝ} (factor_ne : factor ≠ 0)
    {mode : MomentSpace ι} (stretched : linearUpdate hyper decay slope derivative mode =
      factor • mode) : keptPart slope mode = mode := by
  refine Prod.ext rfl (Prod.ext rfl (funext fun i => ?_))
  by_cases zero : slope i = 0
  · simp [keptPart, zero, mode_root_eq_zero factor_ne stretched zero]
  · simp [keptPart, zero]

/-- Two late updates of nearby states: the kept part of the difference follows the linear part, and
the dropped roots fade by `√β₂` up to a multiple of the kept part. -/
theorem exists_near (steady : SteadyHyper hyper) (continuous : Continuous field)
    (strict : HasStrictFDerivAt field derivative point) :
    ∃ leak : ℝ, ∀ tolerance > 0, ∃ radius > 0, ∃ late : ℕ, ∀ step ≥ late,
      ∀ one ∈ closedBall (restState field point) radius,
      ∀ two ∈ closedBall (restState field point) radius,
        ‖keptPart (field point) (rootStep hyper decay field step one -
            rootStep hyper decay field step two) -
          linearUpdate hyper decay (field point) derivative (keptPart (field point) (one - two))‖ ≤
            tolerance * (‖keptPart (field point) (one - two)‖ +
              ‖droppedPart (field point) (one - two)‖) ∧
        ‖droppedPart (field point) (rootStep hyper decay field step one -
            rootStep hyper decay field step two)‖ ≤
          leak * ‖keptPart (field point) (one - two)‖ +
            √hyper.beta2 * ‖droppedPart (field point) (one - two)‖ := by
  obtain ⟨constant, neighbourhood, member, lipschitz⟩ := strict.exists_lipschitzOnWith
  have rest_nonneg := Real.sqrt_nonneg (1 - hyper.beta2)
  refine ⟨√(1 - hyper.beta2) * constant, fun tolerance tolerance_pos => ?_⟩
  obtain ⟨late, after, close, nearby, both⟩ := eventually_prod_iff.1
    ((isLittleO_rootStep (decay := decay) steady continuous strict).def tolerance_pos)
  obtain ⟨start, started⟩ := eventually_atTop.1 after
  have inside : ∀ᶠ state in 𝓝 (restState field point), state.1 ∈ neighbourhood :=
    (continuous_fst.tendsto (restState field point)).eventually member
  rw [← nhds_prod_eq] at nearby
  obtain ⟨size1, size1_pos, ball1⟩ := Metric.eventually_nhds_iff.1 nearby
  obtain ⟨size2, size2_pos, ball2⟩ := Metric.eventually_nhds_iff.1 inside
  refine ⟨min size1 size2 / 2, by positivity, start,
    fun step step_ge one one_mem two two_mem => ⟨?_, ?_⟩⟩
  · have small {state : MomentSpace ι}
        (state_mem : state ∈ closedBall (restState field point) (min size1 size2 / 2)) :
        dist state (restState field point) < size1 := by
      have := mem_closedBall.1 state_mem
      have := min_le_left size1 size2
      linarith
    have applied := both (started step step_ge) (ball1 (y := (one, two))
      (by rw [Prod.dist_eq]; exact max_lt (small one_mem) (small two_mem)))
    rw [norm_pairSize] at applied
    rw [linearUpdate_keptPart]
    exact applied.trans (mul_le_mul_of_nonneg_left (norm_le_kept_add_dropped _ _) tolerance_pos.le)
  · have small {state : MomentSpace ι}
        (state_mem : state ∈ closedBall (restState field point) (min size1 size2 / 2)) :
        state.1 ∈ neighbourhood := ball2 (by
      have := mem_closedBall.1 state_mem
      have := min_le_right size1 size2
      linarith)
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    simp only [droppedPart]
    split_ifs with zero
    · have gradients : |field one.1 i - field two.1 i| ≤
          constant * ‖keptPart (field point) (one - two)‖ := by
        refine (norm_le_pi_norm (field one.1 - field two.1) i).trans ?_
        refine (lipschitz.norm_sub_le (small one_mem) (small two_mem)).trans ?_
        exact mul_le_mul_of_nonneg_left (norm_fst_le (keptPart (field point) (one - two)))
          constant.coe_nonneg
      have roots : |one.2.2 i - two.2.2 i| ≤ ‖droppedPart (field point) (one - two)‖ := by
        have entry : ‖if field point i = 0 then (one - two).2.2 i else 0‖ ≤
            ‖droppedPart (field point) (one - two)‖ :=
          norm_le_pi_norm (droppedPart (field point) (one - two)) i
        rwa [ite_eq_left zero] at entry
      refine (abs_rootPart_sub_le steady one two i).trans ?_
      rw [add_comm, mul_assoc]
      gcongr
    · rw [norm_zero]
      positivity
/-! The witnesses: the constants of the source on one coordinate with the gradient `x`, at the point
`0`; and with the derivative `0` and the decay `0` the mode `(1, 0, 0)` of the factor `1`, the
parameter alone. -/

example := exists_near (decay := 0) (field := fun point : Unit → ℝ => point) (point := 0)
  steadyHyper_source continuous_id (hasStrictFDerivAt_id 0)

example := keptPart_mode (hyper := Hyper.source 1) (decay := 0) (derivative := 0) (slope := 0)
  (factor := 1) one_ne_zero (mode := ((1 : Unit → ℝ), 0, 0)) (by
    refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) (funext fun i => ?_)) <;>
      simp [linearUpdate_params, linearUpdate_first, linearUpdate_root])

example := mode_root_eq_zero (hyper := Hyper.source 1) (decay := 0) (derivative := 0) (slope := 0)
  (factor := 1) one_ne_zero (mode := ((1 : Unit → ℝ), 0, 0)) (by
    refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) (funext fun i => ?_)) <;>
      simp [linearUpdate_params, linearUpdate_first, linearUpdate_root]) (i := ()) rfl

end Transformer.Grokking.Protocol.AdamConvergence
