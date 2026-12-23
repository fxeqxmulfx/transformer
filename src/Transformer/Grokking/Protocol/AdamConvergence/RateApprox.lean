module

public import Transformer.Grokking.Protocol.AdamConvergence.RateStep

/-!
# Two runs of AdamW near a rest point differ by the linear part

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). Take two states near `restState field point` and one late
update of both. Their difference follows `linearUpdate` up to an error that is small against the
difference, in the parameters, the first moments, and the roots of the second moments where the
gradient of the rest point is not zero (`isLittleO_rootStep`). The other roots are not
differentiable there; they enter the parameters only multiplied by first moments, which are small.

The gradient field need only have a strict derivative at the point; a continuously differentiable
field has one.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Asymptotics

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {decay : ι → ℝ} {field : (ι → ℝ) → ι → ℝ}
  {derivative : (ι → ℝ) →L[ℝ] ι → ℝ} {point : ι → ℝ}

/-- The state without the roots of the coordinates whose gradient at the rest point is zero. -/
noncomputable def keptPart (slope : ι → ℝ) (state : MomentSpace ι) : MomentSpace ι :=
  (state.1, state.2.1, fun i => if slope i = 0 then 0 else state.2.2 i)

/-- Late updates of pairs of states near the rest point. -/
def latePairs (field : (ι → ℝ) → ι → ℝ) (point : ι → ℝ) :
    Filter (ℕ × MomentSpace ι × MomentSpace ι) :=
  atTop ×ˢ (𝓝 (restState field point) ×ˢ 𝓝 (restState field point))

/-- A factor near its limit costs little. -/
lemma isLittleO_factor {α : Type*} {filter : Filter α} {factor change size : α → ℝ} {limit : ℝ}
    (tends : Tendsto factor filter (𝓝 limit)) (bounded : change =O[filter] size) :
    (fun entry => (factor entry - limit) * change entry) =o[filter] size := by
  have small : (fun entry => factor entry - limit) =o[filter] fun _ => (1 : ℝ) :=
    (isLittleO_one_iff ℝ).2 (tendsto_sub_nhds_zero_iff.2 tends)
  simpa using small.mul_isBigO bounded

/-- The size of the difference of the two states. -/
noncomputable def pairSize (entry : ℕ × MomentSpace ι × MomentSpace ι) : ℝ :=
  ‖entry.2.1 - entry.2.2‖

lemma norm_pairSize (entry : ℕ × MomentSpace ι × MomentSpace ι) :
    ‖pairSize entry‖ = ‖entry.2.1 - entry.2.2‖ := norm_norm _

/-- The gradients of the two states differ by the derivative of their difference. -/
lemma isLittleO_field (strict : HasStrictFDerivAt field derivative point) (i : ι) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι => field entry.2.1.1 i - field entry.2.2.1 i -
      derivative (entry.2.1 - entry.2.2).1 i) =o[latePairs field point] pairSize := by
  have near : Tendsto (fun entry : ℕ × MomentSpace ι × MomentSpace ι => (entry.2.1.1, entry.2.2.1))
      (latePairs field point) (𝓝 (point, point)) := by
    rw [nhds_prod_eq]
    exact (((continuous_fst.tendsto (restState field point)).comp tendsto_fst).comp
      tendsto_snd).prodMk (((continuous_fst.tendsto (restState field point)).comp
        tendsto_snd).comp tendsto_snd)
  have whole := (isLittleO_pi.1 (strict.isLittleO.comp_tendsto near) i).norm_right
  refine IsLittleO.trans_isBigO whole (IsBigO.of_bound 1 (Eventually.of_forall fun entry => ?_))
  rw [one_mul, norm_norm, norm_pairSize]
  exact norm_fst_le (entry.2.1 - entry.2.2)

lemma isBigO_derivative (i : ι) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι => derivative (entry.2.1 - entry.2.2).1 i)
      =O[latePairs field point] pairSize := by
  refine IsBigO.of_bound ‖derivative‖ (Eventually.of_forall fun entry => ?_)
  rw [norm_pairSize]
  exact (norm_le_pi_norm _ i).trans ((derivative.le_opNorm _).trans
    (mul_le_mul_of_nonneg_left (norm_fst_le (entry.2.1 - entry.2.2)) (norm_nonneg _)))

lemma isBigO_field (strict : HasStrictFDerivAt field derivative point) (i : ι) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι => field entry.2.1.1 i - field entry.2.2.1 i)
      =O[latePairs field point] pairSize := by
  exact ((isLittleO_field strict i).isBigO.add (isBigO_derivative i)).congr_left
    fun entry => sub_add_cancel _ _

lemma isLittleO_firstPart (strict : HasStrictFDerivAt field derivative point) (i : ι) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι => firstPart hyper field entry.2.1 i -
      firstPart hyper field entry.2.2 i -
        (linearUpdate hyper decay (field point) derivative (entry.2.1 - entry.2.2)).2.1 i)
      =o[latePairs field point] pairSize := by
  refine ((isLittleO_field strict i).const_mul_left (1 - hyper.beta1)).congr_left fun entry => ?_
  rw [linearUpdate_first, firstPart, firstPart]
  simp only [Prod.snd_sub, Prod.fst_sub, Pi.sub_apply]
  ring

lemma isBigO_rootPart (steady : SteadyHyper hyper)
    (strict : HasStrictFDerivAt field derivative point) (i : ι) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι => rootPart hyper field entry.2.1 i -
      rootPart hyper field entry.2.2 i) =O[latePairs field point] pairSize := by
  have old : (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      √hyper.beta2 * |entry.2.1.2.2 i - entry.2.2.2.2 i|) =O[latePairs field point] pairSize := by
    refine IsBigO.const_mul_left (IsBigO.of_bound 1 (Eventually.of_forall fun entry => ?_)) _
    rw [norm_pairSize, one_mul, Real.norm_eq_abs, abs_abs]
    exact (norm_le_pi_norm (entry.2.1 - entry.2.2).2.2 i).trans
      ((norm_snd_le _).trans (norm_snd_le _))
  refine IsBigO.trans (IsBigO.of_bound 1 (Eventually.of_forall fun entry => ?_))
    (old.add ((isBigO_field strict i).abs_left.const_mul_left √(1 - hyper.beta2)))
  rw [one_mul, Real.norm_eq_abs, Real.norm_eq_abs]
  exact (abs_rootPart_sub_le steady _ _ i).trans (le_abs_self _)

omit [Fintype ι] in
lemma tendsto_first {limit : ℝ} {value : MomentSpace ι → ℝ}
    (tends : Tendsto value (𝓝 (restState field point)) (𝓝 limit)) :
    Tendsto (fun entry : ℕ × MomentSpace ι × MomentSpace ι => value entry.2.1)
      (latePairs field point) (𝓝 limit) := tends.comp (tendsto_fst.comp tendsto_snd)

omit [Fintype ι] in
lemma tendsto_second {limit : ℝ} {value : MomentSpace ι → ℝ}
    (tends : Tendsto value (𝓝 (restState field point)) (𝓝 limit)) :
    Tendsto (fun entry : ℕ × MomentSpace ι × MomentSpace ι => value entry.2.2)
      (latePairs field point) (𝓝 limit) := tends.comp (tendsto_snd.comp tendsto_snd)

/-- **The roots follow the linear part** where the gradient of the rest point is not zero. -/
lemma isLittleO_rootPart (steady : SteadyHyper hyper) (continuous : Continuous field)
    (strict : HasStrictFDerivAt field derivative point) {i : ι} (nonzero : field point i ≠ 0) :
    (fun entry : ℕ × MomentSpace ι × MomentSpace ι => rootPart hyper field entry.2.1 i -
      rootPart hyper field entry.2.2 i -
        (linearUpdate hyper decay (field point) derivative (entry.2.1 - entry.2.2)).2.2 i)
      =o[latePairs field point] pairSize := by
  set slope := field point i with slope_eq
  have size_pos : 0 < |slope| := abs_pos.2 nonzero
  have entry_root : Tendsto (fun state : MomentSpace ι => state.2.2 i) (𝓝 (restState field point))
      (𝓝 |slope|) :=
    ((continuous_apply i).comp (continuous_snd.comp continuous_snd)).tendsto (restState field point)
  have entry_field : Tendsto (fun state : MomentSpace ι => field state.1 i)
      (𝓝 (restState field point)) (𝓝 slope) :=
    ((continuous_apply i).comp (continuous.comp continuous_fst)).tendsto (restState field point)
  have one := tendsto_first (tendsto_rootPart (hyper := hyper) continuous point i)
  have two := tendsto_second (tendsto_rootPart (hyper := hyper) continuous point i)
  have total_ne : |slope| + |slope| ≠ 0 := by positivity
  have old := (((tendsto_first entry_root).add (tendsto_second entry_root)).const_mul
    hyper.beta2).div (one.add two) total_ne
  have new := (((tendsto_first entry_field).add (tendsto_second entry_field)).const_mul
    (1 - hyper.beta2)).div (one.add two) total_ne
  rw [show hyper.beta2 * (|slope| + |slope|) / (|slope| + |slope|) = hyper.beta2 by field_simp]
    at old
  rw [show (1 - hyper.beta2) * (slope + slope) / (|slope| + |slope|) =
    (1 - hyper.beta2) * slope / |slope| by field_simp] at new
  have old_big : (fun entry : ℕ × MomentSpace ι × MomentSpace ι =>
      entry.2.1.2.2 i - entry.2.2.2.2 i) =O[latePairs field point] pairSize := by
    refine IsBigO.of_bound 1 (Eventually.of_forall fun entry => ?_)
    rw [norm_pairSize, one_mul]
    exact (norm_le_pi_norm (entry.2.1 - entry.2.2).2.2 i).trans
      ((norm_snd_le _).trans (norm_snd_le _))
  refine (((isLittleO_factor old old_big).add (isLittleO_factor new (isBigO_field strict i))).add
    ((isLittleO_field strict i).const_mul_left ((1 - hyper.beta2) * slope / |slope|))).congr'
    ?_ EventuallyEq.rfl
  filter_upwards [(one.add two).eventually_ne total_ne] with entry sum_ne
  have squares : (rootPart hyper field entry.2.1 i - rootPart hyper field entry.2.2 i) *
      (rootPart hyper field entry.2.1 i + rootPart hyper field entry.2.2 i) =
      hyper.beta2 * (entry.2.1.2.2 i + entry.2.2.2.2 i) * (entry.2.1.2.2 i - entry.2.2.2.2 i) +
        (1 - hyper.beta2) * (field entry.2.1.1 i + field entry.2.2.1 i) *
          (field entry.2.1.1 i - field entry.2.2.1 i) := by
    have square (state : MomentSpace ι) : rootPart hyper field state i ^ 2 =
        hyper.beta2 * state.2.2 i ^ 2 + (1 - hyper.beta2) * field state.1 i ^ 2 :=
      Real.sq_sqrt (add_nonneg (mul_nonneg steady.beta2_pos.le (sq_nonneg _))
        (mul_nonneg (by linarith [steady.beta2_lt]) (sq_nonneg _)))
    linear_combination square entry.2.1 - square entry.2.2
  rw [← eq_div_iff sum_ne] at squares
  rw [squares, linearUpdate_root]
  simp only [Prod.snd_sub, Prod.fst_sub, Pi.sub_apply, Pi.div_apply, ← slope_eq]
  field_simp
  ring

/-! The witnesses: the constants of the source on one coordinate with the gradient `x`, at the
point `1`. -/

example := isLittleO_field (field := fun point : Unit → ℝ => point) (point := 1)
  (hasStrictFDerivAt_id 1) ()

example := isLittleO_firstPart (hyper := Hyper.source 1) (decay := 0)
  (field := fun point : Unit → ℝ => point) (point := 1) (hasStrictFDerivAt_id 1) ()

example := isBigO_rootPart (field := fun point : Unit → ℝ => point) (point := 1)
  steadyHyper_source (hasStrictFDerivAt_id 1) ()

example := isLittleO_rootPart (decay := 0) (field := fun point : Unit → ℝ => point) (point := 1)
  steadyHyper_source continuous_id (hasStrictFDerivAt_id 1) (i := ()) one_ne_zero

example := isLittleO_factor (filter := 𝓝 (0 : ℝ)) (factor := id) (change := id) (size := id)
  tendsto_id (Asymptotics.isBigO_refl _ _)

example := isBigO_field (field := fun point : Unit → ℝ => point) (point := 1)
  (hasStrictFDerivAt_id 1) ()

example := tendsto_first (field := fun point : Unit → ℝ => point) (point := 1)
  (value := fun state => state.1 ()) (((continuous_apply ()).comp continuous_fst).tendsto _)

example := tendsto_second (field := fun point : Unit → ℝ => point) (point := 1)
  (value := fun state => state.1 ()) (((continuous_apply ()).comp continuous_fst).tendsto _)

end Transformer.Grokking.Protocol.AdamConvergence
