module

public import Mathlib.Analysis.Calculus.FDeriv.Pi
public import Transformer.Grokking.Protocol.AdamConvergence.RateLinear

/-!
# An update of AdamW in the roots of the second moments

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares); openai/grok at 3d64b1d8, `grok/training.py`,
`CustomAdamW.step`. `rootStep` is one update, with the bias correction and the warmup, as a map of
the states `(x, m, w)` with `w = √v`: then `w' = √(β₂ w² + (1 - β₂) g²)` is a norm of `(w, g)`, so
it is Lipschitz, also where the gradient vanishes, while `√v` is not Lipschitz in `v` there.

At a rest point the state of the run tends to `restState`: the point, its gradient `g` and `|g|`.
Along late updates and states near `restState` the moments tend to `g` and `|g|`, the corrections to
`1` and the rate is constant (`tendsto_firstPart`, `tendsto_rootPart`); two updates differ in the
roots by at most `√β₂` times what they had and a multiple of the difference of the gradients
(`abs_rootPart_sub_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Asymptotics

variable {ι : Type*} {hyper : Hyper} {decay : ι → ℝ} {field : (ι → ℝ) → ι → ℝ}

/-- The first moments after an update. -/
def firstPart (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (state : MomentSpace ι) (i : ι) : ℝ :=
  hyper.beta1 * state.2.1 i + (1 - hyper.beta1) * field state.1 i

/-- The roots of the second moments after an update. -/
noncomputable def rootPart (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (state : MomentSpace ι)
    (i : ι) : ℝ :=
  √(hyper.beta2 * state.2.2 i ^ 2 + (1 - hyper.beta2) * field state.1 i ^ 2)

/-- **Update `step` of AdamW**, counted from `1`, on parameters, first moments and roots of second
moments, where coordinate `i` has the weight decay `decay i`. -/
noncomputable def rootStep (hyper : Hyper) (decay : ι → ℝ) (field : (ι → ℝ) → ι → ℝ) (step : ℕ)
    (state : MomentSpace ι) : MomentSpace ι :=
  (fun i => (1 - hyper.rateAt step * decay i) * state.1 i - hyper.rateAt step *
      (firstPart hyper field state i / (1 - hyper.beta1 ^ step) /
        (rootPart hyper field state i / √(1 - hyper.beta2 ^ step) + hyper.eps)),
    firstPart hyper field state, rootPart hyper field state)

/-- The state that a run tends to at a rest point: the point, its gradient, and the absolute values
of the gradient. -/
def restState (field : (ι → ℝ) → ι → ℝ) (point : ι → ℝ) : MomentSpace ι :=
  (point, field point, fun i => |field point i|)

lemma continuous_rootStep (steady : SteadyHyper hyper) (continuous : Continuous field) (step : ℕ) :
    Continuous (rootStep hyper decay field step) := by
  have entry (i : ι) : Continuous fun state : MomentSpace ι => field state.1 i :=
    (continuous_apply i).comp (continuous.comp continuous_fst)
  have first (i : ι) : Continuous fun state => firstPart hyper field state i := by
    have := entry i
    unfold firstPart
    fun_prop
  have root (i : ι) : Continuous fun state => rootPart hyper field state i := by
    have := entry i
    unfold rootPart
    fun_prop
  refine .prodMk (continuous_pi fun i => ?_) (.prodMk (continuous_pi first) (continuous_pi root))
  refine .sub (by fun_prop) (continuous_const.mul (((first i).div_const _).div
    (((root i).div_const _).add_const _) fun state => ?_))
  exact (add_pos_of_nonneg_of_pos (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    steady.eps_pos).ne'

lemma tendsto_firstPart (continuous : Continuous field) (point : ι → ℝ) (i : ι) :
    Tendsto (fun state => firstPart hyper field state i) (𝓝 (restState field point))
      (𝓝 (field point i)) := by
  have entry : Continuous fun state : MomentSpace ι => field state.1 i :=
    (continuous_apply i).comp (continuous.comp continuous_fst)
  have whole : Continuous fun state => firstPart hyper field state i := by
    unfold firstPart
    fun_prop
  refine (whole.tendsto (restState field point)).trans (le_of_eq (congrArg 𝓝 ?_))
  simp only [firstPart, restState]
  ring

lemma tendsto_rootPart (continuous : Continuous field) (point : ι → ℝ) (i : ι) :
    Tendsto (fun state => rootPart hyper field state i) (𝓝 (restState field point))
      (𝓝 |field point i|) := by
  have entry : Continuous fun state : MomentSpace ι => field state.1 i :=
    (continuous_apply i).comp (continuous.comp continuous_fst)
  have whole : Continuous fun state => rootPart hyper field state i := by
    unfold rootPart
    fun_prop
  refine (whole.tendsto (restState field point)).trans (le_of_eq (congrArg 𝓝 ?_))
  simp only [rootPart, restState]
  rw [sq_abs, ← add_mul, add_sub_cancel, one_mul, Real.sqrt_sq_eq_abs]

/-- **The roots of two updates** differ by at most `√β₂` times the difference of the old roots plus
`√(1 - β₂)` times that of the gradients. -/
lemma abs_rootPart_sub_le (steady : SteadyHyper hyper) (one two : MomentSpace ι) (i : ι) :
    |rootPart hyper field one i - rootPart hyper field two i| ≤
      √hyper.beta2 * |one.2.2 i - two.2.2 i| +
        √(1 - hyper.beta2) * |field one.1 i - field two.1 i| := by
  have beta2_nonneg := steady.beta2_pos.le
  have rest_nonneg : 0 ≤ 1 - hyper.beta2 := by linarith [steady.beta2_lt]
  have norm_eq (root value : ℝ) : √(hyper.beta2 * root ^ 2 + (1 - hyper.beta2) * value ^ 2) =
      ‖(WithLp.toLp 2 ![√hyper.beta2 * root, √(1 - hyper.beta2) * value] :
        EuclideanSpace ℝ (Fin 2))‖ := by
    rw [EuclideanSpace.norm_eq, Fin.sum_univ_two]
    simp [mul_pow, Real.sq_sqrt beta2_nonneg, Real.sq_sqrt rest_nonneg]
  rw [rootPart, rootPart, norm_eq, norm_eq]
  refine (abs_norm_sub_norm_le _ _).trans ?_
  rw [EuclideanSpace.norm_eq, Fin.sum_univ_two]
  simp only [PiLp.sub_apply, Matrix.cons_val_zero, Matrix.cons_val_one, ← mul_sub, norm_mul,
    Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
  exact Real.sqrt_le_iff.2 ⟨by positivity, by
    nlinarith [mul_nonneg (mul_nonneg (Real.sqrt_nonneg hyper.beta2) (abs_nonneg
      (one.2.2 i - two.2.2 i))) (mul_nonneg (Real.sqrt_nonneg (1 - hyper.beta2)) (abs_nonneg
        (field one.1 i - field two.1 i)))]⟩

/-! The witnesses: the constants of the source on one coordinate with the gradient `x`. -/

example := continuous_rootStep (decay := 0) (field := fun point : Unit → ℝ => point)
  steadyHyper_source continuous_id 3

example := tendsto_firstPart (hyper := Hyper.source 1) (field := fun point : Unit → ℝ => point)
  continuous_id 1 ()

example := tendsto_rootPart (hyper := Hyper.source 1) (field := fun point : Unit → ℝ => point)
  continuous_id 1 ()

example := abs_rootPart_sub_le (field := fun point : Unit → ℝ => point) steadyHyper_source
  (1, 1, 1) (0, 0, 0) ()

end Transformer.Grokking.Protocol.AdamConvergence
