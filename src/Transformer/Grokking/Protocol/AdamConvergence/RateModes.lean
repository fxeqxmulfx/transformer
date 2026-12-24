module

public import Transformer.Grokking.Protocol.AdamConvergence.RateLinear

/-!
# When an update of AdamW has a mode that does not fade

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares); `review/flat_spectrum.md`, item WD17. The linear part of an
update near a point with the gradient `g` and a symmetric derivative `H` of the gradient has

* an eigenvalue below `-1` when `⟨H d, d⟩ > ∑ flipWeight · d²` for some direction `d`
  (`exists_flipping_mode`): the run overshoots, and the bound is proportional to `1 / rate`;
* an eigenvalue above `1` when `⟨H d, d⟩ < -∑ decay (|g| + ε)² / ε · d²` for some direction `d`
  (`exists_drifting_mode`): the penalized loss of item WD17 bends down, and the rate plays no part.

The scales `|g i| + ε` of the coordinates may differ, and `H` need not commute with them. Whether a
mode with a complex factor of modulus above one can exist without these is not decided here.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {decay slope : ι → ℝ}
  {derivative : (ι → ℝ) →L[ℝ] ι → ℝ}

/-- **Too much curvature gives a mode that flips and grows**: if `⟨H d, d⟩ > ∑ flipWeight · d²` for
some direction `d`, the linear part of the update has an eigenvalue below `-1`. -/
theorem exists_flipping_mode (steady : SteadyHyper hyper)
    (shrinks : ∀ i, hyper.rate * decay i ≤ 1)
    (symmetric : ∀ first second : ι → ℝ,
      ∑ i, derivative first i * second i = ∑ i, first i * derivative second i)
    {direction : ι → ℝ} (steep : ∑ i, flipWeight hyper (decay i) (slope i) * direction i ^ 2 <
      ∑ i, derivative direction i * direction i) :
    ∃ factor : ℝ, factor < -1 ∧ ∃ mode ≠ (0 : MomentSpace ι),
      linearUpdate hyper decay slope derivative mode = factor • mode := by
  obtain ⟨speed, fast, vector, nonzero, balance⟩ := exists_mode_of_form_gt symmetric
    (weight := fun speed i => modeWeight hyper (decay i) (slope i) (-speed))
    (fun i => (continuousOn_modeWeight steady (decay i) (slope i)).comp
      continuous_neg.continuousOn fun speed (fast : 1 ≤ speed) => by
        simpa [abs_of_nonneg (zero_le_one.trans fast)] using fast)
    (div_pos steady.eps_pos steady.rate_pos)
    (fun speed fast i => le_trans (mul_le_mul_of_nonneg_left (by linarith [shrinks i])
      (div_pos steady.eps_pos steady.rate_pos).le) (le_modeWeight_neg steady (shrinks i) _ fast))
    steep
  obtain ⟨mode, first, stretched⟩ := linearUpdate_mode (factor := -speed) steady
    (by rw [abs_neg, abs_of_pos (by linarith)]; exact fast.le) balance
  exact ⟨-speed, neg_lt_neg fast, mode, fun zero => nonzero (by rw [← first, zero]; rfl), stretched⟩

/-- **A direction that bends down gives a mode that drifts away**, whatever the rate: if
`⟨H d, d⟩ + ∑ decay (|g| + ε)² / ε · d² < 0` for some direction `d`, the linear part of the update
has an eigenvalue above `1`. -/
theorem exists_drifting_mode (steady : SteadyHyper hyper) (decay_nonneg : ∀ i, 0 ≤ decay i)
    (symmetric : ∀ first second : ι → ℝ,
      ∑ i, derivative first i * second i = ∑ i, first i * derivative second i)
    {direction : ι → ℝ} (falls : ∑ i, derivative direction i * direction i +
      ∑ i, decay i * ((|slope i| + hyper.eps) ^ 2 / hyper.eps) * direction i ^ 2 < 0) :
    ∃ factor : ℝ, 1 < factor ∧ ∃ mode ≠ (0 : MomentSpace ι),
      linearUpdate hyper decay slope derivative mode = factor • mode := by
  obtain ⟨speed, fast, vector, nonzero, balance⟩ := exists_mode_of_form_gt
    (derivative := -derivative)
    (fun first second => by simpa using symmetric first second)
    (weight := fun speed i => -modeWeight hyper (decay i) (slope i) speed)
    (fun i => ((continuousOn_modeWeight steady (decay i) (slope i)).mono
      (show Set.Ici (1 : ℝ) ⊆ {factor | 1 ≤ |factor|} from
        fun speed fast => le_trans fast (le_abs_self speed))).neg)
    (div_pos steady.eps_pos steady.rate_pos)
    (fun speed fast i => le_trans (mul_le_mul_of_nonneg_left
      (by linarith [mul_nonneg steady.rate_pos.le (decay_nonneg i)])
      (div_pos steady.eps_pos steady.rate_pos).le)
        (le_neg_modeWeight steady (decay_nonneg i) _ fast))
    (direction := direction) (by
      simp only [modeWeight_one steady, neg_neg, FunLike.coe_neg, Pi.neg_apply, neg_mul,
        Finset.sum_neg_distrib]
      linarith)
  obtain ⟨mode, first, stretched⟩ := linearUpdate_mode (derivative := derivative) (decay := decay)
    (slope := slope) steady (fast.le.trans (le_abs_self speed)) (direction := vector) fun i => by
      have := balance i
      simp only [FunLike.coe_neg, Pi.neg_apply, neg_mul, neg_inj] at this
      exact this
  exact ⟨speed, fast, mode, fun zero => nonzero (by rw [← first, zero]; rfl), stretched⟩

/-! The witnesses: two coordinates without decay and gradient, the constants of the source, and
the curvatures `1` and `-1`. The flip weight is `38 / 10⁵`. -/

example := exists_flipping_mode (decay := 0) (slope := 0) (derivative := .id ℝ (Fin 2 → ℝ))
  (direction := 1) steadyHyper_source (fun _ => by simp)
  (fun first second => by simp) (by
    simp only [Pi.zero_apply, flipWeight_zero_slope steadyHyper_source]
    norm_num [Hyper.source])

example := exists_drifting_mode (decay := 0) (slope := 0) (derivative := -.id ℝ (Fin 2 → ℝ))
  (direction := 1) steadyHyper_source (fun _ => le_rfl)
  (fun first second => by simp) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
