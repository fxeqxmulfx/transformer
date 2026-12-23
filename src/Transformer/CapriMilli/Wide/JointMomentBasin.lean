module

public import Transformer.CapriMilli.Wide.JointMoments

/-!
# A much wider Capri-Milli, all weights trained together: the basin of AdamW

The basin of `JointBasin.lean` exists for AdamW too (`exists_moment_basin`): around a point whose
decayed weights are all `0`, where the loss has the Hessian `0`. Its size depends on the loss, on
the decay, on `β₁`, on `ε` and on the length of the warmup. It does not depend on the rate, which
has to be at most `1 / decay`, nor on `β₂`. AdamW divides by the root of the second moment, but
that is at most a division by `ε`, and near such a point the gradient is as small as one likes
against the decayed weights: smaller than `ε` times the decay.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`; the estimate is made here.
-/

@[expose] public section

open Filter Topology
open Transformer.Grokking.Protocol (AdamState)

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {decayed : index → Bool}

/-- **The basin of AdamW.** The field is at most the gradient of a loss `plain` in length, as that
of the program is, which caps the gradient of the offsets. The rates are at most `rate` and equal to
`rate` after `warm` updates. Every run that starts in the ball of radius `radius` around the center
stays in the ball of radius `room` and converges to a point with all decayed weights `0`. -/
theorem exists_moment_basin {plain : EuclideanSpace ℝ index → ℝ} (smooth : ContDiff ℝ 2 plain)
    (critical : ∀ point, decayedPart decayed point = 0 → gradient plain point = 0)
    {center : EuclideanSpace ℝ index} (center_zero : decayedPart decayed center = 0)
    (hessian : fderiv ℝ (gradient plain) center = 0) {beta1 beta2 eps decay room : ℝ}
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (warm : ℕ) (room_pos : 0 < room) {field : (index → ℝ) → index → ℝ}
    (field_le : ∀ point : EuclideanSpace ℝ index,
      ‖(WithLp.toLp 2 (field (WithLp.ofLp point)) : EuclideanSpace ℝ index)‖ ≤
        ‖gradient plain point‖) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ rates : ℕ → ℝ,
      (∀ step, 0 ≤ rates step) → (∀ step, rates step ≤ rate) →
      (∀ step, warm ≤ step → rates step = rate) → ∀ state : ℕ → AdamState index,
      MomentRun decayed beta1 beta2 eps decay field rates state →
      (WithLp.toLp 2 (state 0).params : EuclideanSpace ℝ index) ∈ Metric.ball center radius →
      let point : ℕ → EuclideanSpace ℝ index := fun step => WithLp.toLp 2 (state step).params
      (∀ step, point step ∈ Metric.ball center room) ∧
        ∃ limit, decayedPart decayed limit = 0 ∧ Tendsto point atTop (𝓝 limit) := by
  have gap := sub_pos.2 beta1_lt
  set gain := 1 / ((1 - beta1) * eps) with gain_eq
  have gain_pos : 0 < gain := by positivity
  have weight_nonneg := memoryWeight_nonneg gain_pos.le beta1_lt
  set leak := min 1 (decay / 2 / (gain + memoryWeight gain beta1)) with leak_eq
  have leak_pos : 0 < leak := by positivity
  have leak_le : (gain + memoryWeight gain beta1) * leak ≤ decay / 2 := by
    refine (mul_le_mul_of_nonneg_left (min_le_right _ _) (by positivity)).trans_eq ?_
    exact mul_div_cancel₀ _ (by positivity)
  obtain ⟨wide, wide_pos, slope_le⟩ := exists_slope_le smooth critical center_zero hessian leak_pos
  have share_pos := memoryShare_pos (div_pos gain_pos decay_pos).le beta1_lt warm
  refine ⟨min wide room / memoryShare (gain / decay) beta1 warm, by positivity,
    fun rate rate_pos small rates rates_nonneg rates_le settled state run start => ?_⟩
  intro point
  set quotient : ℕ → EuclideanSpace ℝ index :=
    fun step => WithLp.toLp 2 (momentQuotient beta1 beta2 eps state step) with quotient_eq
  set memory : ℕ → ℝ := fun step =>
    ‖(WithLp.toLp 2 (state step).first : EuclideanSpace ℝ index)‖ with memory_eq
  have quotient_le (step : ℕ) : ‖quotient step‖ ≤ gain * memory (step + 1) :=
    norm_quotient_le beta1_nonneg beta1_lt eps_pos state step
  have update (step : ℕ) : point (step + 1) = point step - rates step •
      (decay • decayedPart decayed (point step) + quotient step) := run.update_eq step
  have moved (step : ℕ) : ‖rates step • quotient step‖ ≤
      rates step * gain * memory (step + 1) := by
    rw [norm_smul, Real.norm_of_nonneg (rates_nonneg step), mul_assoc]
    exact mul_le_mul_of_nonneg_left (quotient_le step) (rates_nonneg step)
  have pulled (step : ℕ) : rates step * decay ≤ 1 :=
    (mul_le_mul_of_nonneg_right (rates_le step) decay_pos.le).trans small
  refine And.imp_left (fun stays step => Metric.ball_subset_ball (min_le_right wide room)
    (stays step)) (tendsto_of_memory (decayed := decayed) (point := point) (memory := memory)
    (rates := rates) (center := center) (wide := min wide room) (warm := warm)
    rate_pos decay_pos small rates_nonneg rates_le settled gain_pos.le beta1_lt leak_pos.le
    (min_le_left _ _) leak_le (fun _ => norm_nonneg _)
    (by simp only [memory_eq, run.first_zero, WithLp.toLp_zero, norm_zero]) center_zero
    (fun step inside => ?_) (fun step => ?_) (fun step => ?_) ?_)
  · exact (run.first_le beta1_nonneg beta1_lt step).trans (add_le_add_right ((field_le _).trans
      (slope_le (Metric.ball_subset_ball (min_le_left _ _) inside))) _)
  · have part : decayedPart decayed (point (step + 1)) = (1 - rates step * decay) •
        decayedPart decayed (point step) - decayedPart decayed (rates step • quotient step) := by
      rw [update]
      simp only [map_sub, map_smul, map_add, decayedPart_decayedPart]
      module
    rw [part]
    refine (norm_sub_le _ _).trans (add_le_add (le_of_eq ?_)
      ((norm_decayedPart_le _).trans (moved step)))
    rw [norm_smul, Real.norm_of_nonneg (sub_nonneg.2 (pulled step))]
  · have shift : point (step + 1) - point step = -((rates step * decay) •
        decayedPart decayed (point step) + rates step • quotient step) := by
      rw [update]
      module
    rw [shift, norm_neg]
    refine (norm_add_le _ _).trans (add_le_add (le_of_eq ?_) (moved step))
    rw [norm_smul, Real.norm_of_nonneg (mul_nonneg (rates_nonneg step) decay_pos.le)]
  · rw [mem_ball_iff_norm, lt_div_iff₀ share_pos] at start
    rwa [mul_comm]

/-! The witness: the loss `0` and one decayed weight, with the constants of the runs. -/

example := exists_moment_basin (decayed := fun _ : Fin 1 => true) (plain := fun _ => 0)
  contDiff_const (fun point _ => gradient_const point 0) (center := 0) (map_zero _)
  (by simp [show gradient (fun _ : EuclideanSpace ℝ (Fin 1) => (0 : ℝ)) = fun _ => 0 from
    funext fun point => gradient_const point 0]) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (decay := 1 / 100) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  1000 one_pos (field := fun _ => 0) (fun point => by simp)

end Transformer.CapriMilli.Wide
