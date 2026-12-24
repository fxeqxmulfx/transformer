module

public import Transformer.Grokking.Protocol.AdamConvergence.RateStart

/-!
# An overshooting run of AdamW moves away geometrically

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). One coordinate whose gradient depends on it alone, as in
`RateStart`. While the root `√v̂` of the corrected second moment is at most `width` and the gradient
at least `low · |u|`, a run in an overshooting state (`Overshoots`) crosses `center` at every update
and its distance grows by a fixed factor above one (`grows_of_overshoots`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} {hyper : Hyper} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ}
  {start : ι → ℝ} {i : ι} {slope : ℝ → ℝ} {center low : ℝ}

/-- While the root of the corrected second moment is at most `width`, the factor of the first moment
is at least `rate / (width + ε)`. -/
lemma le_momentGain (steady : SteadyHyper hyper) {width second : ℝ} {step : ℕ}
    (scale : √second / √(1 - hyper.beta2 ^ (step + 1)) ≤ width) :
    hyper.rate / (width + hyper.eps) ≤ momentGain hyper (step + 1) second := by
  have correction_pos := one_sub_pow_pos steady.beta1_pos.le steady.beta1_lt (Nat.succ_pos step)
  have correction_le : 1 - hyper.beta1 ^ (step + 1) ≤ 1 := by
    linarith [pow_nonneg steady.beta1_pos.le (step + 1)]
  have root_nonneg : 0 ≤ √second / √(1 - hyper.beta2 ^ (step + 1)) := by positivity
  have eps_pos := steady.eps_pos
  rw [momentGain, div_div]
  refine div_le_div_of_nonneg_left steady.rate_pos.le (by positivity) ?_
  calc _ ≤ 1 * (√second / √(1 - hyper.beta2 ^ (step + 1)) + hyper.eps) := by gcongr
    _ ≤ width + hyper.eps := by linarith

/-- **An overshooting run moves away geometrically**, as long as the gradient is at least
`low · |u|` and the root of the corrected second moment at most `width`: over `count` updates by the
factor `(rate / (width + ε) · low (1 - β₁) / (1 + β₁) - (1 - rate · decay)) ^ count`. -/
theorem grows_of_overshoots (steady : SteadyHyper hyper)
    (separate : ∀ point, field point i = slope (point i))
    (free : coordinateDecay hyper.decay decays i * center = 0) {begun count : ℕ}
    (late : hyper.warmup < begun) (low_pos : 0 < low) {width : ℝ} (width_pos : 0 < width)
    (strong : 1 + (1 - hyper.rate * coordinateDecay hyper.decay decays i) <
      hyper.rate / (width + hyper.eps) * (low * ((1 - hyper.beta1) / (1 + hyper.beta1))))
    (scales : ∀ step ≥ begun, step < begun + count →
      √((partialAdamRun hyper decays field start (step + 1)).second i) /
        √(1 - hyper.beta2 ^ (step + 1)) ≤ width)
    (gradients : ∀ step ≥ begun, step < begun + count →
      low * ((partialAdamRun hyper decays field start step).params i - center) ^ 2 ≤
        slope ((partialAdamRun hyper decays field start step).params i) *
          ((partialAdamRun hyper decays field start step).params i - center))
    (state : Overshoots (low * ((1 - hyper.beta1) / (1 + hyper.beta1)))
      ((partialAdamRun hyper decays field start begun).params i - center)
      ((partialAdamRun hyper decays field start begun).first i)) :
    Overshoots (low * ((1 - hyper.beta1) / (1 + hyper.beta1)))
        ((partialAdamRun hyper decays field start (begun + count)).params i - center)
        ((partialAdamRun hyper decays field start (begun + count)).first i) ∧
      (hyper.rate / (width + hyper.eps) * (low * ((1 - hyper.beta1) / (1 + hyper.beta1))) -
          (1 - hyper.rate * coordinateDecay hyper.decay decays i)) ^ count *
          |(partialAdamRun hyper decays field start begun).params i - center| ≤
        |(partialAdamRun hyper decays field start (begun + count)).params i - center| := by
  induction count with
  | zero => exact ⟨state, by simp⟩
  | succ count previous =>
    obtain ⟨here, far⟩ := previous (fun step after before => scales step after (by omega))
      fun step after before => gradients step after (by omega)
    have after : begun ≤ begun + count := Nat.le_add_right _ _
    have before : begun + count < begun + (count + 1) := by omega
    set step := begun + count
    have shrink_nonneg : 0 ≤ 1 - hyper.rate * coordinateDecay hyper.decay decays i := by
      have := mul_le_mul_of_nonneg_left (coordinateDecay_le steady.decay_nonneg decays i)
        steady.rate_pos.le
      linarith [steady.shrinks]
    have moved := overshoots_step steady.beta1_pos steady.beta1_lt shrink_nonneg low_pos
      (div_nonneg steady.rate_pos.le (by linarith [steady.eps_pos]))
      (le_momentGain steady (scales step after before)) strong here (gradients step after before)
    have first : (partialAdamRun hyper decays field start (step + 1)).first i =
        hyper.beta1 * (partialAdamRun hyper decays field start step).first i +
          (1 - hyper.beta1) * slope ((partialAdamRun hyper decays field start step).params i) := by
      rw [← separate]
      rfl
    rw [← first, ← offset_succ free (late.trans_le after)] at moved
    refine ⟨moved.1, le_trans ?_ moved.2⟩
    rw [pow_succ', mul_assoc]
    exact mul_le_mul_of_nonneg_left far (by linarith)

/-! The witness: the constants of the source without warmup, one coordinate with the gradient `x`,
and the second update of the run from `10⁻⁹`. The first update has the rate `0`; the second has
`√v̂ = 10⁻⁹`. -/

lemma steadyHyper_immediate : SteadyHyper { Hyper.source 1 with warmup := 0 } := by
  constructor <;> norm_num [Hyper.source]

example := grows_of_overshoots (hyper := { Hyper.source 1 with warmup := 0 }) (count := 1)
  (decays := fun _ : Unit => false) (field := id) (slope := id) (start := fun _ => 1 / 10 ^ 9)
  (i := ()) (center := 0) (low := 1) (width := 1 / 10 ^ 9) (begun := 1) steadyHyper_immediate
  (fun _ => rfl) (by simp) (by norm_num) one_pos (by norm_num)
  (by norm_num [coordinateDecay, Hyper.source])
  (fun step after before => by
    obtain rfl : step = 1 := by omega
    have second : (partialAdamRun { Hyper.source 1 with warmup := 0 } (fun _ : Unit => false) id
        (fun _ => 1 / 10 ^ 9) (1 + 1)).second () = (1 - (49 / 50) ^ 2) * (1 / 10 ^ 9) ^ 2 := by
      norm_num [partialAdamRun, partialAdamStep, adamStep, Hyper.rateAt, Hyper.source]
    rw [second, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
    have root_pos : 0 < √(1 - (49 / 50 : ℝ) ^ 2) := Real.sqrt_pos.2 (by norm_num)
    change √(1 - (49 / 50 : ℝ) ^ 2) * (1 / 10 ^ 9) / √(1 - (49 / 50 : ℝ) ^ 2) ≤ _
    rw [mul_div_cancel_left₀ _ root_pos.ne'])
  (fun step _ _ => le_of_eq (by simp only [id]; ring))
  (by norm_num [Overshoots, partialAdamRun, partialAdamStep, adamStep, Hyper.rateAt, Hyper.source])

example := le_momentGain (width := 1) (second := 0) (step := 3) steadyHyper_source (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
