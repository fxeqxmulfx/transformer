module

public import Transformer.Grokking.Protocol.AdamConvergence.RateRepels

/-!
# What the bound on the curvature says about the recorded rates

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`; `experiments/capri_milli_v3`,
*Division*: `β₁ = 0.9`, `β₂ = 0.98`, `ε = 10⁻⁸`, decay `0.01` of the table and the matrices, and the
rates `0.003` and `0.01`. The curvature that a rate allows at a rest point (`allowedCurvature`) is
then, for an offset or a gain, which have no decay and so a zero gradient at rest,

* `38 ε / rate = 1.27 · 10⁻⁴` at the rate `0.003` (`allowedCurvature_slow`), and
* `3.8 · 10⁻⁵` at the rate `0.01` (`allowedCurvature_fast`).

For a decayed weight with `|x| ≤ 10` it is at most `1.6 · 10⁻⁴` at the rate `0.003`
(`allowedCurvature_decayed_le`). A point where the loss is sharper than this in one
direction is not the limit of the full-batch run from almost any state
(`ae_window_of_tendsto`).

The theorems on convergence for small rates (`DescentLyapunov`, `PartialLyapunov` and what follows
from them) lower an energy at every update, so they keep a run near a strict minimum near which it
starts. A bound on the rate that does this near a separate minimum with the curvature `curvature`
satisfies `rateBound · curvature · (1 - β₁) ≤ 2 (1 + β₁) ε` (`rateBound_mul_le`): at the curvature
`1` it is at most `3.8 · 10⁻⁷`, about `8000` times less than `0.003`. So where the loss has
curvatures of the order of one, those theorems do not describe the recorded runs. Whether the points
at which the recorded runs ended are as flat as `10⁻⁴` has not been measured.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

/-- The constants of the recorded runs at a rate, with the warmup of 1000 updates. -/
noncomputable def recordedHyper (rate : ℝ) : Hyper :=
  ⟨rate, 1000, 9 / 10, 49 / 50, 1 / 10 ^ 8, 1 / 100⟩

lemma steadyHyper_recorded {rate : ℝ} (rate_pos : 0 < rate) (rate_lt : rate < 100) :
    SteadyHyper (recordedHyper rate) := by
  constructor <;> norm_num [recordedHyper]
  · exact rate_pos
  · linarith

/-- **At the rate `0.003` a coordinate without decay may have a second derivative of at most
`38 ε / rate = 19 / 150000`**, which is `1.27 · 10⁻⁴`. -/
theorem allowedCurvature_slow (coordinate : ℝ) :
    allowedCurvature (recordedHyper (3 / 1000)) 0 coordinate = 19 / 150000 := by
  norm_num [allowedCurvature, recordedHyper]

/-- **At the rate `0.01` it is `3.8 · 10⁻⁵`.** -/
theorem allowedCurvature_fast (coordinate : ℝ) :
    allowedCurvature (recordedHyper (1 / 100)) 0 coordinate = 38 / 10 ^ 6 := by
  norm_num [allowedCurvature, recordedHyper]

/-- **A decayed weight of at most `10` may have a second derivative of at most `1.6 · 10⁻⁴`** at
the rate `0.003`: the decay raises the bound by less than `27` percent. -/
theorem allowedCurvature_decayed_le {coordinate : ℝ} (small : |coordinate| ≤ 10) :
    allowedCurvature (recordedHyper (3 / 1000)) (1 / 100) coordinate ≤ 16 / 10 ^ 5 := by
  have room : (9 / 10 : ℝ) ≤ 1 - 1 / 100 * |coordinate| := by linarith
  have square : (9 / 10 : ℝ) ^ 2 ≤ (1 - 1 / 100 * |coordinate|) ^ 2 := by gcongr
  simp only [allowedCurvature, recordedHyper]
  rw [div_le_iff₀ (by positivity)]
  nlinarith

/-- **A bound on the rate that keeps runs near a separate minimum** is at most
`2 (1 + β₁) ε / ((1 - β₁) curvature)`: if for every rate below `rateBound` some runs from zero
moments, without warmup and decay, start away from `center` and stay as near to it as one likes,
then `rateBound · curvature · (1 - β₁) ≤ 2 (1 + β₁) ε`. -/
theorem rateBound_mul_le {ι : Type*} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ} {i : ι}
    {slope : ℝ → ℝ} {center curvature beta1 beta2 eps rateBound : ℝ} (beta1_pos : 0 < beta1)
    (beta1_le : beta1 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (bound_pos : 0 < rateBound) (separate : ∀ point, field point i = slope (point i))
    (smooth : HasDerivAt slope curvature center) (rest : slope center = 0)
    (stays : ∀ rate, 0 < rate → rate < rateBound → ∀ radius > 0, ∃ start : ι → ℝ,
      start i ≠ center ∧ ∀ step, |(partialAdamRun ⟨rate, 0, beta1, beta2, eps, 0⟩ decays field start
        step).params i - center| ≤ radius) :
    rateBound * (curvature * (1 - beta1)) ≤ 2 * (1 + beta1) * eps := by
  by_contra! sharp
  have price_pos : 0 < 2 * (1 + beta1) * eps := by positivity
  have height_pos : 0 < curvature * (1 - beta1) := by
    by_contra! nonpositive
    nlinarith [mul_nonneg bound_pos.le (neg_nonneg.2 nonpositive)]
  obtain ⟨rate, above, below⟩ := exists_between ((div_lt_iff₀ height_pos).2 sharp)
  have rate_pos : 0 < rate := (div_pos price_pos height_pos).trans above
  rw [div_lt_iff₀ height_pos] at above
  have steady : SteadyHyper ⟨rate, 0, beta1, beta2, eps, 0⟩ :=
    ⟨rate_pos, beta1_pos, beta1_le, beta2_lt, eps_pos, le_rfl, by simp⟩
  have none : coordinateDecay 0 decays i = 0 := by simp [coordinateDecay]
  obtain ⟨radius, radius_pos, leaves⟩ := exists_radius_leaves (decays := decays) steady rfl separate
    smooth rest (by simp [none]) (by
      rw [flipWeight_zero_slope steady, div_lt_iff₀ (mul_pos rate_pos (by linarith))]
      simp only [none, mul_zero, sub_zero]
      linarith)
  obtain ⟨start, apart, near⟩ := stays rate rate_pos below radius radius_pos
  obtain ⟨step, far⟩ := leaves start apart
  exact absurd (near step) (not_le.2 far)

/-! The witnesses: the weight `10` with the decay `0.01`; and the gradient zero, whose curvature is
`0` and whose runs rest wherever they start. -/

example := allowedCurvature_decayed_le (coordinate := 10) (by norm_num)

example := rateBound_mul_le (field := fun (_ : Unit → ℝ) _ => 0) (slope := fun _ => 0) (i := ())
  (decays := fun _ => false) (center := 0) (curvature := 0) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (rateBound := 1) (by norm_num) (by norm_num) (by norm_num) one_pos one_pos
  (fun _ => rfl) (hasDerivAt_const 0 0) rfl fun rate _ _ radius radius_pos =>
    ⟨fun _ => radius, radius_pos.ne', fun step => by
      have still : partialAdamRun ⟨rate, 0, 9 / 10, 49 / 50, 1, 0⟩ (fun _ : Unit => false)
          (fun _ _ => 0) (fun _ => radius) step = ⟨fun _ => radius, 0, 0⟩ := by
        induction step with
        | zero => rfl
        | succ step previous =>
          rw [partialAdamRun, previous]
          simp only [partialAdamStep, adamStep]
          congr 1 <;> (funext index; simp)
      rw [still, sub_zero, abs_of_pos radius_pos]⟩

example := steadyHyper_recorded (rate := 3 / 1000) (by norm_num) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
