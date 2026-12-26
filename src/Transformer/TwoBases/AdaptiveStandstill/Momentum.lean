module

public import Transformer.TwoBases.AdaptiveStandstill.Plain
public import Transformer.TwoBases.AdaptiveStandstill.Defs

/-!
# Momentum does not move the threshold of a given shrink and pull

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. AdamW steps
along a running mean of the slopes, `β₁` times the old mean and `1 - β₁` times the new slope. Here
the root of the second moment and the size of the weights are at rest, so an update is

`moment ← momentum * moment + (1 - momentum) * (pull * place + kick * noise)`,
`place ← shrink * place + moment`,

with the running mean already times the rate and over the root.

* `one_lt_momentumGrowth_iff`: the larger factor of this pair, `momentumGrowth`, is above `1` if and
  only if `shrink + pull` is, the factor without momentum.
* `momentumGrowth_le`: when it is, it is at most `shrink + pull`.
* `IsMomentumRun.lead_grows`: the place and a part of the moment together are an `IsNoisyGrowth` with
  this factor, so what `Wait`, `Leave` and `Never` say holds for them.

**What is taken as given**: the shrink of the weights, the pull and the kick, all at rest. With
momentum the steps are longer or shorter than without, so the size of the weights at rest and with it
the pull are not quite the same as in `Rest`. How they hang on the rate, the decay and the batch with
momentum is not computed here. The correction of the running mean for its start is left out too.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The larger root of `(root - shrink) * (root - momentum) = root * (1 - momentum) * pull`. -/
noncomputable def momentumGrowth (shrink momentum pull : ℝ) : ℝ :=
  (shrink + momentum + (1 - momentum) * pull +
    √((shrink + momentum + (1 - momentum) * pull) ^ 2 - 4 * (shrink * momentum))) / 2

section Growth

variable {shrink momentum pull : ℝ} (momentum_nonneg : 0 ≤ momentum) (momentum_lt : momentum < shrink)
  (shrink_le : shrink ≤ 1) (pull_nonneg : 0 ≤ pull)

include momentum_nonneg momentum_lt shrink_le pull_nonneg

lemma momentum_discriminant_ge : (shrink - momentum) ^ 2 ≤
    (shrink + momentum + (1 - momentum) * pull) ^ 2 - 4 * (shrink * momentum) := by
  have added : 0 ≤ (1 - momentum) * pull := mul_nonneg (by linarith) pull_nonneg
  nlinarith

/-- The equation of the factor. -/
lemma momentumGrowth_root : (momentumGrowth shrink momentum pull - shrink) *
    (momentumGrowth shrink momentum pull - momentum) =
      momentumGrowth shrink momentum pull * (1 - momentum) * pull := by
  have square := Real.sq_sqrt ((sq_nonneg _).trans
    (momentum_discriminant_ge momentum_nonneg momentum_lt shrink_le pull_nonneg))
  rw [momentumGrowth]
  linear_combination square / 4

lemma shrink_le_momentumGrowth : shrink ≤ momentumGrowth shrink momentum pull := by
  have root := Real.le_sqrt_of_sq_le
    (momentum_discriminant_ge momentum_nonneg momentum_lt shrink_le pull_nonneg)
  have added : 0 ≤ (1 - momentum) * pull := mul_nonneg (by linarith) pull_nonneg
  rw [momentumGrowth]
  linarith

/-- **For the same shrink and pull momentum does not move the threshold**: the pair grows if and only if
the place alone would. -/
theorem one_lt_momentumGrowth_iff :
    1 < momentumGrowth shrink momentum pull ↔ 1 < shrink + pull := by
  have equation := momentumGrowth_root momentum_nonneg momentum_lt shrink_le pull_nonneg
  have above := shrink_le_momentumGrowth momentum_nonneg momentum_lt shrink_le pull_nonneg
  set growth := momentumGrowth shrink momentum pull with growth_def
  have rest : 0 < 1 - momentum := by linarith
  -- What the equation says about `growth - 1`.
  have form : (growth - 1) * (growth - shrink * momentum) =
      growth * (1 - momentum) * (shrink + pull - 1) := by
    linear_combination equation
  have positive : 0 < growth := by linarith
  have wide : 0 < growth - shrink * momentum := by nlinarith
  constructor <;> intro larger
  · have product : 0 < growth * (1 - momentum) * (shrink + pull - 1) :=
      form ▸ mul_pos (by linarith) wide
    linarith [(mul_pos_iff_of_pos_left (mul_pos positive rest)).1 product]
  · have product : 0 < (growth - 1) * (growth - shrink * momentum) :=
      form ▸ mul_pos (mul_pos positive rest) (by linarith)
    linarith [(mul_pos_iff_of_pos_right wide).1 product]

/-- **It makes the growth no faster.** -/
theorem momentumGrowth_le (grows : 1 ≤ momentumGrowth shrink momentum pull) :
    momentumGrowth shrink momentum pull ≤ shrink + pull := by
  have equation := momentumGrowth_root momentum_nonneg momentum_lt shrink_le pull_nonneg
  set growth := momentumGrowth shrink momentum pull
  have wide : 0 < growth - momentum := by linarith
  have slower : growth * (1 - momentum) ≤ growth - momentum := by nlinarith
  refine le_of_sub_nonneg (nonneg_of_mul_nonneg_left (b := growth - momentum) ?_ wide)
  nlinarith

end Growth

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- A run with momentum, at rest: a place, and the running mean of its slopes. -/
structure IsMomentumRun (μ : Measure Ω) (past : Filtration ℕ space) (bound : ℝ) (noise : ℕ → Ω → ℝ)
    (shrink momentum pull kick : ℝ) (place moment : ℕ → Ω → ℝ) : Prop where
  fresh : IsFreshNoise μ past bound noise
  place_known : StronglyMeasurable[past 0] (place 0)
  moment_known : StronglyMeasurable[past 0] (moment 0)
  moment_step : ∀ time ω, moment (time + 1) ω =
    momentum * moment time ω + (1 - momentum) * (pull * place time ω + kick * noise time ω)
  place_step : ∀ time ω, place (time + 1) ω = shrink * place time ω + moment (time + 1) ω

/-- **The place and a part of the moment grow together by one factor**, with one kick. -/
theorem IsMomentumRun.lead_grows {μ : Measure Ω} {past : Filtration ℕ space} {bound : ℝ}
    {noise : ℕ → Ω → ℝ} {shrink momentum pull kick : ℝ} {place moment : ℕ → Ω → ℝ}
    (run : IsMomentumRun μ past bound noise shrink momentum pull kick place moment)
    (momentum_nonneg : 0 ≤ momentum) (momentum_lt : momentum < shrink) (shrink_le : shrink ≤ 1)
    (pull_nonneg : 0 ≤ pull) :
    let growth := momentumGrowth shrink momentum pull
    IsNoisyGrowth μ past bound noise (fun _ _ => growth)
      (fun _ _ => growth * (1 - momentum) / (growth - momentum) * kick)
      fun time ω => place time ω + momentum / (growth - momentum) * moment time ω := by
  intro growth
  have equation := momentumGrowth_root momentum_nonneg momentum_lt shrink_le pull_nonneg
  have wide : 0 < growth - momentum := sub_pos.2 (momentum_lt.trans_le
    (shrink_le_momentumGrowth momentum_nonneg momentum_lt shrink_le pull_nonneg))
  exact {
    fresh := run.fresh
    start_known := run.place_known.add (run.moment_known.const_mul _)
    growth_known := fun _ => stronglyMeasurable_const
    kick_known := fun _ => stronglyMeasurable_const
    step := fun time ω => by
      change (growth - shrink) * (growth - momentum) = growth * (1 - momentum) * pull at equation
      rw [run.place_step, run.moment_step]
      field_simp
      linear_combination -(place time ω) * equation }

/-! ### A closed case: the recipe with `β₁ = 0.9` and a coin for each batch -/

/-- The pair of the place and the moment, from the place `1` or `-1` and no moment. -/
noncomputable def coinPair (shrink momentum pull kick : ℝ) : ℕ → (ℕ → Bool) → ℝ × ℝ
  | 0 => fun faces => (coinSide 0 faces, 0)
  | time + 1 => fun faces =>
      let (place, moment) := coinPair shrink momentum pull kick time faces
      let next := momentum * moment + (1 - momentum) * (pull * place + kick * coinDraw time faces)
      (shrink * place + next, next)

theorem isMomentumRun_coinPair (shrink momentum pull kick : ℝ) :
    IsMomentumRun allCoins coinsSeen 1 coinDraw shrink momentum pull kick
      (fun time faces => (coinPair shrink momentum pull kick time faces).1)
      (fun time faces => (coinPair shrink momentum pull kick time faces).2) where
  fresh := isFreshNoise_coinDraw
  place_known := Filtration.stronglyAdapted_natural stronglyMeasurable_coinSide 0
  moment_known := stronglyMeasurable_const
  moment_step _ _ := rfl
  place_step _ _ := rfl

/-- The recipe grows with momentum: its shrink is `0.9999` and its pull `0.000302`. -/
example : 1 < momentumGrowth (9999 / 10000) (9 / 10) (302 / 10 ^ 6) :=
  (one_lt_momentumGrowth_iff (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2
    (by norm_num)

example : momentumGrowth (9999 / 10000) (9 / 10) (302 / 10 ^ 6) ≤ 9999 / 10000 + 302 / 10 ^ 6 :=
  momentumGrowth_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    ((one_lt_momentumGrowth_iff (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2
      (by norm_num)).le

example : ∃ growth > 1, ∃ kick part : ℝ, IsNoisyGrowth allCoins coinsSeen 1 coinDraw
    (fun _ _ => growth) (fun _ _ => kick) fun time faces =>
      (coinPair (9999 / 10000) (9 / 10) (302 / 10 ^ 6) (1 / 70) time faces).1 +
        part * (coinPair (9999 / 10000) (9 / 10) (302 / 10 ^ 6) (1 / 70) time faces).2 :=
  ⟨_, (one_lt_momentumGrowth_iff (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2
    (by norm_num), _, _, (isMomentumRun_coinPair _ _ _ _).lead_grows (by norm_num) (by norm_num)
      (by norm_num) (by norm_num)⟩

end Transformer.TwoBases.AdaptiveStandstill
