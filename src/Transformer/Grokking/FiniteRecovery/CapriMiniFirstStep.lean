module

public import Transformer.Grokking.FiniteRecovery.CapriMiniDirection
public import Transformer.Rotate90.CapriMini.AdamWBounds
public import Transformer.Rotate90.CapriMini.BatchGradientBounds

/-!
# The first exact-real capri-mini update at seed 11

The seed-11 W12 × 8 trajectory starts its 120-update warmup at a rate
of 1/1000. Both groups have decay 1/10000. These enclosures use the
actual first minibatch and the first AdamW update with zero buffers.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired
open Transformer.Grokking.AdamW

structure FirstStepBox (bits : ℕ) where
  gradient : WeightBox 6 8 bits
  weights : Coordinate 6 8 → Option (DyadicBounds bits)

/-- Train the first minibatch from a supplied box for the seeded
initializer. Evaluate one interval gradient for each parameter. -/
def firstStepBox {bits : ℕ} (W : WeightBox 6 8 bits) (terms halvings : ℕ) :
    Option (FirstStepBox bits) :=
  (firstBatch fullTraining 11 11).bind fun batch =>
    (batchGradientBounds W (.rational 1 4 bits) terms halvings batch).map fun G =>
      ⟨G, fun i => initialParameterBounds (.rational 1 100000000 bits)
        (.rational 1 10000 bits) (.rational 1 1000 bits) (W i) (G i)⟩

private theorem seed11_rate_first :
    seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget 1 = 1 / 1000 := by
  norm_num [seed11Wsd, Rotate90.CapriMini.wsd, Schedule.rate, Schedule.cooldownStart, Schedule.warmup]

private theorem optimizer_start {cfg : RunConfig} {s : RunState cfg}
    (h : run cfg 0 = some s) (i : Coordinate cfg.pairs cfg.depth) :
    s.optimizer i = seededScalarState (s.weights i) := by
  unfold run initial at h
  cases hSplit : Transformer.Rotate90.SiLU.splitOrder cfg.splitSeed with
  | none => simp [hSplit] at h
  | some table =>
    cases hSampler : Transformer.Rotate90.SiLU.firstShuffle cfg.trainingSize.rows
        (cfg.trainingSeed.toNat ^^^ 0x6261746368657303) with
    | none => simp [hSplit, hSampler] at h
    | some sampler =>
      simp [hSplit, hSampler] at h
      subst s
      rfl

/-- The computed gradient and every successful first-step parameter
interval enclose the same quantities in the actual seeded training run. -/
theorem firstStepBox_sound {bits terms halvings : ℕ}
    {W : WeightBox 6 8 bits} {B : FirstStepBox bits}
    {s t : RunState seed11Wsd} (hs : run seed11Wsd 0 = some s)
    (ht : run seed11Wsd 1 = some t) (hW : W.Encloses s.weights)
    (h : firstStepBox W terms halvings = some B) :
    ∃ batch, (nextBatch 0 s).map Prod.snd = some batch ∧
      B.gradient.Encloses (batchGradient batch s.weights) ∧
      ∀ i b, B.weights i = some b → b.Holds (t.weights i) := by
  have hfirst := firstBatch_eq hs
  change (nextBatch 0 s).map Prod.snd = firstBatch fullTraining 11 11 at hfirst
  change (run seed11Wsd 0).bind (step 0) = some t at ht
  rw [hs, Option.bind_some] at ht
  unfold step at ht
  cases hb : nextBatch 0 s with
  | none => simp [hb] at ht
  | some out =>
    obtain ⟨sampler, batch⟩ := out
    have hb' : firstBatch fullTraining 11 11 = some batch := by
      simpa only [hb, Option.map_some] using hfirst.symm
    have hGain : (.rational 1 4 bits : DyadicBounds bits).Holds (residualGain 8) := by
      have he : residualGain 8 = 1 / 4 := by
        unfold residualGain
        norm_num [show Real.sqrt (16 : ℝ) = 4 by
          rw [show (16 : ℝ) = 4^2 by norm_num, Real.sqrt_sq_eq_abs, abs_of_nonneg (by norm_num)]]
      rw [he]
      simpa using DyadicBounds.rational_sound 1 4 (by decide) bits
    unfold firstStepBox at h
    rw [hb', Option.bind_some] at h
    cases hg : batchGradientBounds W (.rational 1 4 bits) terms halvings batch with
    | none => rw [hg, Option.map_none] at h; cases h
    | some G =>
      rw [hg, Option.map_some, Option.some.injEq] at h
      subst B
      have hG := batchGradientBounds_sound hW hGain hg
      refine ⟨batch, rfl, hG, ?_⟩
      intro i b hi
      simp only [hb, Option.pure_def] at ht
      change (some (sampler, batch)).bind _ = some t at ht
      rw [Option.bind_some, Option.some.injEq] at ht
      subst t
      change b.Holds (scalarNativeStep seed11Wsd.adamw.beta1 seed11Wsd.adamw.beta2
        seed11Wsd.adamw.epsilon _ (seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate
          seed11Wsd.budget 1) (s.optimizer i) (batchGradient batch s.weights i)).parameter
      rw [seed11_rate_first, optimizer_start hs i]
      have he : (DyadicBounds.rational 1 100000000 bits).Holds ((1 : ℝ) / 100000000) := by
        simpa using DyadicBounds.rational_sound 1 100000000 (by decide) bits
      have hd : (DyadicBounds.rational 1 10000 bits).Holds ((1 : ℝ) / 10000) := by
        simpa using DyadicBounds.rational_sound 1 10000 (by decide) bits
      have hr : (DyadicBounds.rational 1 1000 bits).Holds ((1 : ℝ) / 1000) := by
        simpa using DyadicBounds.rational_sound 1 1000 (by decide) bits
      have hUpdate := initialParameterBounds_sound (b1 := 9/10) (b2 := 95/100)
        (by norm_num) (by norm_num) (by norm_num) he hd hr (hW i) (hG i) hi
      cases i <;> exact hUpdate

/-- Specialization without an input enclosure hypothesis, using the
total checked initializer. -/
theorem seed11_firstStepBox_sound {bits logTerms expTerms halvings : ℕ}
    {B : FirstStepBox bits} {s t : RunState seed11Wsd}
    (hbits : 24 ≤ bits) (hs : run seed11Wsd 0 = some s) (ht : run seed11Wsd 1 = some t)
    (h : firstStepBox (initialWeightBox bits logTerms 11) expTerms halvings = some B) :
    ∀ i b, B.weights i = some b → b.Holds (t.weights i) :=
  (firstStepBox_sound hs ht (initial_run_bounds hbits hs) h).choose_spec.2.2

/-- The same enclosure expressed at the unique total state at update one. -/
theorem seed11_stateAt_one_bounds {bits logTerms expTerms halvings : ℕ}
    {B : FirstStepBox bits} (hbits : 24 ≤ bits)
    (h : firstStepBox (initialWeightBox bits logTerms 11) expTerms halvings = some B) :
    ∀ i b, B.weights i = some b → b.Holds ((stateAt seed11Wsd 1).weights i) :=
  seed11_firstStepBox_sound hbits (run_eq_stateAt _ 0) (run_eq_stateAt _ 1) h

end Transformer.Grokking.FiniteRecovery.CapriMini
