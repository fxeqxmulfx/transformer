module

public import Transformer.Rotate90.CapriMicro.RowGradientNegation
public import Transformer.Rotate90.CapriMicro.DivisionCycleSteering

/-!
# Sign reversal of the exact and frozen AdamW updates

Source: `review/flat_spectrum.md`, *A positive rate in the opposite adaptive
direction*. Reversing the weights and the first buffer reverses the
adaptive direction. The second buffer, clock, table and sampler agree.
The same identity holds after passing to the frozen periodic buffers.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW

/-- The arithmetic mean over a scheduled batch is odd in the packed
weights, with the actual RMS epsilon and zero-gate convention. -/
theorem divisionBatchGradient_neg (eps : ℝ) (w : Weights 8 16 4) (b : List (Fin 9312)) :
    divisionBatchGradient eps (-w) b = -divisionBatchGradient eps w b := by
  let input (slot : Fin 9312) (v : Weights 8 16 4) (i : Coordinate 8 16 4) :=
    let (a, b) := Reference.operands slot
    CapriNorm.WithEpsilon.rowGradient eps v a b (division97Label a b) i
  funext i
  have h (slot : Fin 9312) : input slot (-w) i = -input slot w i := by
    simp only [input, CapriNorm.WithEpsilon.rowGradient_neg, Pi.neg_apply]
  change (b.map fun slot => input slot (-w) i).sum / (b.length : ℝ) =
    -((b.map fun slot => input slot w i).sum / (b.length : ℝ))
  simp only [h]
  have hs : (b.map fun slot => -input slot w i).sum = -(b.map fun slot => input slot w i).sum := by
    induction b with
    | nil => simp
    | cons q b ih => simp only [List.map_cons, List.sum_cons, ih, neg_add]
  rw [hs, neg_div]

theorem divisionBatchNonzeroPreactivations_neg_iff (w : Weights 8 16 4) (b : List (Fin 9312)) :
    divisionBatchNonzeroPreactivations (-w) b ↔ divisionBatchNonzeroPreactivations w b := by
  simp only [divisionBatchNonzeroPreactivations, CapriNorm.reluPreactivation_neg]

/-- Reflecting a checkpoint preserves continuity of every scheduled
batch gradient at that checkpoint. -/
theorem continuousAt_divisionBatchGradient_neg_iff (eps : ℝ) (w : Weights 8 16 4)
    (b : List (Fin 9312)) :
    ContinuousAt (fun v => divisionBatchGradient eps v b) (-w) ↔
      ContinuousAt (fun v => divisionBatchGradient eps v b) w := by
  let g (v : Weights 8 16 4) := divisionBatchGradient eps v b
  have hmap (v : Weights 8 16 4) (h : ContinuousAt g v) : ContinuousAt g (-v) := by
    have hneg : ContinuousAt (fun a : Weights 8 16 4 => -a) (-v) :=
      continuous_neg.continuousAt
    have h' : ContinuousAt g (-(-v)) := by rw [neg_neg]; exact h
    have hg : ContinuousAt (fun a => -g (-a)) (-v) := (h'.comp hneg).neg
    have he : (fun a => -g (-a)) = g := by
      funext a
      change -divisionBatchGradient eps (-a) b = _
      rw [divisionBatchGradient_neg, neg_neg]
    rwa [he] at hg
  exact ⟨fun h => by simpa only [neg_neg] using hmap (-w) h, hmap w⟩

private theorem nextBufferDirection_neg (b₁ b₂ eps m v g : ℝ) (t : ℕ) :
    nextBufferDirection b₁ b₂ eps (-m) v (-g) t = -nextBufferDirection b₁ b₂ eps m v g t := by
  simp only [nextBufferDirection, neg_sq, mul_neg, ← neg_add, neg_div]

private theorem scalarNativeStep_neg (b₁ b₂ eps decay rate : ℝ) (s : ScalarState) (gradient : ℝ) :
    scalarNativeStep b₁ b₂ eps decay rate (s.rescale (-1)) (-gradient) =
      (scalarNativeStep b₁ b₂ eps decay rate s gradient).rescale (-1) := by
  have hu (u : ScalarState) : u.rescale (-1) = ⟨-u.parameter, -u.moment, u.variance, u.clock⟩ := by
    simp only [ScalarState.rescale, neg_one_mul, div_neg, div_one, neg_sq, one_pow]
  rw [hu s, hu (scalarNativeStep b₁ b₂ eps decay rate s gradient)]
  simp only [scalarNativeStep, nextBufferDirection_neg, neg_sq]
  congr 1 <;> ring

/-- Reflection commutes with the actual state update at every clock.
This is an identity on the exact sampler, first and second moments,
bias clock and weights of the native recurrence. -/
theorem divisionAdamWStepWithRate_rescale_neg (rate : ℝ) (completed : ℕ)
    (s : DivisionAdamWState) :
    divisionAdamWStepWithRate rate completed (s.rescale (-1)) =
      (divisionAdamWStepWithRate rate completed s).map (DivisionAdamWState.rescale (-1)) := by
  obtain ⟨⟨sampler, batch⟩, hb⟩ :=
    CapriMini.scheduledBatch_total CapriMini.fullTraining completed s.table s.sampler
  have hflip : CapriMini.scheduledBatch CapriMini.fullTraining completed
      (s.rescale (-1)).table (s.rescale (-1)).sampler = some (sampler, batch) := hb
  rw [divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hflip,
    divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hb]
  have hw : (s.rescale (-1)).weights = -s.weights := by
    rw [DivisionAdamWState.weights_rescale]
    funext i
    simp only [neg_one_mul, Pi.neg_apply]
  simp only [Option.map_some, hw, divisionBatchGradient_neg, Pi.neg_apply]
  simp only [DivisionAdamWState.rescale, scalarNativeStep_neg]

private theorem momentAt_neg (beta : ℝ) (g : ℕ → ℝ) (m : ℝ) (n : ℕ) :
    momentAt beta (fun t => -g t) (-m) n = -momentAt beta g m n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [momentAt, ih, mul_neg, neg_add]

private theorem periodicMoment_neg_input (beta : ℝ) (p : ℕ) (g : ℕ → ℝ) (n : ℕ) :
    periodicMoment beta p (fun t => -g t) n = -periodicMoment beta p g n := by
  have hm : momentAt beta (fun t => -g t) 0 p = -momentAt beta g 0 p := by
    simpa only [neg_zero] using momentAt_neg beta g 0 p
  unfold periodicMoment
  rw [hm, neg_div, momentAt_neg]

/-- Frozen directions are odd in the weights at each actual batch phase.
The second moment is unchanged, even when it vanishes. -/
theorem divisionFrozenCycleDirection_neg (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (i : Coordinate 8 16 4) (r : ℕ) :
    divisionFrozenCycleDirection (-w) p batch i r = -divisionFrozenCycleDirection w p batch i r := by
  unfold divisionFrozenCycleDirection periodicDirection
  simp only [divisionBatchGradient_neg, Pi.neg_apply, periodicMoment_neg_input, neg_sq, neg_div]

theorem divisionFrozenPhaseStep_neg (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : ℕ) (rate : ℝ) :
    divisionFrozenPhaseStep (-w) p batch r rate = -divisionFrozenPhaseStep w p batch r rate := by
  funext i
  simp only [divisionFrozenPhaseStep, divisionFrozenCycleDirection_neg, Pi.neg_apply, mul_neg, neg_sub_neg]
  ring

/-- With the native decay of 0.01, a positive rate of 200 realizes
the reflection of a move along the opposite adaptive direction. -/
theorem divisionFrozenPhaseStep_reflected_twoHundred (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : ℕ) :
    -divisionFrozenPhaseStep w p batch r 200 =
      w + (200 : ℝ) • (fun i => divisionFrozenCycleDirection w p batch i r) := by
  funext i
  change -((1 - 200 / 100) * w i - 200 * divisionFrozenCycleDirection w p batch i r) =
    w i + 200 * divisionFrozenCycleDirection w p batch i r
  ring

/-- The reflected weights after any exact native update, with the
radial coefficient and adaptive term expressed in the other sign. -/
theorem divisionAdamWContinuation_neg_weights_succ
    {seed : UInt32} {rate : ℕ → ℝ} {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t)) (t : ℕ) :
    -(state (t + 1)).weights = (fun i => (rate t / 100 - 1) * (state t).weights i +
      rate t * divisionNativeDirection (state t) t i) := by
  funext i
  rw [Pi.neg_apply, divisionAdamW_weight_succ hpath]
  ring

/-- At rate 200 the reflected weights keep the original radial
coefficient and move along the opposite adaptive direction. -/
theorem divisionAdamWContinuation_neg_weights_of_rate_twoHundred
    {seed : UInt32} {rate : ℕ → ℝ} {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    {t : ℕ} (hrate : rate t = 200) :
    -(state (t + 1)).weights =
      (fun i => (state t).weights i + 200 * divisionNativeDirection (state t) t i) := by
  have h := divisionAdamWContinuation_neg_weights_succ hpath t
  rw [h, hrate]
  norm_num

/-- The opposite move has the same logits as the actual native update
at the positive rate 200. -/
theorem divisionAdamWContinuation_logits_of_rate_twoHundred
    {seed : UInt32} {rate : ℕ → ℝ} {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    {t : ℕ} (hrate : rate t = 200) :
    CapriNorm.logits (state (t + 1)).weights =
      CapriNorm.logits (fun i => (state t).weights i + 200 * divisionNativeDirection (state t) t i) := by
  rw [← divisionAdamWContinuation_neg_weights_of_rate_twoHundred hpath hrate, CapriNorm.logits_neg]

example (s : DivisionAdamWState) :=
  divisionAdamWStepWithRate_rescale_neg 200 2000 s

end Transformer.Rotate90.CapriMicro
