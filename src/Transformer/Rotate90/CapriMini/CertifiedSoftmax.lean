module

public import Transformer.Rotate90.CapriMini.AdamWBounds
public import Transformer.Rotate90.CapriMini.CertifiedForward
public import Transformer.Rotate90.CapriMini.InitialStateBounds
public import Transformer.Rotate90.CapriMini.SoftmaxBounds

/-!
# Checked probabilities for the first capri-mini minibatch

The starting-box theorem and the mask-92 forward checker now apply
on the same dyadic grid. Each row uses the current tied weight box,
its two operands, and the full 97-class softmax.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

/-- The grid point used to center a row before evaluating its exponentials. -/
def logitShift {bits : ℕ} (row : Vector (DyadicBounds bits) 97) : ℤ :=
  row.toArray.foldl (fun m x => max m x.hi) (row.get 0).hi

/-- Subtract the same grid point from every logit enclosure. -/
def shiftedLogitsBy {bits : ℕ} (z : Token → DyadicBounds bits) (k : ℤ) :
    Vector (DyadicBounds bits) 97 :=
  Vector.ofFn fun i => (z i).add (DyadicBounds.point k bits).neg

theorem shiftedLogitsBy_sound {bits : ℕ} {Z : Token → DyadicBounds bits}
    {z : Token → ℝ} (hz : ∀ q, (Z q).Holds (z q)) (k : ℤ) (q : Token) :
    ((shiftedLogitsBy Z k).get q).Holds (z q - (k : ℝ) / (DyadicBounds.scaleAt bits : ℝ)) := by
  simpa only [shiftedLogitsBy, Vector.get_ofFn, sub_eq_add_neg] using
    DyadicBounds.add_sound (hz q) (DyadicBounds.neg_sound (DyadicBounds.point_sound k))

def shiftedLogits {bits : ℕ} (z : Token → DyadicBounds bits) : Vector (DyadicBounds bits) 97 :=
  shiftedLogitsBy z (logitShift (Vector.ofFn z))

def shiftedSoftmaxBounds {bits : ℕ} (z : Token → DyadicBounds bits) (terms halvings : ℕ) :
    Option (Vector (DyadicBounds bits) 97) :=
  softmaxBounds (shiftedLogits z) terms halvings

theorem shiftedSoftmaxBounds_sound {bits terms halvings : ℕ} {Z : Token → DyadicBounds bits}
    {z : Token → ℝ} {P : Vector (DyadicBounds bits) 97} (hz : ∀ i, (Z i).Holds (z i))
    (h : shiftedSoftmaxBounds Z terms halvings = some P) (i : Token) :
    (P.get i).Holds (Real.exp (z i) / ∑ j, Real.exp (z j)) := by
  let k := logitShift (Vector.ofFn Z)
  exact softmaxBounds_shift_sound (z := z) (shiftedLogitsBy_sound hz k) h i

/-- Enclose the logit row, subtract a common grid point, and compute
the corresponding full-vocabulary probabilities. -/
def rowProbabilityBounds {pairs depth : ℕ+} {bits : ℕ}
    (W : Paired.Coordinate pairs depth → DyadicBounds bits) (gain : DyadicBounds bits)
    (a b : Token) (terms halvings : ℕ) : Option (Vector (DyadicBounds bits) 97) :=
  (Paired.logitBounds W gain a b).bind fun z => shiftedSoftmaxBounds z terms halvings

theorem rowProbabilityBounds_sound {pairs depth : ℕ+} {bits terms halvings : ℕ}
    {W : Paired.Coordinate pairs depth → DyadicBounds bits} {w : Paired.Weights pairs depth}
    {gain : DyadicBounds bits} {P : Vector (DyadicBounds bits) 97} (a b : Token)
    (hW : ∀ i, (W i).Holds (w i)) (hg : gain.Holds (residualGain depth))
    (h : rowProbabilityBounds W gain a b terms halvings = some P) (i : Token) :
    (P.get i).Holds
      (Real.exp (Paired.logit w a b i) / ∑ j, Real.exp (Paired.logit w a b j)) := by
  unfold rowProbabilityBounds at h
  cases hz : Paired.logitBounds W gain a b with
  | none => simp [hz] at h
  | some z =>
    rw [hz, Option.bind_some] at h
    exact shiftedSoftmaxBounds_sound (Paired.logitBounds_sound a b hW hg hz) h i

/-- The actual initial batch slots, using the same SplitMix64 calls
and slot translation as the real recurrence. -/
def firstBatch (size : TrainingSize) (splitSeed trainingSeed : UInt32) :
    Option (List (Fin 9312)) := do
  let table ← Reference.splitOrder splitSeed
  let sampler ← Reference.firstShuffle size.rows (trainingSeed.toNat ^^^ 0x6261746368657303)
  return batchSlots size table sampler 0

theorem firstBatch_eq {cfg : RunConfig} {s : RunState cfg} (hs : run cfg 0 = some s) :
    (nextBatch 0 s).map Prod.snd = firstBatch cfg.trainingSize cfg.splitSeed cfg.trainingSeed := by
  unfold run initial at hs
  cases ht : Reference.splitOrder cfg.splitSeed with
  | none => simp [ht] at hs
  | some table =>
    cases hi : Reference.firstShuffle cfg.trainingSize.rows
        (cfg.trainingSeed.toNat ^^^ 0x6261746368657303) with
    | none => simp [ht, hi] at hs
    | some sampler =>
      simp [ht, hi] at hs
      subst s
      simp [firstBatch, nextBatch, scheduledBatch, ht, hi]

/-- The shift and range checks applied to any row of the exact initial model. -/
theorem initialProbabilityBounds_sound {cfg : RunConfig} {s : RunState cfg}
    {bits logTerms expTerms halvings : ℕ} {gain : DyadicBounds bits}
    {P : Vector (DyadicBounds bits) 97} {slot : Fin 9312}
    (hbits : 24 ≤ bits) (hs : run cfg 0 = some s) (hg : gain.Holds (residualGain cfg.depth))
    (h : rowProbabilityBounds (pairs := cfg.pairs) (depth := cfg.depth)
      (initialWeightBox bits logTerms cfg.trainingSeed)
      gain (Reference.operands slot).1 (Reference.operands slot).2 expTerms halvings = some P)
    (i : Token) :
    (P.get i).Holds (Real.exp (Paired.logit s.weights (Reference.operands slot).1 (Reference.operands slot).2 i) /
      ∑ j, Real.exp (Paired.logit s.weights (Reference.operands slot).1 (Reference.operands slot).2 j)) :=
  rowProbabilityBounds_sound _ _ (initial_run_bounds hbits hs) hg h i

example (s : RunState (w12x8 11)) (h : run (w12x8 11) 0 = some s) :
    (nextBatch 0 s).map Prod.snd = firstBatch fullTraining 11 11 :=
  firstBatch_eq h

end Transformer.Rotate90.CapriMini
