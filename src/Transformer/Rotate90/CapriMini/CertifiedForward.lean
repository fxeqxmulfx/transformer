module

public import Transformer.Rotate90.CapriMini.ForwardDifferenceBounds

/-!
# A checked real-arithmetic forward pass for capri-mini

The mask-92 tied input, residual writes and final readout from
`experiments/rotate90_analytic/README.md` are evaluated with outward
dyadic bounds. A successful run encloses the logits of the corresponding
real model. Intermediate arrays materialize the channel bounds once per
layer.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+} {bits : ℕ}

private theorem ofFn_forall₂ {A B : Type*} {R : A → B → Prop} {n : ℕ}
    (f : Fin n → A) (g : Fin n → B) (h : ∀ i, R (f i) (g i)) :
    List.Forall₂ R (List.ofFn f) (List.ofFn g) := by
  induction n with
  | zero => simp [List.ofFn_zero]
  | succ n ih =>
      rw [List.ofFn_succ, List.ofFn_succ]
      exact .cons (h 0) (ih _ _ fun i => h i.succ)

def normBounds (x : BoundVector pairs bits) : Option (BoundVector pairs bits) :=
  (refinedNormFrame x).map NormFrame.value

private theorem normBounds_sound {x y : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hx : x.Encloses v) (h : normBounds x = some y) : y.Encloses (rmsNorm epsilon v) := by
  cases hf : refinedNormFrame x with
  | none => simp [normBounds, hf] at h
  | some F =>
    simp only [normBounds, hf, Option.map_some, Option.some.injEq] at h
    subst y
    exact (refinedNormFrame_sound hx hf).1

def blockBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (x : BoundVector pairs bits) : Option (BoundVector pairs bits) :=
  (blockFrame A x).map (blockFrameOutput gain)

def stackBoundsFromDifference (refine : Bool) (gain : DyadicBounds bits) :
    List (BoundMatrix pairs bits) → BoundForwardDifference pairs bits → Option (BoundVector pairs bits)
  | [], D => some D.input
  | A :: rest, D => (blockFrame A D.input).bind fun F =>
    let next := if refine then D.advanceOrReset gain A F else BoundForwardDifference.start (blockFrameOutput gain F)
    stackBoundsFromDifference refine gain rest next

def stackBounds (gain : DyadicBounds bits) (As : List (BoundMatrix pairs bits)) (X : BoundVector pairs bits)
    (refine : Bool := true) :
    Option (BoundVector pairs bits) :=
  stackBoundsFromDifference refine gain As (BoundForwardDifference.start X)

/-- An explicit block result can be substituted before checking the rest of the
direct forward pass. This lets each equality use its own kernel reduction. -/
theorem stackBounds_false_cons {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {As : List (BoundMatrix pairs bits)} {X Y : BoundVector pairs bits}
    (h : blockBounds gain A X = some Y) :
    stackBounds gain (A :: As) X false = stackBounds gain As Y false := by
  unfold blockBounds at h
  cases hFrame : blockFrame A X with
  | none => simp [hFrame] at h
  | some frame =>
    simp only [hFrame, Option.map_some, Option.some.injEq] at h
    subst Y
    change (blockFrame A X).bind _ = _
    rw [hFrame]
    rfl

private theorem stackBoundsFromDifference_sound {refine : Bool} {gain : DyadicBounds bits} {α : ℝ}
    {As : List (BoundMatrix pairs bits)} {Ms : List (Channel pairs → Channel pairs → ℝ)}
    (hα : gain.Holds α)
    (hA : List.Forall₂ (fun A M => ∀ i j, (A i j).Holds (M i j)) As Ms)
    {D : BoundForwardDifference pairs bits} {y : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hD : D.Encloses v) (h : stackBoundsFromDifference refine gain As D = some y) :
    ∀ i, (y.get i).Holds (Scale.stack epsilon α Ms v i) := by
  induction hA generalizing D y v with
  | nil =>
      cases Option.some.inj h
      exact hD.1
  | @cons A M As Ms hA _ ih =>
      cases hF : blockFrame A D.input with
      | none => simp [stackBoundsFromDifference, hF] at h
      | some F =>
        have hFrame := blockFrame_sound hA hD.1 hF
        let next := if refine then D.advanceOrReset gain A F else BoundForwardDifference.start (blockFrameOutput gain F)
        have hNext : next.Encloses (Scale.block epsilon α M v) := by
          dsimp only [next]
          split
          · exact BoundForwardDifference.advanceOrReset_sound hD hα hA hFrame
          · exact BoundForwardDifference.start_sound (blockFrameOutput_sound hα hFrame)
        exact ih hNext (by simpa only [stackBoundsFromDifference, hF, Option.bind_some] using h)

def embeddingBounds (W : Coordinate pairs depth → DyadicBounds bits) (q : Token)
    (i : Channel pairs) : DyadicBounds bits := W (.inl (q, i))

def inputBounds (W : Coordinate pairs depth → DyadicBounds bits) (a b : Token) :
    BoundVector pairs bits :=
  BoundVector.ofFn fun i => (embeddingBounds W a i).add
    (if i.2 = 0 then (embeddingBounds W b (i.1, 1)).neg else embeddingBounds W b (i.1, 0))

theorem inputBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    (a b : Token) (hW : ∀ i, (W i).Holds (w i)) (i : Channel pairs) :
    ((inputBounds W a b).get i).Holds (tiedInput (embedding w) a b i) := by
  simp only [inputBounds, BoundVector.get_ofFn, tiedInput, rotate90]
  apply DyadicBounds.add_sound (hW (.inl (a, i)))
  split
  · exact DyadicBounds.neg_sound (hW (.inl (b, (i.1, 1))))
  · exact hW (.inl (b, (i.1, 0)))

def readoutBounds (W : Coordinate pairs depth → DyadicBounds bits) (H : BoundVector pairs bits)
    (q : Token) : DyadicBounds bits :=
  .sum fun i => (H.get i).mul (embeddingBounds W q i)

theorem readoutBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    {H : BoundVector pairs bits} {h : Channel pairs → ℝ} (hW : ∀ i, (W i).Holds (w i))
    (hH : H.Encloses h) (q : Token) : (readoutBounds W H q).Holds (tiedReadout (embedding w) h q) :=
  DyadicBounds.sum_sound fun i => DyadicBounds.mul_sound (hH i) (hW (.inl (q, i)))

/-- Use the same hidden coordinate on both sides of a logit gap. -/
def readoutGapBounds (W : Coordinate pairs depth → DyadicBounds bits) (H : BoundVector pairs bits)
    (q k : Token) : DyadicBounds bits :=
  DyadicBounds.dotBounds H.get fun i => (embeddingBounds W q i).add (embeddingBounds W k i).neg

theorem readoutGapBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    {H : BoundVector pairs bits} {h : Channel pairs → ℝ} (hW : ∀ i, (W i).Holds (w i))
    (hH : H.Encloses h) (q k : Token) :
    (readoutGapBounds W H q k).Holds (tiedReadout (embedding w) h q - tiedReadout (embedding w) h k) := by
  simp only [readoutGapBounds, tiedReadout, ← Finset.sum_sub_distrib, ← mul_sub]
  exact DyadicBounds.dotBounds_sound hH fun i => by
    rw [sub_eq_add_neg]
    exact DyadicBounds.add_sound (hW (.inl (q, i))) (DyadicBounds.neg_sound (hW (.inl (k, i))))

def hiddenBounds (W : Coordinate pairs depth → DyadicBounds bits) (gain : DyadicBounds bits)
    (a b : Token) (refine : Bool := true) : Option (BoundVector pairs bits) := do
  let x ← stackBounds gain (List.ofFn fun j i k => W (.inr (j, i, k))) (inputBounds W a b) refine
  normBounds x

theorem hiddenBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {H : BoundVector pairs bits} {refine : Bool} (a b : Token)
    (hW : ∀ i, (W i).Holds (w i)) (hg : gain.Holds (residualGain depth))
    (h : hiddenBounds W gain a b refine = some H) : H.Encloses (hidden w a b) := by
  let matrices : List (BoundMatrix pairs bits) := List.ofFn fun j i k => W (.inr (j, i, k))
  change (stackBounds gain matrices (inputBounds W a b) refine).bind normBounds = some H at h
  cases hs : stackBounds gain matrices (inputBounds W a b) refine with
  | none => simp [hs] at h
  | some x =>
    simp only [hs, Option.bind_some] at h
    have hmat : List.Forall₂ (fun (M : BoundMatrix pairs bits) A => ∀ i j, (M i j).Holds (A i j))
        matrices (List.ofFn (blockMatrix w)) := by
      apply ofFn_forall₂
      intro j i k
      exact hW (.inr (j, i, k))
    have hx := BoundForwardDifference.start_sound (inputBounds_sound a b hW)
    exact normBounds_sound (stackBoundsFromDifference_sound hg hmat hx hs) h

/-- The shipped W12 × 8 gain is exactly 1/4. For any paired capri-mini
shape, supply an enclosure of its real depth multiplier. -/
def logitBounds (W : Coordinate pairs depth → DyadicBounds bits) (gain : DyadicBounds bits)
    (a b : Token) : Option (Token → DyadicBounds bits) :=
  (hiddenBounds W gain a b).map (readoutBounds W)

/-- Success of the dyadic forward pass proves a bound on each actual
logit in the real mask-92 model. -/
theorem logitBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {z : Token → DyadicBounds bits} (a b : Token)
    (hW : ∀ i, (W i).Holds (w i)) (hg : gain.Holds (residualGain depth))
    (h : logitBounds W gain a b = some z) :
    ∀ q, (z q).Holds (logit w a b q) := by
  cases hH : hiddenBounds W gain a b with
  | none => simp [logitBounds, hH] at h
  | some H =>
    simp only [logitBounds, hH, Option.map_some, Option.some.injEq] at h
    subst z
    exact readoutBounds_sound hW (hiddenBounds_sound a b hW hg hH)

end Transformer.Rotate90.CapriMini.Paired
