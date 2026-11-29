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

def stackBoundsFromDifference (gain : DyadicBounds bits) :
    List (BoundMatrix pairs bits) → BoundForwardDifference pairs bits → Option (BoundVector pairs bits)
  | [], D => some D.input
  | A :: rest, D => (blockFrame A D.input).bind fun F =>
    stackBoundsFromDifference gain rest (D.advanceOrReset gain A F)

def stackBounds (gain : DyadicBounds bits) (As : List (BoundMatrix pairs bits)) (X : BoundVector pairs bits) :
    Option (BoundVector pairs bits) :=
  stackBoundsFromDifference gain As (BoundForwardDifference.start X)

private theorem stackBoundsFromDifference_sound {gain : DyadicBounds bits} {α : ℝ}
    {As : List (BoundMatrix pairs bits)} {Ms : List (Channel pairs → Channel pairs → ℝ)}
    (hα : gain.Holds α)
    (hA : List.Forall₂ (fun A M => ∀ i j, (A i j).Holds (M i j)) As Ms)
    {D : BoundForwardDifference pairs bits} {y : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hD : D.Encloses v) (h : stackBoundsFromDifference gain As D = some y) :
    ∀ i, (y.get i).Holds (Scale.stack epsilon α Ms v i) := by
  induction hA generalizing D y v with
  | nil =>
      cases Option.some.inj h
      exact hD.1
  | @cons A M As Ms hA _ ih =>
      cases hF : blockFrame A D.input with
      | none => simp [stackBoundsFromDifference, hF] at h
      | some F =>
        apply ih (D := D.advanceOrReset gain A F)
          (BoundForwardDifference.advanceOrReset_sound hD hα hA (blockFrame_sound hA hD.1 hF))
        simpa only [stackBoundsFromDifference, hF, Option.bind_some] using h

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

/-- The shipped W12 × 8 gain is exactly 1/4. For any paired capri-mini
shape, supply an enclosure of its real depth multiplier. -/
def logitBounds (W : Coordinate pairs depth → DyadicBounds bits) (gain : DyadicBounds bits)
    (a b : Token) : Option (Token → DyadicBounds bits) := do
  let x ← stackBounds gain (List.ofFn fun j i k => W (.inr (j, i, k))) (inputBounds W a b)
  let h ← normBounds x
  return readoutBounds W h

/-- Success of the dyadic forward pass proves a bound on each actual
logit in the real mask-92 model. -/
theorem logitBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {z : Token → DyadicBounds bits} (a b : Token)
    (hW : ∀ i, (W i).Holds (w i)) (hg : gain.Holds (residualGain depth))
    (h : logitBounds W gain a b = some z) :
    ∀ q, (z q).Holds (logit w a b q) := by
  unfold logitBounds at h
  let matrices : List (BoundMatrix pairs bits) := List.ofFn fun j i k => W (.inr (j, i, k))
  cases hs : stackBounds gain matrices (inputBounds W a b) with
  | none => simp [matrices, hs] at h
  | some x =>
    change (stackBounds gain matrices (inputBounds W a b)).bind _ = some z at h
    rw [hs] at h
    change (normBounds x).bind (fun f => some (readoutBounds W f)) = some z at h
    cases hf : normBounds x with
    | none => simp [hf] at h
    | some f =>
      rw [hf] at h
      change some (readoutBounds W f) = some z at h
      injection h with heq
      subst z
      have hmat : List.Forall₂ (fun (M : BoundMatrix pairs bits) A => ∀ i j, (M i j).Holds (A i j))
          matrices (List.ofFn (blockMatrix w)) := by
        apply ofFn_forall₂
        intro j i k
        exact hW (.inr (j, i, k))
      have hx := BoundForwardDifference.start_sound (inputBounds_sound a b hW)
      have hn := normBounds_sound (stackBoundsFromDifference_sound hg hmat hx hs) hf
      exact readoutBounds_sound hW hn

end Transformer.Rotate90.CapriMini.Paired
