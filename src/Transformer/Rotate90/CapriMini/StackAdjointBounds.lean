module

public import Transformer.Rotate90.CapriMini.BlockAdjointCoefficientBounds
public import Transformer.Rotate90.CapriMini.StackAdjoint

/-!
# Carry dyadic enclosures through the layer adjoints

The reverse recursion uses the recorded normalization frames and
passes back the actual last-state frame for the tied readout gradient.
Each matrix write has the same layer index as its forward block.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs : ℕ+} {bits : ℕ} {I : Type*} [DecidableEq I]

structure BoundStackAdjoint (pairs : ℕ+) (bits : ℕ) (I : Type*) where
  input : BoundVector pairs bits
  matrices : I → BoundMatrix pairs bits
  last : NormFrame pairs bits

def BoundStackAdjoint.Encloses (R : BoundStackAdjoint pairs bits I)
    (r : StackAdjoint (Channel pairs) I) (x : Channel pairs → ℝ) : Prop :=
  R.input.Encloses r.input ∧ (∀ t, (R.matrices t).Encloses (r.matrices t)) ∧ R.last.Encloses x

def stackAdjointBounds (gain : DyadicBounds bits) (A : I → BoundMatrix pairs bits)
    (finish : NormFrame pairs bits → BoundVector pairs bits) :
    List I → BoundVector pairs bits → Option (BoundStackAdjoint pairs bits I)
  | [], X => (normFrame X).map fun F => ⟨finish F, fun _ _ _ => .exact 0 bits, F⟩
  | t :: ts, X =>
    (blockFrame (A t) X).bind fun F =>
      (stackAdjointBounds gain A finish ts (blockFrameOutput gain F)).map fun later =>
        let here := refinedBlockFrameAdjoint gain (A t) F later.input
        ⟨here.input, (fun s i j =>
          (later.matrices s i j).add (if s = t then
            (here.normalized.get i).mul (here.preactivation.get j) else .exact 0 bits)), later.last⟩

theorem stackAdjointBounds_sound {gain : DyadicBounds bits} {α : ℝ}
    {A : I → BoundMatrix pairs bits} {M : I → Channel pairs → Channel pairs → ℝ}
    {finish : NormFrame pairs bits → BoundVector pairs bits}
    {f : (Channel pairs → ℝ) → Channel pairs → ℝ}
    (hα : gain.Holds α) (hA : ∀ t, (A t).Encloses (M t))
    (hf : ∀ F x, F.Encloses x → (finish F).Encloses (f x)) (layers : List I)
    {X : BoundVector pairs bits} {x : Channel pairs → ℝ}
    {R : BoundStackAdjoint pairs bits I}
    (hX : X.Encloses x) (h : stackAdjointBounds gain A finish layers X = some R) :
    R.Encloses (stackAdjoint α M f layers x) (Scale.stack epsilon α (layers.map M) x) := by
  induction layers generalizing X x R with
  | nil =>
    cases hn : normFrame X with
    | none => simp [stackAdjointBounds, hn] at h
    | some F =>
      simp [stackAdjointBounds, hn] at h
      subst R
      have hz := normFrame_sound hX hn
      exact ⟨hf F x hz, fun _ _ _ => by
        simpa only [stackAdjoint, Int.cast_zero] using DyadicBounds.exact_sound 0 bits, hz⟩
  | cons t ts ih =>
    cases hF : blockFrame (A t) X with
    | none => simp [stackAdjointBounds, hF] at h
    | some F =>
      cases hR : stackAdjointBounds gain A finish ts (blockFrameOutput gain F) with
      | none => simp [stackAdjointBounds, hF, hR] at h
      | some later =>
        simp only [stackAdjointBounds, hF, Option.bind_some, hR, Option.map_some,
          Option.some.injEq] at h
        subst R
        have hF' := blockFrame_sound (hA t) hX hF
        have hLater := ih (blockFrameOutput_sound hα hF') hR
        have hHere := refinedBlockFrameAdjoint_sound hα (hA t) hF' hLater.1
        refine ⟨hHere.1, fun s i j => ?_, hLater.2.2⟩
        apply DyadicBounds.add_sound (hLater.2.1 s i j)
        by_cases he : s = t
        · simpa only [he, ite_true] using DyadicBounds.mul_sound (hHere.2.1 i) (hHere.2.2 j)
        · simpa only [he, ite_false, Int.cast_zero] using DyadicBounds.exact_sound 0 bits

end Transformer.Rotate90.CapriMini.Paired
