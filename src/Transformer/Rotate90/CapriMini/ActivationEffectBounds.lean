module

public import Transformer.Rotate90.CapriMini.ForwardDifferenceBounds

/-! # Separate the activation and weight contributions to a cotangent difference -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Matrix

variable {pairs : ℕ+} {bits : ℕ}

/-- Keep the common reciprocal RMS outside both cotangent contributions. -/
structure BoundActivationEffect (pairs : ℕ+) (bits : ℕ) where
  linear : BlockCoefficientColumns pairs bits
  remainder : BoundVector pairs bits
  scale : DyadicBounds bits

def BoundActivationEffect.Encloses (E : BoundActivationEffect pairs bits) (dx du : Channel pairs → ℝ) : Prop :=
  ∃ (M : Matrix (Channel pairs) (Channel pairs) ℝ) (r : Channel pairs → ℝ) (s : ℝ),
    E.linear.Encloses M ∧ E.remainder.Encloses r ∧ E.scale.Holds s ∧ du = s • (M.mulVec dx + r)

def BoundActivationEffect.withReference (E : BoundActivationEffect pairs bits)
    (D : BoundForwardDifference pairs bits) (U₀ : BoundVector pairs bits) : BoundVector pairs bits :=
  let accumulated := differenceSumBounds (D.terms.map fun t => (E.linear.mul t.1, t.2))
  .ofFn fun j => (U₀.get j).add (E.scale.mul ((accumulated.get j).add (E.remainder.get j)))

theorem BoundActivationEffect.withReference_sound {E : BoundActivationEffect pairs bits}
    {D : BoundForwardDifference pairs bits} {U₀ : BoundVector pairs bits} {x c u u₀ : Channel pairs → ℝ}
    (hD : D.EnclosesAt x c) (hE : E.Encloses (x - c) (u - u₀)) (hU : U₀.Encloses u₀) :
    (E.withReference D U₀).Encloses u := by
  obtain ⟨_, ts, _, hTerms, hDifference⟩ := hD
  obtain ⟨M, r, s, hM, hr, hs, hu⟩ := hE
  have hTransported := differenceSumBounds_sound (transportTerms_sound hM hTerms)
  rw [differenceSum_transport, ← hDifference] at hTransported
  intro j
  have hj := congrFun hu j
  simp only [Pi.sub_apply, Pi.smul_apply, Pi.add_apply, smul_eq_mul] at hj
  rw [sub_eq_iff_eq_add, add_comm _ (u₀ j)] at hj
  rw [withReference, BoundVector.get_ofFn, hj]
  exact DyadicBounds.add_sound (hU j) (DyadicBounds.mul_sound hs (DyadicBounds.add_sound (hTransported j) (hr j)))

example :
    let X : BoundVector 1 40 := .ofFn fun _ => .exact 1 40
    let D := BoundForwardDifference.start X
    let E : BoundActivationEffect 1 40 := ⟨.identity 1 40, .ofFn fun _ => .exact 0 40, .exact 1 40⟩
    (E.withReference D D.center).Encloses (fun _ => 1) := by
  let X : BoundVector 1 40 := .ofFn fun _ => .exact 1 40
  let D := BoundForwardDifference.start X
  let E : BoundActivationEffect 1 40 := ⟨.identity 1 40, .ofFn fun _ => .exact 0 40, .exact 1 40⟩
  let x : Channel 1 → ℝ := fun _ => 1
  let c := midpointActivation X
  have hOne : (DyadicBounds.exact 1 40).Holds (1 : ℝ) := by
    simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 40
  have hX : X.Encloses x := fun j => by simpa only [X, x, BoundVector.get_ofFn] using hOne
  have hD : D.EnclosesAt x c := BoundForwardDifference.start_paired_sound hX
  have hZero : E.remainder.Encloses 0 := fun j => by
    simpa only [E, BoundVector.get_ofFn, Pi.zero_apply, Int.cast_zero] using DyadicBounds.exact_sound 0 40
  have hE : E.Encloses (x - c) (x - c) :=
    ⟨1, 0, 1, BlockCoefficientColumns.identity_sound 1 40, hZero, hOne, by
      simp only [Matrix.one_mulVec, add_zero, one_smul]⟩
  exact BoundActivationEffect.withReference_sound hD hE hD.2.choose_spec.1

end Transformer.Rotate90.CapriMini.Paired
