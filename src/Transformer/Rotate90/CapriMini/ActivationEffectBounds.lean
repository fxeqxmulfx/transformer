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
  let accumulated := differenceSumBounds (D.terms.map fun t => (E.linear.mulForDifference t.1, t.2))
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

def BoundActivationEffect.throughBlock (E : BoundActivationEffect pairs bits) (B : BlockTransportBounds pairs bits) :
    BoundActivationEffect pairs bits :=
  let shift := (E.linear.mulForDifference B.forcingMap).applyForDifference B.forcing
  ⟨E.linear.mulForDifference B.transport, .ofFn fun j => (E.remainder.get j).add (shift.get j), E.scale⟩

theorem BoundActivationEffect.throughBlock_sound {E : BoundActivationEffect pairs bits}
    {B : BlockTransportBounds pairs bits} {dx dy du : Channel pairs → ℝ}
    (hB : B.EnclosesDifference dx dy) (hE : E.Encloses dy du) :
    (E.throughBlock B).Encloses dx du := by
  obtain ⟨T, F, f, hT, hF, hf, hy⟩ := hB
  obtain ⟨M, r, s, hM, hr, hs, hu⟩ := hE
  refine ⟨M * T, r + (M * F).mulVec f, s, BlockCoefficientColumns.mulForDifference_sound hM hT, ?_, hs, ?_⟩
  · intro j
    simp only [throughBlock, BoundVector.get_ofFn, Pi.add_apply]
    exact DyadicBounds.add_sound (hr j)
      (BlockCoefficientColumns.applyForDifference_sound (BlockCoefficientColumns.mulForDifference_sound hM hF) hf j)
  · rw [hu, hy, Matrix.mulVec_add, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
    congr 1
    abel

theorem combine_scaled_activation_effect {C : Type*} [Fintype C]
    {dx du r f : C → ℝ} {J U X : Matrix C C ℝ} {s : ℝ} (hu : du = s • (J.mulVec dx + r)) :
    U.mulVec du + X.mulVec dx + f = (X + s • (U * J)).mulVec dx + (s • U.mulVec r + f) := by
  rw [hu, Matrix.mulVec_smul, Matrix.mulVec_add, Matrix.mulVec_mulVec, Matrix.add_mulVec, Matrix.smul_mulVec, smul_add]
  abel

def BoundActivationEffect.ofDifference (U U₀ : BoundVector pairs bits) : BoundActivationEffect pairs bits :=
  ⟨.ofFn fun _ _ => .exact 0 bits, .ofFn fun j => (U.get j).add (U₀.get j).neg, .exact 1 bits⟩

theorem BoundActivationEffect.ofDifference_sound {U U₀ : BoundVector pairs bits} {dx u u₀ : Channel pairs → ℝ}
    (hU : U.Encloses u) (hU₀ : U₀.Encloses u₀) : (ofDifference U U₀).Encloses dx (u - u₀) := by
  refine ⟨0, u - u₀, 1, ?_, ?_, ?_, ?_⟩
  · intro i j
    simpa only [ofDifference, BlockCoefficientColumns.get_ofFn, Matrix.zero_apply, Int.cast_zero]
      using DyadicBounds.exact_sound 0 bits
  · intro j
    simp only [ofDifference, BoundVector.get_ofFn, Pi.sub_apply, sub_eq_add_neg]
    exact DyadicBounds.add_sound (hU j) (DyadicBounds.neg_sound (hU₀ j))
  · simpa only [ofDifference, Int.cast_one] using DyadicBounds.exact_sound 1 bits
  · simp only [Matrix.zero_mulVec, zero_add, one_smul]

/-- The reference is available even when a gate prevents a signed effect. -/
structure BoundAdjointReference (pairs : ℕ+) (bits : ℕ) where
  value : BoundVector pairs bits
  effect : Option (BoundActivationEffect pairs bits)

def BoundAdjointReference.Encloses (R : BoundAdjointReference pairs bits) (dx u u₀ : Channel pairs → ℝ) : Prop :=
  R.value.Encloses u₀ ∧ ∀ E, R.effect = some E → E.Encloses dx (u - u₀)

def BoundAdjointReference.throughBlock (R : BoundAdjointReference pairs bits) (B : BlockTransportBounds pairs bits) :
    BoundAdjointReference pairs bits :=
  {R with effect := R.effect.map (·.throughBlock B)}

theorem BoundAdjointReference.throughBlock_sound {R : BoundAdjointReference pairs bits}
    {B : BlockTransportBounds pairs bits} {dx dy u u₀ : Channel pairs → ℝ}
    (hB : B.EnclosesDifference dx dy) (hR : R.Encloses dy u u₀) :
    (R.throughBlock B).Encloses dx u u₀ := by
  refine ⟨hR.1, fun E hE => ?_⟩
  cases h : R.effect with
  | none => simp [throughBlock, h] at hE
  | some S =>
    simp only [throughBlock, h, Option.map_some, Option.some.injEq] at hE
    subst E
    exact BoundActivationEffect.throughBlock_sound hB (hR.2 S h)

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
