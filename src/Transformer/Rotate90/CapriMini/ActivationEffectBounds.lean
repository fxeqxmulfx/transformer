module

public import Transformer.Rotate90.CapriMini.ForwardDifferenceBounds
public import Transformer.Rotate90.CapriMini.BlockWeightOffsetBounds
public import Transformer.Rotate90.CapriMini.ReadoutWeightOffsetBounds

/-! # Separate the activation and weight contributions to a cotangent difference -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Matrix

variable {pairs : ℕ+} {bits : ℕ}

/-- Keep the common reciprocal RMS outside both cotangent contributions. -/
structure BoundActivationEffect (pairs : ℕ+) (bits : ℕ) where
  linear : BlockCoefficientColumns pairs bits
  remainder : BoundCotangentRemainder pairs bits
  scale : DyadicBounds bits
  weightTerms : List (BoundBlockWeightOffset pairs bits)

def BoundActivationEffect.Encloses (E : BoundActivationEffect pairs bits) (dx du : Channel pairs → ℝ) : Prop :=
  ∃ (M : Matrix (Channel pairs) (Channel pairs) ℝ) (r : Channel pairs → ℝ) (s : ℝ)
      (weights : List (BlockWeightOffset pairs)),
    E.linear.Encloses M ∧ E.remainder.Encloses r ∧ E.scale.Holds s ∧
    List.Forall₂ BoundBlockWeightOffset.Encloses E.weightTerms weights ∧
    du = s • (M.mulVec dx + (r + blockWeightOffsetSum weights))

def BoundActivationEffect.withReference (E : BoundActivationEffect pairs bits)
    (D : BoundForwardDifference pairs bits) (U₀ : BoundVector pairs bits) : BoundVector pairs bits :=
  let accumulated := differenceSumBounds (D.terms.map fun t => (E.linear.mulForDifference t.1, t.2))
  let weights := blockWeightOffsetSumBounds E.weightTerms
  let remainder := E.remainder.evaluate
  .ofFn fun j => (U₀.get j).add (E.scale.mul ((accumulated.get j).add ((remainder.get j).add (weights.get j))))

/-- Check the contribution of each signed forward term before summing and
combining it with the separately checked readout remainder. -/
theorem BoundActivationEffect.withReference_of_stages
    {E : BoundActivationEffect pairs bits} {D : BoundForwardDifference pairs bits}
    {U₀ R : BoundVector pairs bits} {values : List (BoundVector pairs bits)}
    (hValues : D.terms.map (fun t => (E.linear.mulForDifference t.1).applyForDifference t.2) = values)
    (hRemainder : E.remainder.evaluate = R) :
    E.withReference D U₀ =
      let acc := values.foldr (fun v acc => BoundVector.ofFn fun i => (v.get i).add (acc.get i))
        (BoundVector.ofFn fun _ => .exact 0 bits)
      let weights := blockWeightOffsetSumBounds E.weightTerms
      .ofFn fun j => (U₀.get j).add (E.scale.mul ((acc.get j).add ((R.get j).add (weights.get j)))) := by
  have sumValues (ts : List (BoundDifferenceTerm pairs bits)) :
      differenceSumBounds ts =
        (ts.map fun t => t.1.applyForDifference t.2).foldr
          (fun v acc => BoundVector.ofFn fun i => (v.get i).add (acc.get i))
          (BoundVector.ofFn fun _ => .exact 0 bits) := by
    unfold differenceSumBounds
    induction ts with
    | nil => rfl
    | cons t ts ih => simp only [List.foldr_cons, List.map_cons, ih]
  have hMapped : ((D.terms.map fun t => (E.linear.mulForDifference t.1, t.2)).map
      fun t => t.1.applyForDifference t.2) = values := by
    rw [List.map_map]
    exact hValues
  rw [withReference, sumValues, hMapped, hRemainder]

theorem BoundActivationEffect.withReference_sound {E : BoundActivationEffect pairs bits}
    {D : BoundForwardDifference pairs bits} {U₀ : BoundVector pairs bits} {x c u u₀ : Channel pairs → ℝ}
    (hD : D.EnclosesAt x c) (hE : E.Encloses (x - c) (u - u₀)) (hU : U₀.Encloses u₀) :
    (E.withReference D U₀).Encloses u := by
  obtain ⟨_, ts, _, hTerms, hDifference⟩ := hD
  obtain ⟨M, r, s, weights, hM, hr, hs, hWeights, hu⟩ := hE
  have hTransported := differenceSumBounds_sound (transportTerms_sound hM hTerms)
  have hWeightSum := blockWeightOffsetSumBounds_sound hWeights
  have hRemainder := BoundCotangentRemainder.evaluate_sound hr
  rw [differenceSum_transport, ← hDifference] at hTransported
  intro j
  have hj := congrFun hu j
  simp only [Pi.sub_apply, Pi.smul_apply, Pi.add_apply, smul_eq_mul] at hj
  rw [sub_eq_iff_eq_add, add_comm _ (u₀ j)] at hj
  rw [withReference, BoundVector.get_ofFn, hj]
  exact DyadicBounds.add_sound (hU j) (DyadicBounds.mul_sound hs
    (DyadicBounds.add_sound (hTransported j) (DyadicBounds.add_sound (hRemainder j) (hWeightSum j))))

def BoundActivationEffect.ofDifference (U U₀ : BoundVector pairs bits) : BoundActivationEffect pairs bits :=
  ⟨.ofFn fun _ _ => .exact 0 bits, .interval (.ofFn fun j => (U.get j).add (U₀.get j).neg), .exact 1 bits, []⟩

theorem BoundActivationEffect.ofDifference_sound {U U₀ : BoundVector pairs bits} {dx u u₀ : Channel pairs → ℝ}
    (hU : U.Encloses u) (hU₀ : U₀.Encloses u₀) : (ofDifference U U₀).Encloses dx (u - u₀) := by
  refine ⟨0, u - u₀, 1, [], ?_, ?_, ?_, .nil, ?_⟩
  · intro i j
    simpa only [ofDifference, BlockCoefficientColumns.get_ofFn, Matrix.zero_apply, Int.cast_zero]
      using DyadicBounds.exact_sound 0 bits
  · intro j
    simp only [BoundVector.get_ofFn, Pi.sub_apply, sub_eq_add_neg]
    exact DyadicBounds.add_sound (hU j) (DyadicBounds.neg_sound (hU₀ j))
  · simpa only [ofDifference, Int.cast_one] using DyadicBounds.exact_sound 1 bits
  · simp only [blockWeightOffsetSum, List.map_nil, List.sum_nil, Matrix.zero_mulVec, add_zero, zero_add, one_smul]

/-- The reference is available even when a gate prevents a signed effect. -/
structure BoundAdjointReference (pairs : ℕ+) (bits : ℕ) where
  value : BoundVector pairs bits
  effect : Option (BoundActivationEffect pairs bits)

def BoundAdjointReference.Encloses (R : BoundAdjointReference pairs bits) (dx u u₀ : Channel pairs → ℝ) : Prop :=
  R.value.Encloses u₀ ∧ ∀ E, R.effect = some E → E.Encloses dx (u - u₀)

/-- Retain the upstream cotangent's dependence on the current block's weight
offset through the forward pass. -/
structure BoundBlockIncoming (pairs : ℕ+) (bits : ℕ) where
  activation : BoundActivationEffect pairs bits
  weightMap : Option (BlockCoefficientColumns pairs bits)

def BoundBlockIncoming.Encloses (E : BoundBlockIncoming pairs bits)
    (dx df du : Channel pairs → ℝ) : Prop :=
  ∃ (J K : Matrix (Channel pairs) (Channel pairs) ℝ) (r : Channel pairs → ℝ) (s : ℝ)
      (weights : List (BlockWeightOffset pairs)),
    E.activation.linear.Encloses J ∧ E.weightMap.elim (K = 0) (·.Encloses K) ∧
    E.activation.remainder.Encloses r ∧ E.activation.scale.Holds s ∧
    List.Forall₂ BoundBlockWeightOffset.Encloses E.activation.weightTerms weights ∧
    du = s • (J.mulVec dx + ((r + blockWeightOffsetSum weights) + K.mulVec df))

def BoundBlockIncoming.ofDifference (U U₀ : BoundVector pairs bits) :
    BoundBlockIncoming pairs bits :=
  ⟨BoundActivationEffect.ofDifference U U₀, none⟩

theorem BoundBlockIncoming.ofDifference_sound {U U₀ : BoundVector pairs bits}
    {dx df u u₀ : Channel pairs → ℝ} (hU : U.Encloses u) (hU₀ : U₀.Encloses u₀) :
    (ofDifference U U₀).Encloses dx df (u - u₀) := by
  obtain ⟨J, r, s, weights, hJ, hr, hs, hWeights, hu⟩ :=
    BoundActivationEffect.ofDifference_sound (dx := dx) hU hU₀
  exact ⟨J, 0, r, s, weights, hJ, rfl, hr, hs, hWeights, by simpa only [Matrix.zero_mulVec, add_zero] using hu⟩

def BoundActivationEffect.throughBlock (E : BoundActivationEffect pairs bits)
    (B : BlockTransportBounds pairs bits) : BoundBlockIncoming pairs bits :=
  ⟨{E with linear := E.linear.mulForDifference B.transport},
    some (E.linear.mulForDifference B.forcingMap)⟩

theorem BoundActivationEffect.throughBlock_sound {E : BoundActivationEffect pairs bits}
    {B : BlockTransportBounds pairs bits} {dx dy df du : Channel pairs → ℝ}
    (hB : B.EnclosesDifference dx dy df) (hE : E.Encloses dy du) :
    (E.throughBlock B).Encloses dx df du := by
  obtain ⟨T, F, hT, hF, _, hy⟩ := hB
  obtain ⟨M, r, s, weights, hM, hr, hs, hWeights, hu⟩ := hE
  refine ⟨M * T, M * F, r, s, weights, BlockCoefficientColumns.mulForDifference_sound hM hT,
    BlockCoefficientColumns.mulForDifference_sound hM hF, hr, hs, hWeights, ?_⟩
  rw [hu, hy, Matrix.mulVec_add, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
  congr 1
  abel

structure BoundBlockAdjointReference (pairs : ℕ+) (bits : ℕ) where
  value : BoundVector pairs bits
  effect : Option (BoundBlockIncoming pairs bits)

def BoundBlockAdjointReference.Encloses (R : BoundBlockAdjointReference pairs bits)
    (dx df u u₀ : Channel pairs → ℝ) : Prop :=
  R.value.Encloses u₀ ∧ ∀ E, R.effect = some E → E.Encloses dx df (u - u₀)

def BoundAdjointReference.throughBlock (R : BoundAdjointReference pairs bits)
    (B : BlockTransportBounds pairs bits) : BoundBlockAdjointReference pairs bits :=
  ⟨R.value, R.effect.map (·.throughBlock B)⟩

theorem BoundAdjointReference.throughBlock_sound {R : BoundAdjointReference pairs bits}
    {B : BlockTransportBounds pairs bits} {dx dy df u u₀ : Channel pairs → ℝ}
    (hB : B.EnclosesDifference dx dy df) (hR : R.Encloses dy u u₀) :
    (R.throughBlock B).Encloses dx df u u₀ := by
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
    let E : BoundActivationEffect 1 40 :=
      ⟨.identity 1 40, .interval (.ofFn fun _ => .exact 0 40), .exact 1 40, []⟩
    (E.withReference D D.center).Encloses (fun _ => 1) := by
  let X : BoundVector 1 40 := .ofFn fun _ => .exact 1 40
  let D := BoundForwardDifference.start X
  let E : BoundActivationEffect 1 40 := ⟨.identity 1 40, .interval (.ofFn fun _ => .exact 0 40), .exact 1 40, []⟩
  let x : Channel 1 → ℝ := fun _ => 1
  let c := midpointActivation X
  have hOne : (DyadicBounds.exact 1 40).Holds (1 : ℝ) := by
    simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 40
  have hX : X.Encloses x := fun j => by simpa only [X, x, BoundVector.get_ofFn] using hOne
  have hD : D.EnclosesAt x c := BoundForwardDifference.start_paired_sound hX
  have hZero : E.remainder.Encloses 0 := fun j => by
    simpa only [E, BoundCotangentRemainder.Encloses, BoundVector.get_ofFn, Pi.zero_apply, Int.cast_zero]
      using DyadicBounds.exact_sound 0 40
  have hE : E.Encloses (x - c) (x - c) :=
    ⟨1, 0, 1, [], BlockCoefficientColumns.identity_sound 1 40, hZero, hOne, .nil, by
      simp only [blockWeightOffsetSum, List.map_nil, List.sum_nil, Matrix.one_mulVec, add_zero, one_smul]⟩
  exact BoundActivationEffect.withReference_sound hD hE hD.2.choose_spec.1

end Transformer.Rotate90.CapriMini.Paired
