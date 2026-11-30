module

public import Transformer.Rotate90.CapriMini.BlockAdjointSecant
public import Transformer.Rotate90.CapriMini.DifferenceMatrixBounds

/-!
# Transport both uses of a residual block's matrix offset

In the adjoint of the ReLU stack from
`experiments/rotate90_analytic/src/stacks/program.rs`, the same matrix
offset enters through the preactivation and the input cotangent. Keep
both signed maps until they have passed through the earlier blocks.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Matrix

variable {pairs : ℕ+} {bits small : ℕ}

structure BlockWeightOffset (pairs : ℕ+) where
  direct : Matrix (Channel pairs) (Channel pairs) ℝ
  throughPreactivation : Matrix (Channel pairs) (Channel pairs) ℝ
  normalized : Channel pairs → ℝ
  cotangent : Channel pairs → ℝ
  delta : Matrix (Channel pairs) (Channel pairs) ℝ

/-- The signed maps multiply small offsets, which retain the original grid. -/
def blockWeightCoefficientBits (bits : ℕ) : ℕ := min 28 bits

structure BoundBlockWeightOffset (pairs : ℕ+) (bits : ℕ) where
  direct : BlockCoefficientColumns pairs (blockWeightCoefficientBits bits)
  throughPreactivation : BlockCoefficientColumns pairs (blockWeightCoefficientBits bits)
  normalized : BoundVector pairs (blockWeightCoefficientBits bits)
  cotangent : BoundVector pairs (blockWeightCoefficientBits bits)
  delta : BlockCoefficientColumns pairs bits

def BoundBlockWeightOffset.ofFullGrid (P Q : BlockCoefficientColumns pairs bits)
    (N V : BoundVector pairs bits) (delta : BoundMatrix pairs bits) : BoundBlockWeightOffset pairs bits :=
  let h : blockWeightCoefficientBits bits ≤ bits := min_le_right _ _
  ⟨P.trim h, Q.trim h, N.trim h, V.trim h, .ofFn delta⟩

def BoundBlockWeightOffset.Encloses (B : BoundBlockWeightOffset pairs bits) (b : BlockWeightOffset pairs) : Prop :=
  B.direct.Encloses b.direct ∧ B.throughPreactivation.Encloses b.throughPreactivation ∧
    B.normalized.Encloses b.normalized ∧ B.cotangent.Encloses b.cotangent ∧ B.delta.Encloses b.delta

theorem BoundBlockWeightOffset.ofFullGrid_sound
    {P Q : BlockCoefficientColumns pairs bits} {N V : BoundVector pairs bits}
    {delta : BoundMatrix pairs bits} {b : BlockWeightOffset pairs}
    (hP : P.Encloses b.direct) (hQ : Q.Encloses b.throughPreactivation) (hN : N.Encloses b.normalized)
    (hV : V.Encloses b.cotangent) (hDelta : delta.Encloses b.delta) :
    (ofFullGrid P Q N V delta).Encloses b := by
  let h : blockWeightCoefficientBits bits ≤ bits := min_le_right _ _
  refine ⟨BlockCoefficientColumns.trim_sound h hP, BlockCoefficientColumns.trim_sound h hQ,
    BoundVector.trim_sound h hN, BoundVector.trim_sound h hV, fun i j => ?_⟩
  simpa only [ofFullGrid, BlockCoefficientColumns.get_ofFn] using hDelta i j

noncomputable def BlockWeightOffset.value (b : BlockWeightOffset pairs) : Channel pairs → ℝ :=
  b.throughPreactivation.mulVec (b.deltaᵀ.mulVec b.normalized) +
    b.direct.mulVec (b.delta.mulVec b.cotangent)

def blockWeightOffsetBoundsOnGrid (P Q : BlockCoefficientColumns pairs small)
    (N V : BoundVector pairs small) (delta : BlockCoefficientColumns pairs bits) : BoundVector pairs bits :=
  .ofFn fun i => DyadicBounds.sum fun j => DyadicBounds.mixedDotBounds
    (fun k => ((Q.get i k).mul (N.get j)).add ((P.get i j).mul (V.get k))) (delta.get j)

private theorem blockWeightOffsetBoundsOnGrid_sound {P Q : BlockCoefficientColumns pairs small}
    {N V : BoundVector pairs small} {delta : BlockCoefficientColumns pairs bits} {b : BlockWeightOffset pairs}
    (hP : P.Encloses b.direct) (hQ : Q.Encloses b.throughPreactivation) (hN : N.Encloses b.normalized)
    (hV : V.Encloses b.cotangent) (hDelta : delta.Encloses b.delta) :
    (blockWeightOffsetBoundsOnGrid P Q N V delta).Encloses b.value := by
  intro i
  rw [blockWeightOffsetBoundsOnGrid, BoundVector.get_ofFn, BlockWeightOffset.value, Pi.add_apply,
    sharedMatrixOffset]
  exact DyadicBounds.sum_sound fun j => DyadicBounds.mixedDotBounds_sound (fun k =>
    DyadicBounds.add_sound (DyadicBounds.mul_sound (hQ i k) (hN j))
      (DyadicBounds.mul_sound (hP i j) (hV k))) (hDelta j)

def BoundBlockWeightOffset.evaluate (B : BoundBlockWeightOffset pairs bits) : BoundVector pairs bits :=
  blockWeightOffsetBoundsOnGrid B.direct B.throughPreactivation B.normalized B.cotangent B.delta

theorem BoundBlockWeightOffset.evaluate_sound {B : BoundBlockWeightOffset pairs bits}
    {b : BlockWeightOffset pairs} (h : B.Encloses b) : B.evaluate.Encloses b.value :=
  blockWeightOffsetBoundsOnGrid_sound h.1 h.2.1 h.2.2.1 h.2.2.2.1 h.2.2.2.2

noncomputable def BlockWeightOffset.transport (M : Matrix (Channel pairs) (Channel pairs) ℝ)
    (b : BlockWeightOffset pairs) : BlockWeightOffset pairs :=
  {b with direct := M * b.direct, throughPreactivation := M * b.throughPreactivation}

def BoundBlockWeightOffset.transport (M : BlockCoefficientColumns pairs (blockWeightCoefficientBits bits))
    (B : BoundBlockWeightOffset pairs bits) : BoundBlockWeightOffset pairs bits :=
  {B with direct := M.mul B.direct, throughPreactivation := M.mul B.throughPreactivation}

theorem BoundBlockWeightOffset.transport_sound {M : BlockCoefficientColumns pairs (blockWeightCoefficientBits bits)}
    {m : Matrix (Channel pairs) (Channel pairs) ℝ} {B : BoundBlockWeightOffset pairs bits}
    {b : BlockWeightOffset pairs} (hM : M.Encloses m) (h : B.Encloses b) :
    (B.transport M).Encloses (b.transport m) :=
  ⟨BlockCoefficientColumns.mul_sound hM h.1, BlockCoefficientColumns.mul_sound hM h.2.1, h.2.2⟩

noncomputable def blockWeightOffsetSum (terms : List (BlockWeightOffset pairs)) : Channel pairs → ℝ :=
  (terms.map BlockWeightOffset.value).sum

theorem blockWeightOffsetSum_cons (t : BlockWeightOffset pairs) (ts : List (BlockWeightOffset pairs)) :
    blockWeightOffsetSum (t :: ts) = t.value + blockWeightOffsetSum ts := rfl

def blockWeightOffsetSumBounds (terms : List (BoundBlockWeightOffset pairs bits)) : BoundVector pairs bits :=
  terms.foldr (fun t acc =>
    let value := t.evaluate
    BoundVector.ofFn fun i => (value.get i).add (acc.get i)) (BoundVector.ofFn fun _ => .exact 0 bits)

theorem blockWeightOffsetSumBounds_sound {terms : List (BoundBlockWeightOffset pairs bits)}
    {ts : List (BlockWeightOffset pairs)} (h : List.Forall₂ BoundBlockWeightOffset.Encloses terms ts) :
    (blockWeightOffsetSumBounds terms).Encloses (blockWeightOffsetSum ts) := by
  induction h with
  | nil =>
    intro i
    simpa only [blockWeightOffsetSum, blockWeightOffsetSumBounds, List.foldr_nil, List.map_nil,
      List.sum_nil, Pi.zero_apply, BoundVector.get_ofFn, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  | cons h₁ _ ih =>
    intro i
    simp only [blockWeightOffsetSumBounds, List.foldr_cons, BoundVector.get_ofFn, blockWeightOffsetSum,
      List.map_cons, List.sum_cons, Pi.add_apply]
    exact DyadicBounds.add_sound (BoundBlockWeightOffset.evaluate_sound h₁ i) (ih i)

def transportBlockWeightOffsets (M : BlockCoefficientColumns pairs bits)
    (terms : List (BoundBlockWeightOffset pairs bits)) : List (BoundBlockWeightOffset pairs bits) :=
  let small := M.trim (show blockWeightCoefficientBits bits ≤ bits from min_le_right _ _)
  terms.map (·.transport small)

theorem blockWeightOffsetTransport_sound {M : BlockCoefficientColumns pairs bits}
    {m : Matrix (Channel pairs) (Channel pairs) ℝ} {terms : List (BoundBlockWeightOffset pairs bits)}
    {ts : List (BlockWeightOffset pairs)} (hM : M.Encloses m)
    (h : List.Forall₂ BoundBlockWeightOffset.Encloses terms ts) :
    List.Forall₂ BoundBlockWeightOffset.Encloses (transportBlockWeightOffsets M terms) (ts.map (·.transport m)) := by
  have hSmall := BlockCoefficientColumns.trim_sound
    (show blockWeightCoefficientBits bits ≤ bits from min_le_right _ _) hM
  induction h with
  | nil => exact .nil
  | cons h₁ _ ih => exact .cons (BoundBlockWeightOffset.transport_sound hSmall h₁) ih

theorem blockWeightOffsetSum_transport (M : Matrix (Channel pairs) (Channel pairs) ℝ)
    (ts : List (BlockWeightOffset pairs)) :
    blockWeightOffsetSum (ts.map (·.transport M)) = M.mulVec (blockWeightOffsetSum ts) := by
  induction ts with
  | nil => simp [blockWeightOffsetSum]
  | cons t ts ih =>
    change (t.transport M).value + blockWeightOffsetSum (ts.map (·.transport M)) =
      M.mulVec (t.value + blockWeightOffsetSum ts)
    rw [ih, Matrix.mulVec_add]
    simp only [BlockWeightOffset.transport, BlockWeightOffset.value, Matrix.mulVec_add, Matrix.mulVec_mulVec, mul_assoc]

set_option maxRecDepth 4096 in
example :
    let I := BlockCoefficientColumns.identity 1 40
    let N : BoundVector 1 40 := .ofFn fun _ => .exact 1 40
    let delta : BoundMatrix 1 40 := fun i j => if i = j then ⟨-16, 16⟩ else .exact 0 40
    let B := BoundBlockWeightOffset.ofFullGrid I (.ofFn (fun i j => (I.get i j).neg)) N N delta
    let transported := B.transport (.ofFn fun _ _ => .exact 1 _)
    let value := transported.evaluate.get (0, 0)
    value.lo = 0 ∧ value.hi = 0 := by
  decide +kernel

end Transformer.Rotate90.CapriMini.Paired
