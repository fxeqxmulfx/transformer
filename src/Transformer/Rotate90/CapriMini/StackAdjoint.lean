module

public import Transformer.Rotate90.CapriMini.BlockAdjoint

/-!
# Compose the capri-mini block adjoints

The layer order is the one used by Paired.logitTangent. Accumulate
the parameter cotangents as the backward pass unwinds the forward
stack. The pairing identity is valid for any input and matrix tangents.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs : ℕ+} {I : Type*} [DecidableEq I]

/-- Cotangents at the input of a stack and at its layer matrices. -/
structure StackAdjoint (C I : Type*) where
  input : C → ℝ
  matrices : I → C → C → ℝ

/-- Forward states and their tangents in the order of the layer list. -/
noncomputable def tangentStack (gain : ℝ)
    (A dA : I → Channel pairs → Channel pairs → ℝ) (layers : List I)
    (x dx : Channel pairs → ℝ) : (Channel pairs → ℝ) × (Channel pairs → ℝ) :=
  layers.foldl (fun (v, dv) layer =>
    (Scale.block epsilon gain (A layer) v, blockTangent gain (A layer) (dA layer) v dv)) (x, dx)

/-- Pull back the last-state cotangent, which can depend on the last
forward state, and accumulate the indexed layer contributions. -/
noncomputable def stackAdjoint (gain : ℝ) (A : I → Channel pairs → Channel pairs → ℝ)
    (finish : (Channel pairs → ℝ) → Channel pairs → ℝ) :
    List I → (Channel pairs → ℝ) → StackAdjoint (Channel pairs) I
  | [], x => ⟨finish x, fun _ _ _ => 0⟩
  | layer :: rest, x =>
    let later := stackAdjoint gain A finish rest (Scale.block epsilon gain (A layer) x)
    let here := blockAdjoint gain (A layer) x later.input
    ⟨here.input, fun t i j =>
      later.matrices t i j + if t = layer then here.normalized i * here.preactivation j else 0⟩

private theorem sum_layerContribution [Fintype I] (layer : I)
    (dA G : I → Channel pairs → Channel pairs → ℝ) (u v : Channel pairs → ℝ) :
    (∑ t, ∑ i, ∑ j, dA t i j * (G t i j + if t = layer then u i * v j else 0)) =
      (∑ t, ∑ i, ∑ j, dA t i j * G t i j) + ∑ i, ∑ j, dA layer i j * (u i * v j) := by
  simp only [mul_add, Finset.sum_add_distrib]
  congr 1
  have h (t : I) : (∑ i, ∑ j, dA t i j * (if t = layer then u i * v j else 0)) =
      if t = layer then ∑ i, ∑ j, dA t i j * (u i * v j) else 0 := by
    by_cases ht : t = layer <;> simp [ht]
  simp_rw [h]
  simp

theorem stackAdjoint_pair [Fintype I] (gain : ℝ)
    (A dA : I → Channel pairs → Channel pairs → ℝ)
    (finish : (Channel pairs → ℝ) → Channel pairs → ℝ)
    (layers : List I) (x dx : Channel pairs → ℝ) :
    let f := tangentStack gain A dA layers x dx
    let r := stackAdjoint gain A finish layers x
    (∑ i, f.2 i * finish f.1 i) =
      (∑ i, dx i * r.input i) + ∑ t, ∑ i, ∑ j, dA t i j * r.matrices t i j := by
  induction layers generalizing x dx with
  | nil => simp [tangentStack, stackAdjoint]
  | cons t ts ih =>
    let next := Scale.block epsilon gain (A t) x
    let dnext := blockTangent gain (A t) (dA t) x dx
    let later := stackAdjoint gain A finish ts next
    let here := blockAdjoint gain (A t) x later.input
    change (∑ i, (tangentStack gain A dA ts next dnext).2 i *
      finish (tangentStack gain A dA ts next dnext).1 i) =
      (∑ i, dx i * here.input i) +
        ∑ s, ∑ i, ∑ j, dA s i j * (later.matrices s i j +
          if s = t then here.normalized i * here.preactivation j else 0)
    rw [ih next dnext, sum_layerContribution]
    change (∑ i, dnext i * later.input i) + (∑ s, ∑ i, ∑ j, dA s i j * later.matrices s i j) = _
    rw [blockAdjoint_pair gain (A t) (dA t) x dx later.input]
    ac_rfl

end Transformer.Rotate90.CapriMini.Paired
