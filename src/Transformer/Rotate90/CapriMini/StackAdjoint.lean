module

public import Transformer.Rotate90.CapriMini.BlockAdjointCoefficients

/-!
# Compose the capri-mini block adjoints

The layer order is the one used by Paired.logitTangent. Accumulate
the parameter cotangents as the backward pass unwinds the forward
stack. The pairing identity is valid for any input and matrix tangents.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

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

/-- A reverse pass only evaluates its terminal cotangent at the last
forward activation. -/
theorem stackAdjoint_finish_congr (gain : ℝ) (A : I → Channel pairs → Channel pairs → ℝ)
    (f g : (Channel pairs → ℝ) → Channel pairs → ℝ) (layers : List I) (x : Channel pairs → ℝ)
    (h : f (Scale.stack epsilon gain (layers.map A) x) = g (Scale.stack epsilon gain (layers.map A) x)) :
    stackAdjoint gain A f layers x = stackAdjoint gain A g layers x := by
  induction layers generalizing x with
  | nil =>
    change f x = g x at h
    simp only [stackAdjoint, h]
  | cons t ts ih =>
    have rest := ih (Scale.block epsilon gain (A t) x) h
    simp only [stackAdjoint, rest]

/-- Keep the common RMS factor outside the matrix product. -/
noncomputable def stackInputTransfer (gain : ℝ) (A : I → Channel pairs → Channel pairs → ℝ) :
    List I → (Channel pairs → ℝ) → ℝ × Matrix (Channel pairs) (Channel pairs) ℝ
  | [], _ => (1, 1)
  | t :: ts, x =>
    let later := stackInputTransfer gain A ts (Scale.block epsilon gain (A t) x)
    ((Real.sqrt (epsilon + meanSquare x))⁻¹ * later.1, blockInputProjection gain (A t) x * later.2)

theorem stackAdjoint_input_mulVec (gain : ℝ) (A : I → Channel pairs → Channel pairs → ℝ)
    (finish : (Channel pairs → ℝ) → Channel pairs → ℝ) (layers : List I)
    (x : Channel pairs → ℝ) (i : Channel pairs) :
    let transfer := stackInputTransfer gain A layers x
    let out := finish (Scale.stack epsilon gain (layers.map A) x)
    (stackAdjoint gain A finish layers x).input i = transfer.1 * (transfer.2.mulVec out) i := by
  induction layers generalizing x i with
  | nil => simp [stackAdjoint, stackInputTransfer, Scale.stack]
  | cons t ts ih =>
    let next := Scale.block epsilon gain (A t) x
    let transfer := stackInputTransfer gain A ts next
    let out := finish (Scale.stack epsilon gain (ts.map A) next)
    have hLater : (stackAdjoint gain A finish ts next).input = transfer.1 • transfer.2.mulVec out := by
      funext j
      exact ih next j
    change (blockAdjoint gain (A t) x (stackAdjoint gain A finish ts next).input).input i =
      ((Real.sqrt (epsilon + meanSquare x))⁻¹ * transfer.1) *
        ((blockInputProjection gain (A t) x * transfer.2).mulVec out) i
    rw [blockAdjoint_input_mulVec, hLater, Matrix.mulVec_smul, Matrix.mulVec_mulVec]
    simp only [Pi.smul_apply, smul_eq_mul, mul_assoc]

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
