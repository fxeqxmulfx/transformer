module

public import Transformer.Rotate90.CapriMini.RowGradientFinish

/-!
# Differentiate one division row using dyadic enclosures

The row uses the same 97 probabilities and target as batchGradient.
The mask-92 block adjoints and the three writes into the tied table
are evaluated with outward rounding.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+} {bits : ℕ}

def rowGradientBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (slot : Fin 9312) : Option (WeightBox pairs depth bits) :=
  let row := Reference.operands slot
  let initial := BoundForwardDifference.start (inputBounds W row.1 row.2)
  (stackAdjointBoundsWithOutput gain (fun t i j => W (.inr (t, i, j)))
    (rowGradientFinishForReplay W terms halvings (Reference.quotient row)) (List.ofFn id) initial).map
    fun (R, D) => assembleRowAdjointBounds row.1 row.2 R D

theorem rowGradientBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {terms halvings : ℕ} {slot : Fin 9312} {B : WeightBox pairs depth bits}
    (hW : W.Encloses w) (hg : gain.Holds (residualGain depth))
    (h : rowGradientBounds W gain terms halvings slot = some B) :
    B.Encloses (rowGradient w (Reference.operands slot).1 (Reference.operands slot).2) := by
  let row := Reference.operands slot
  let target := Reference.quotient row
  let A : Fin depth → BoundMatrix pairs bits := fun t i j => W (.inr (t, i, j))
  let layers : List (Fin depth) := List.ofFn id
  let initial := BoundForwardDifference.start (inputBounds W row.1 row.2)
  let finish := rowGradientFinishForReplay W terms halvings target
  let result := stackAdjointBoundsWithOutput gain A finish layers initial
  change result.map _ = some B at h
  cases hr : result with
  | none => simp [hr] at h
  | some S =>
    rcases S with ⟨R, D⟩
    simp only [hr, Option.map_some, Option.some.injEq] at h
    subst B
    let f := fun x => rmsTangent x (readoutAdjoint (embedding w) (lossCotangent (probabilitiesAt w x) target))
    let w₀ := midpointWeights W
    let f₀ := fun c => rmsTangent c (readoutAdjoint (embedding w₀) (lossCotangent (probabilitiesAt w₀ c) target))
    let valid := fun x (P : Vector (DyadicBounds bits) 97) =>
      ∀ q, (P.get q).Holds (lossCotangent (probabilitiesAt w x) target q)
    have hFinish (T : BoundForwardDifference pairs bits) (F : NormFrame pairs bits) (x c : Channel pairs → ℝ)
        {U : BoundVector pairs bits} {V : Option (BoundAdjointReference pairs bits)} {P : Vector (DyadicBounds bits) 97}
        (hT : T.EnclosesAt x c) (hF : F.Encloses x) (hf : finish T F = some (U, V, P)) :
        U.Encloses (f x) ∧ (∀ U₀, V = some U₀ → U₀.Encloses (x - c) (f x) (f₀ c)) ∧ valid x P :=
      rowGradientFinishForReplay_sound (terms := terms) (halvings := halvings)
        (target := target) (out := (U, V, P)) hW hT hF hf
    have hBounds := stackAdjointBoundsWithOutput_sound hg (M := blockMatrix w)
      (fun t i j => hW (.inr (t, i, j))) hFinish layers (inputBounds_sound row.1 row.2 hW) hr
    have hLayers : layers.map (blockMatrix w) = List.ofFn (blockMatrix w) := by simp [layers]
    let x := tiedInput (embedding w) row.1 row.2
    let last := Scale.stack epsilon (residualGain depth) (layers.map (blockMatrix w)) x
    let d := lossCotangent (rowProbabilities w row.1 row.2) target
    have hP : probabilitiesAt w last = rowProbabilities w row.1 row.2 := by
      dsimp only [last]
      rw [hLayers]
      rfl
    have hD : ∀ q, (D.get q).Holds (d q) := by
      have hp := hBounds.2
      change (∀ q, (D.get q).Holds (lossCotangent (probabilitiesAt w last) target q)) at hp
      rw [hP] at hp
      exact hp
    let f' := fun v => rmsTangent v (readoutAdjoint (embedding w) d)
    have hEq : f last = f' last := by simp only [f, f', hP, d]
    have hReverse := stackAdjoint_finish_congr (residualGain depth) (blockMatrix w) f f' layers x hEq
    have hR := hBounds.1
    change R.Encloses (stackAdjoint (residualGain depth) (blockMatrix w) f layers x) last at hR
    rw [hReverse] at hR
    exact assembleRowAdjointBounds_sound row.1 row.2 hD (by
      simpa only [f', layers, x, last, hLayers] using hR)

end Transformer.Rotate90.CapriMini.Paired
