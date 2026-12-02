module

public import Transformer.Rotate90.CapriMini.RowGradientBounds

/-!
# Accumulated enclosures for the exact capri-mini minibatch gradient

Evaluate one reverse pass per row and sum its contributions in the
same order as the minibatch gradient. Dividing by the actual length
handles the final partial batch as well as the full ones.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs depth : ℕ+} {bits : ℕ}

def gradientSumBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) : List (Fin 9312) → Option (WeightBox pairs depth bits)
  | [] => some (fun _ => .exact 0 bits)
  | slot :: rest =>
    (rowGradientBounds W gain terms halvings slot).bind fun G =>
      (gradientSumBounds W gain terms halvings rest).map fun tail =>
        fun i => (G i).add (tail i)

theorem gradientSumBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {terms halvings : ℕ} (hW : W.Encloses w)
    (hg : gain.Holds (residualGain depth)) (batch : List (Fin 9312))
    {G : WeightBox pairs depth bits} (h : gradientSumBounds W gain terms halvings batch = some G) :
    G.Encloses (fun i => (batch.map fun slot =>
      let row := Reference.operands slot
      rowGradient w row.1 row.2 i).sum) := by
  induction batch generalizing G with
  | nil =>
    cases Option.some.inj h
    intro i
    simpa only [List.map_nil, List.sum_nil, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  | cons slot rest ih =>
    cases hHead : rowGradientBounds W gain terms halvings slot with
    | none => simp [gradientSumBounds, hHead] at h
    | some head =>
      cases hTail : gradientSumBounds W gain terms halvings rest with
      | none => simp [gradientSumBounds, hHead, hTail] at h
      | some tail =>
        simp only [gradientSumBounds, hHead, Option.bind_some, hTail, Option.map_some,
          Option.some.injEq] at h
        subst G
        intro i
        dsimp only
        rw [List.map_cons, List.sum_cons]
        exact DyadicBounds.add_sound (rowGradientBounds_sound hW hg hHead i) (ih hTail i)

/-- Divide the row gradient sum by the nonzero batch length. -/
def batchGradientBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) : Option (WeightBox pairs depth bits) :=
  if batch.isEmpty then none else
    (gradientSumBounds W gain terms halvings batch).map fun G =>
      fun i => (G i).divNat batch.length

theorem batchGradientBounds_sound {W : WeightBox pairs depth bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {terms halvings : ℕ} {batch : List (Fin 9312)}
    {G : WeightBox pairs depth bits} (hW : W.Encloses w) (hg : gain.Holds (residualGain depth))
    (h : batchGradientBounds W gain terms halvings batch = some G) :
    G.Encloses (batchGradient batch w) := by
  rw [← batchAdjoint_eq]
  cases batch with
  | nil => simp [batchGradientBounds] at h
  | cons slot rest =>
    let batch := slot :: rest
    cases hSum : gradientSumBounds W gain terms halvings batch with
    | none => simp [batchGradientBounds, ← show batch = slot :: rest from rfl, hSum] at h
    | some S =>
      simp only [batchGradientBounds, List.isEmpty_cons, Bool.false_eq_true, ite_false] at h
      rw [← show batch = slot :: rest from rfl, hSum, Option.map_some, Option.some.injEq] at h
      subst G
      intro i
      have hp : 0 < batch.length := by simp [batch]
      have hi := DyadicBounds.divNat_sound (gradientSumBounds_sound hW hg batch hSum i) hp
      exact hi

end Transformer.Rotate90.CapriMini.Paired
