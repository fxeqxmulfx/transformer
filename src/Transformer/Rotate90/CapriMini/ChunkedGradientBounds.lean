module

public import Transformer.Rotate90.CapriMini.BatchGradientBounds

/-! # Regroup the exact dyadic minibatch sum into contiguous chunks -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs depth : ℕ+} {bits : ℕ}

theorem gradientSumBounds_append (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (left right : List (Fin 9312)) :
    gradientSumBounds W gain terms halvings (left ++ right) =
      (gradientSumBounds W gain terms halvings left).bind fun a =>
        (gradientSumBounds W gain terms halvings right).map fun b => fun i => (a i).add (b i) := by
  induction left with
  | nil =>
    simp only [List.nil_append, gradientSumBounds, Option.bind_some]
    cases hb : gradientSumBounds W gain terms halvings right with
    | none => rfl
    | some b =>
      simp only [Option.map_some, Option.some.injEq]
      funext i
      cases b i
      simp [DyadicBounds.add, DyadicBounds.exact]
  | cons slot left ih =>
    simp only [List.cons_append, gradientSumBounds, ih]
    cases hh : rowGradientBounds W gain terms halvings slot with
    | none => rfl
    | some head =>
      cases ha : gradientSumBounds W gain terms halvings left with
      | none => rfl
      | some a =>
        cases hb : gradientSumBounds W gain terms halvings right with
        | none => rfl
        | some b =>
          simp only [Option.bind_some, Option.map_some, Option.some.injEq]
          funext i
          simp only [DyadicBounds.add, Int.add_assoc]

/-- Split a batch into contiguous chunks. Give the last chunk the remainder. -/
def splitGradientRows (size : ℕ) : ℕ → List (Fin 9312) → List (List (Fin 9312))
  | 0, batch => [batch]
  | k + 1, batch => batch.take size :: splitGradientRows size k (batch.drop size)

theorem splitGradientRows_flatten (size k : ℕ) (batch : List (Fin 9312)) :
    (splitGradientRows size k batch).flatten = batch := by
  induction k generalizing batch with
  | zero => simp [splitGradientRows]
  | succ k ih => simp [splitGradientRows, ih, List.take_append_drop]

def chunkedGradientSumBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) : List (List (Fin 9312)) → Option (WeightBox pairs depth bits)
  | [] => some (fun _ => .exact 0 bits)
  | chunk :: chunks =>
    (gradientSumBounds W gain terms halvings chunk).bind fun a =>
      (chunkedGradientSumBounds W gain terms halvings chunks).map fun b => fun i => (a i).add (b i)

theorem chunkedGradientSumBounds_eq (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (chunks : List (List (Fin 9312))) :
    chunkedGradientSumBounds W gain terms halvings chunks =
      gradientSumBounds W gain terms halvings chunks.flatten := by
  induction chunks with
  | nil => rfl
  | cons a l ih =>
    rw [List.flatten_cons, gradientSumBounds_append]
    simp only [chunkedGradientSumBounds, ih]

def chunkedBatchGradientBounds (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings size splits : ℕ) (batch : List (Fin 9312)) : Option (WeightBox pairs depth bits) :=
  if batch.isEmpty then none else
    (chunkedGradientSumBounds W gain terms halvings (splitGradientRows size splits batch)).map fun G =>
      fun i => (G i).divNat batch.length

theorem chunkedBatchGradientBounds_eq (W : WeightBox pairs depth bits) (gain : DyadicBounds bits)
    (terms halvings size splits : ℕ) (batch : List (Fin 9312)) :
    chunkedBatchGradientBounds W gain terms halvings size splits batch = batchGradientBounds W gain terms halvings batch := by
  simp only [chunkedBatchGradientBounds, batchGradientBounds, chunkedGradientSumBounds_eq, splitGradientRows_flatten]

end Transformer.Rotate90.CapriMini.Paired
