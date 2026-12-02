module

public import Transformer.Rotate90.CapriMini.RowAdjoint

/-!
# Minibatch gradient computed by the capri-mini adjoint

The cross-entropy cotangent is the full softmax row minus the target
indicator. The backward evaluator gives all coordinates in one pass.
The coordinate tangent in Gradient.lean remains the reference for the
exact AdamW run.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs depth : ℕ+}

/-- The cotangent of one cross-entropy term with respect to the logits. -/
def lossCotangent (p : Token → ℝ) (target : Token) (q : Token) : ℝ :=
  p q - if q = target then 1 else 0

/-- Probabilities before subtracting the target indicator. -/
noncomputable def rowProbabilities (w : Weights pairs depth) (a b : Token) (q : Token) : ℝ :=
  Real.exp (logit w a b q) / ∑ j, Real.exp (logit w a b j)

private theorem sum_unit_prod {I J : Type*} [Fintype I] [Fintype J]
    [DecidableEq I] [DecidableEq J] (a : I) (b : J) (f : I → J → ℝ) :
    (∑ i, ∑ j, (if (i, j) = (a, b) then 1 else 0) * f i j) = f a b := by
  have h (i : I) : (∑ j, (if (i, j) = (a, b) then 1 else 0) * f i j) =
      if i = a then f i b else 0 := by
    by_cases hi : i = a
    · simp only [Prod.mk.injEq, hi, true_and, ite_true, ite_mul, one_mul, zero_mul,
        Fintype.sum_ite_eq']
    · simp [Prod.mk.injEq, hi]
  simp_rw [h]
  exact Fintype.sum_ite_eq' a (fun i => f i b)

private theorem sum_unit_matrix {I J : Type*} [Fintype I] [Fintype J]
    [DecidableEq I] [DecidableEq J] (a : I) (b c : J) (f : I → J → J → ℝ) :
    (∑ t, ∑ i, ∑ j, (if (t, i, j) = (a, b, c) then 1 else 0) * f t i j) = f a b c := by
  have h (t : I) :
      (∑ i, ∑ j, (if (t, i, j) = (a, b, c) then 1 else 0) * f t i j) =
        if t = a then f t b c else 0 := by
    by_cases ht : t = a
    · simpa only [Prod.mk.injEq, ht, true_and, ite_true] using sum_unit_prod b c (f t)
    · simp [Prod.mk.injEq, ht]
  simp_rw [h]
  exact Fintype.sum_ite_eq' a (fun t => f t b c)

theorem rowAdjoint_coordinate (w : Weights pairs depth) (a b : Token) (d : Token → ℝ)
    (k : Coordinate pairs depth) :
    let unit : Weights pairs depth := fun j => if j = k then 1 else 0
    (∑ q, logitTangent w unit a b q * d q) = rowAdjoint w a b d k := by
  dsimp only
  rw [rowAdjoint_pair]
  rcases k with ⟨q, i⟩ | ⟨t, i, j⟩
  · simp only [embedding, blockMatrix, Sum.inl.injEq, reduceCtorEq, ite_false, zero_mul,
      Finset.sum_const_zero, add_zero]
    exact sum_unit_prod q i (fun q i => rowAdjoint w a b d (.inl (q, i)))
  · simp only [embedding, blockMatrix, Sum.inr.injEq, reduceCtorEq, ite_false, zero_mul,
      Finset.sum_const_zero, zero_add]
    exact sum_unit_matrix t i j (fun t i j => rowAdjoint w a b d (.inr (t, i, j)))

private theorem lossCotangent_pair (v p : Token → ℝ) (target : Token) :
    (∑ q, v q * lossCotangent p target q) = (∑ q, p q * v q) - v target := by
  simp only [lossCotangent, mul_sub, Finset.sum_sub_distrib, mul_ite, mul_one, mul_zero,
    Fintype.sum_ite_eq']
  rw [show (∑ q, v q * p q) = ∑ q, p q * v q from
    Finset.sum_congr rfl (fun q _ => mul_comm (v q) (p q))]

/-- The reverse-mode gradient of a single modular division example. -/
noncomputable def rowGradient (w : Weights pairs depth) (a b : Token) : Weights pairs depth :=
  rowAdjoint w a b (lossCotangent (rowProbabilities w a b) (Reference.quotient (a, b)))

/-- The mean of the reverse-mode gradients on the given table slots. -/
noncomputable def batchAdjoint (batch : List (Fin 9312)) (w : Weights pairs depth) :
    Weights pairs depth :=
  fun k =>
    (batch.map fun slot =>
      let (a, b) := Reference.operands slot
      rowGradient w a b k).sum / batch.length

/-- The adjoint gradient agrees coordinatewise with the one used by
the exact capri-mini AdamW recurrence. -/
theorem batchAdjoint_eq (batch : List (Fin 9312)) (w : Weights pairs depth) :
    batchAdjoint batch w = batchGradient batch w := by
  funext k
  unfold batchAdjoint batchGradient
  congr 2
  apply List.map_congr_left
  intro slot _
  obtain ⟨a, b⟩ := Reference.operands slot
  dsimp only [rowGradient]
  rw [← rowAdjoint_coordinate, lossCotangent_pair]
  rfl

end Transformer.Rotate90.CapriMini.Paired
