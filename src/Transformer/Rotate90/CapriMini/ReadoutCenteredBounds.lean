module

public import Transformer.Rotate90.CapriMini.AdjointGradient
public import Transformer.Rotate90.CapriMini.CertifiedForward
public import Transformer.Rotate90.CapriMini.DotProductBounds

/-!
# Target-centered tied readout adjoint for capri-mini

The probabilities sum to one. Centering the tied embeddings at the
target embedding keeps the target subtraction inside the dot product.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs depth : ℕ+} {bits : ℕ}

theorem readoutAdjoint_centered (E : Token → Channel pairs → ℝ) (p : Token → ℝ)
    (target : Token) (i : Channel pairs) (hp : ∑ q, p q = 1) :
    readoutAdjoint E (lossCotangent p target) i = ∑ q, (E q i - E target i) * p q := by
  simp only [readoutAdjoint, denseAdjoint, lossCotangent, mul_sub, sub_mul, Finset.sum_sub_distrib]
  rw [← Finset.mul_sum, hp, mul_one]
  simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

set_option maxRecDepth 2000 in
theorem tokenSoftmax_sum (z : Token → ℝ) :
    (∑ q, Real.exp (z q) / ∑ j, Real.exp (z j)) = 1 := by
  rw [← Finset.sum_div]
  have hpos : 0 < ∑ q : Token, Real.exp (z q) :=
    Finset.sum_pos (fun q _ => Real.exp_pos (z q)) ⟨0, Finset.mem_univ 0⟩
  exact div_self hpos.ne'

theorem rowProbabilities_sum (w : Weights pairs depth) (a b : Token) :
    ∑ q, rowProbabilities w a b q = 1 :=
  tokenSoftmax_sum (logit w a b)

def centeredReadoutAdjointBounds (W : Coordinate pairs depth → DyadicBounds bits)
    (P : Vector (DyadicBounds bits) 97) (target : Token) : BoundVector pairs bits :=
  BoundVector.ofFn fun i =>
    let center := embeddingBounds W target i
    DyadicBounds.dotBounds (fun q =>
      if q = target then .exact 0 bits else (embeddingBounds W q i).add center.neg) P.get

theorem centeredReadoutAdjointBounds_sound {W : Coordinate pairs depth → DyadicBounds bits}
    {w : Weights pairs depth} {P : Vector (DyadicBounds bits) 97} {p : Token → ℝ}
    (hW : ∀ k, (W k).Holds (w k)) (hP : ∀ q, (P.get q).Holds (p q))
    (target : Token) (hp : ∑ q, p q = 1) :
    (centeredReadoutAdjointBounds W P target).Encloses
      (readoutAdjoint (embedding w) (lossCotangent p target)) := fun i => by
  rw [readoutAdjoint_centered _ _ _ _ hp, centeredReadoutAdjointBounds, BoundVector.get_ofFn]
  apply DyadicBounds.dotBounds_sound _ hP
  intro q
  by_cases h : q = target
  · subst q
    simpa only [ite_true, sub_self, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  · rw [ite_eq_right h, sub_eq_add_neg]
    exact DyadicBounds.add_sound (hW (.inl (q, i))) (DyadicBounds.neg_sound (hW (.inl (target, i))))

def lossCotangentBounds (P : Vector (DyadicBounds bits) 97) (target : Token) :
    Vector (DyadicBounds bits) 97 :=
  Vector.ofFn fun q => (P.get q).add (.exact (if q = target then -1 else 0) bits)

theorem lossCotangentBounds_sound {P : Vector (DyadicBounds bits) 97} {p : Token → ℝ}
    (hp : ∀ q, (P.get q).Holds (p q)) (target q : Token) :
    ((lossCotangentBounds P target).get q).Holds (lossCotangent p target q) := by
  rw [lossCotangentBounds, Vector.get_ofFn, lossCotangent, sub_eq_add_neg]
  apply DyadicBounds.add_sound (hp q)
  split
  · simpa using DyadicBounds.exact_sound (-1) bits
  · simpa using DyadicBounds.exact_sound 0 bits

example (w : Weights 1 1) (a b target : Token) (i : Channel 1) :
    readoutAdjoint (embedding w) (lossCotangent (rowProbabilities w a b) target) i =
      ∑ q, (embedding w q i - embedding w target i) * rowProbabilities w a b q :=
  readoutAdjoint_centered _ _ _ _ (rowProbabilities_sum w a b)

example (target : Token) :
    let P : Vector (DyadicBounds 8) 97 := Vector.ofFn fun q => .exact (if q = target then 1 else 0) 8
    (centeredReadoutAdjointBounds (pairs := 1) (depth := 1) (fun _ => .exact 0 8) P target).Encloses
      (readoutAdjoint (fun _ _ => 0) (lossCotangent (fun q => if q = target then 1 else 0) target)) := by
  intro P
  apply centeredReadoutAdjointBounds_sound (w := fun _ => 0)
  · intro k
    simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 8
  · intro q
    simp only [P, Vector.get_ofFn]
    by_cases h : q = target <;> simp only [h, ite_true, ite_false]
    · simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 8
    · simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 8
  · exact Fintype.sum_ite_eq' target (fun _ => (1 : ℝ))

end Transformer.Rotate90.CapriMini.Paired
