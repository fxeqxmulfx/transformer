module

public import Transformer.Rotate90.CapriMini.ReadoutSecant

/-! # Interval coefficients of the tied softmax readout

Use the same exponential slopes across all classes. Form a signed channel
matrix before applying changes in the final normalized activation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Matrix

variable {pairs depth : ℕ+} {bits : ℕ}

def readoutSecantColumns (W : Coordinate pairs depth → DyadicBounds bits)
    (P₀ K : Vector (DyadicBounds bits) 97) : Vector (BoundVector pairs bits) 97 :=
  let mean := BoundVector.ofFn fun i => DyadicBounds.dotBounds P₀.get (fun q => embeddingBounds W q i)
  Vector.ofFn fun q => BoundVector.ofFn fun i =>
    (K.get q).mul ((embeddingBounds W q i).add (mean.get i).neg)

/-- Once the weighted mean has been checked, each readout column can be
checked independently against the same mean. -/
theorem readoutSecantColumns_of_stages {W : Coordinate pairs depth → DyadicBounds bits}
    {P K : Vector (DyadicBounds bits) 97} {mean : BoundVector pairs bits}
    {B : Vector (BoundVector pairs bits) 97}
    (hMean : (BoundVector.ofFn fun i => DyadicBounds.dotBounds P.get (fun q => embeddingBounds W q i)) = mean)
    (hB : ∀ q, (BoundVector.ofFn fun i => (K.get q).mul ((embeddingBounds W q i).add (mean.get i).neg)) = B.get q) :
    readoutSecantColumns W P K = B := by
  unfold readoutSecantColumns
  simp only [hMean]
  apply Vector.ext
  intro i hi
  change (Vector.ofFn _).get ⟨i, hi⟩ = _
  rw [Vector.get_ofFn]
  exact hB _

theorem readoutSecantColumns_sound {W : Coordinate pairs depth → DyadicBounds bits}
    {w : Weights pairs depth} {P₀ K : Vector (DyadicBounds bits) 97} {p₀ omega : Token → ℝ}
    (hW : ∀ k, (W k).Holds (w k)) (hP : ∀ q, (P₀.get q).Holds (p₀ q))
    (hK : ∀ q, (K.get q).Holds (omega q)) (q : Token) :
    ((readoutSecantColumns W P₀ K).get q).Encloses (readoutSecantColumn (embedding w) p₀ omega q) := by
  intro i
  have hMean := DyadicBounds.dotBounds_sound hP (fun q => hW (.inl (q, i)))
  simp only [readoutSecantColumns, Vector.get_ofFn, BoundVector.get_ofFn,
    readoutSecantColumn, sub_eq_add_neg]
  exact DyadicBounds.mul_sound (hK q)
    (DyadicBounds.add_sound (hW (.inl (q, i))) (DyadicBounds.neg_sound hMean))

def readoutSecantChannelMatrix (W : Coordinate pairs depth → DyadicBounds bits)
    (B : Vector (BoundVector pairs bits) 97) : BlockCoefficientColumns pairs bits :=
  BlockCoefficientColumns.ofFn fun i j =>
    DyadicBounds.dotBounds (fun q => (B.get q).get i) (fun q => embeddingBounds W q j)

theorem readoutSecantChannelMatrix_sound {W : Coordinate pairs depth → DyadicBounds bits}
    {w : Weights pairs depth} {B : Vector (BoundVector pairs bits) 97} {b : Token → Channel pairs → ℝ}
    (hW : ∀ k, (W k).Holds (w k)) (hB : ∀ q, (B.get q).Encloses (b q)) :
    (readoutSecantChannelMatrix W B).Encloses
      (fun i j => ∑ q, b q i * embedding w q j : Matrix (Channel pairs) (Channel pairs) ℝ) := by
  intro i j
  rw [readoutSecantChannelMatrix, BlockCoefficientColumns.get_ofFn]
  exact DyadicBounds.dotBounds_sound (fun q => hB q i) (fun q => hW (.inl (q, j)))

def midpointWeightBox (W : Coordinate pairs depth → DyadicBounds bits) : Coordinate pairs depth → DyadicBounds bits :=
  fun k => .point (((W k).lo + (W k).hi) / 2) bits

noncomputable def midpointWeights (W : Coordinate pairs depth → DyadicBounds bits) : Weights pairs depth :=
  fun k => ((((W k).lo + (W k).hi) / 2 : ℤ) : ℝ) / (DyadicBounds.scaleAt bits : ℝ)

theorem midpointWeightBox_sound (W : Coordinate pairs depth → DyadicBounds bits) (k : Coordinate pairs depth) :
    (midpointWeightBox W k).Holds (midpointWeights W k) :=
  DyadicBounds.point_sound _

end Transformer.Rotate90.CapriMini.Paired
