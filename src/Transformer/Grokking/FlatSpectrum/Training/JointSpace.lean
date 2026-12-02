module

public import Transformer.Grokking.FlatSpectrum.Training.FactorSpace

/-!
# The factors and the answer code as one Euclidean space

Source: `review/flat_spectrum.md`, *Joint full-gradient training of an answer code*.
The Łojasiewicz convergence theorem of `Transformer.Landscape.SaddleAvoidance` lives in a
real inner product space. A joint state `((U, V), code)` becomes one vector of
`EuclideanSpace ℂ (((m ⊕ n) × k) ⊕ C)`: the left summand lists `W = [U; V]` as in
`FactorSpace`, and the right summand lists the code. `jointParts` reads the state off and
`jointFlatten` is its inverse. Both are continuous, `jointParts` is real-linear, the
squared norm is `‖U‖² + ‖V‖² + Σ_q |code q|²` (`norm_sq_eq_jointParts`), and the real inner
product is `⟨U, U'⟩ + ⟨V, V'⟩ + Σ_q Re(conj(code q) code' q)` (`real_inner_eq_jointParts`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

variable {m n k C : Type*}

/-- One vector for the factors and the answer code. -/
abbrev JointSpace (m n k C : Type*) := EuclideanSpace ℂ (((m ⊕ n) × k) ⊕ C)

/-- The factor part of a joint vector, as a vector of the factor space. -/
def jointFactorVec (x : JointSpace m n k C) : EuclideanSpace ℂ ((m ⊕ n) × k) :=
  WithLp.toLp 2 fun ij => x (Sum.inl ij)

/-- The joint state `((U, V), code)` listed by a joint vector. -/
def jointParts (x : JointSpace m n k C) : (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ) :=
  (factors (jointFactorVec x), fun q => x (Sum.inr q))

/-- The joint vector that lists a joint state. -/
def jointFlatten (s : (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ)) : JointSpace m n k C :=
  WithLp.toLp 2 (Sum.elim (fun ij => flatten s.1 ij) s.2)

lemma jointParts_flatten (s : (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ)) :
    jointParts (jointFlatten s) = s := by
  obtain ⟨⟨U, V⟩, c⟩ := s
  refine Prod.ext (Prod.ext ?_ ?_) ?_
  · ext i j; simp [jointParts, jointFlatten, jointFactorVec, factors, flatten, stack]
  · ext i j; simp [jointParts, jointFlatten, jointFactorVec, factors, flatten, stack]
  · funext q; simp [jointParts, jointFlatten, jointFactorVec, factors, flatten, stack]

lemma jointFlatten_parts (x : JointSpace m n k C) : jointFlatten (jointParts x) = x := by
  ext (⟨i | i, j⟩ | q) <;> simp [jointParts, jointFlatten, jointFactorVec, factors, flatten, stack]

lemma continuous_jointParts :
    Continuous (jointParts : JointSpace m n k C → (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ)) :=
  (continuous_factors.comp ((PiLp.continuous_toLp 2 _).comp
    (continuous_pi fun ij => PiLp.continuous_apply 2 _ (Sum.inl ij)))).prodMk
    (continuous_pi fun q => PiLp.continuous_apply 2 _ (Sum.inr q))

lemma jointParts_add (x y : JointSpace m n k C) :
    jointParts (x + y) = (((jointParts x).1.1 + (jointParts y).1.1,
      (jointParts x).1.2 + (jointParts y).1.2), (jointParts x).2 + (jointParts y).2) := by
  refine Prod.ext (Prod.ext ?_ ?_) ?_
  · ext i j; simp [jointParts, jointFactorVec, factors]
  · ext i j; simp [jointParts, jointFactorVec, factors]
  · funext q; simp [jointParts, jointFactorVec, factors]

lemma jointParts_sub (x y : JointSpace m n k C) :
    jointParts (x - y) = (((jointParts x).1.1 - (jointParts y).1.1,
      (jointParts x).1.2 - (jointParts y).1.2), (jointParts x).2 - (jointParts y).2) := by
  refine Prod.ext (Prod.ext ?_ ?_) ?_
  · ext i j; simp [jointParts, jointFactorVec, factors]
  · ext i j; simp [jointParts, jointFactorVec, factors]
  · funext q; simp [jointParts, jointFactorVec, factors]

lemma jointParts_smul (t : ℝ) (x : JointSpace m n k C) :
    jointParts (t • x) = ((t • (jointParts x).1.1, t • (jointParts x).1.2),
      t • (jointParts x).2) := by
  refine Prod.ext (Prod.ext ?_ ?_) ?_
  · ext i j; simp [jointParts, jointFactorVec, factors]
  · ext i j; simp [jointParts, jointFactorVec, factors]
  · funext q; simp [jointParts, jointFactorVec, factors]

variable [Fintype m] [Fintype n] [Fintype k] [Fintype C]

/-- The squared norm of the joint space is `‖U‖² + ‖V‖² + Σ_q |code q|²`. -/
lemma norm_sq_eq_jointParts (x : JointSpace m n k C) :
    ‖x‖ ^ 2 = frobeniusSq (jointParts x).1.1 + frobeniusSq (jointParts x).1.2 +
      ∑ q, ‖(jointParts x).2 q‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, jointParts, ←
    norm_sq_eq_frobeniusSq_factors, EuclideanSpace.norm_sq_eq]
  rfl

/-- `|a + b|² = |a|² + 2 Re(conj a b) + |b|²`. -/
lemma norm_add_sq_complex (a b : ℂ) :
    ‖a + b‖ ^ 2 = ‖a‖ ^ 2 + 2 * (star a * b).re + ‖b‖ ^ 2 := by
  simp only [Complex.sq_norm, Complex.normSq_apply, Complex.add_re, Complex.add_im,
    Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
  ring

/-- The real inner product of the joint space. -/
lemma real_inner_eq_jointParts (x y : JointSpace m n k C) :
    inner ℝ x y = pairing (jointParts x).1.1 (jointParts y).1.1 +
      pairing (jointParts x).1.2 (jointParts y).1.2 +
        ∑ q, (star ((jointParts x).2 q) * (jointParts y).2 q).re := by
  have h := norm_add_sq_real x y
  rw [norm_sq_eq_jointParts, norm_sq_eq_jointParts, norm_sq_eq_jointParts, jointParts_add,
    frobeniusSq_add, frobeniusSq_add] at h
  simp only [Pi.add_apply, norm_add_sq_complex, Finset.sum_add_distrib, ← Finset.mul_sum] at h
  linarith

end Transformer.Grokking.FlatSpectrum.Training
