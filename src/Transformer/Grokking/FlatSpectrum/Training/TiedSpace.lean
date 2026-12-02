module

public import Transformer.Grokking.FlatSpectrum.Training.TiedCode
public import Transformer.Grokking.FlatSpectrum.Training.JointSpace

/-!
# The tied state as one Euclidean vector, and as a joint state

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 1.
A tied state `((U, V), code, v)` is one vector of `JointSpace C C k (C ⊕ C)`. The factors fill
the factor part and the code and its partner `v` fill the two halves of the code part
(`tiedState`, `tiedFlatten`). The real inner product is
`⟨U, U'⟩ + ⟨V, V'⟩ + Σ_q Re(conj(code q) code' q) + Σ_q Re(conj(v q) v' q)`
(`real_inner_eq_tiedState`).

The tied model is a joint model whose left factor is `[code U]`, right factor `[v V]` and
readout `code` (`tiedEmbed`, `jointParts_tiedEmbed`). This map is real-linear and does not
shrink norms (`norm_le_norm_tiedEmbed`). Its product is `code vᴴ + U Vᴴ`
(`fromCols_mul_conjTranspose_fromCols`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

variable {C k : Type*}

/-- The tied state listed by a joint vector. -/
def tiedState (x : JointSpace C C k (C ⊕ C)) : TiedCodeState C k :=
  ((jointParts x).1, fun q => (jointParts x).2 (Sum.inl q), fun q => (jointParts x).2 (Sum.inr q))

/-- The joint vector that lists a tied state. -/
def tiedFlatten (s : TiedCodeState C k) : JointSpace C C k (C ⊕ C) :=
  jointFlatten (s.1, Sum.elim s.2.1 s.2.2)

lemma tiedState_flatten (s : TiedCodeState C k) : tiedState (tiedFlatten s) = s := by
  obtain ⟨UV, c, v⟩ := s
  simp only [tiedState, tiedFlatten, jointParts_flatten, Sum.elim_inl, Sum.elim_inr]

lemma tiedState_sub (x y : JointSpace C C k (C ⊕ C)) :
    tiedState (x - y) = (((tiedState x).1.1 - (tiedState y).1.1,
      (tiedState x).1.2 - (tiedState y).1.2), (tiedState x).2.1 - (tiedState y).2.1,
        (tiedState x).2.2 - (tiedState y).2.2) := by
  simp only [tiedState, jointParts_sub, Pi.sub_apply]
  rfl

lemma tiedState_smul (t : ℝ) (x : JointSpace C C k (C ⊕ C)) :
    tiedState (t • x) = ((t • (tiedState x).1.1, t • (tiedState x).1.2), t • (tiedState x).2.1,
      t • (tiedState x).2.2) := by
  simp only [tiedState, jointParts_smul, Pi.smul_apply]
  rfl

lemma continuous_tiedState :
    Continuous (tiedState : JointSpace C C k (C ⊕ C) → TiedCodeState C k) :=
  continuous_jointParts.fst.prodMk
    ((continuous_pi fun q => (continuous_apply (Sum.inl q)).comp continuous_jointParts.snd).prodMk
      (continuous_pi fun q => (continuous_apply (Sum.inr q)).comp continuous_jointParts.snd))

variable [Fintype C] [Fintype k]

/-- The real inner product of two tied vectors. -/
lemma real_inner_eq_tiedState (x y : JointSpace C C k (C ⊕ C)) :
    inner ℝ x y = pairing (tiedState x).1.1 (tiedState y).1.1 +
      pairing (tiedState x).1.2 (tiedState y).1.2 +
        ∑ q, (star ((tiedState x).2.1 q) * (tiedState y).2.1 q).re +
          ∑ q, (star ((tiedState x).2.2 q) * (tiedState y).2.2 q).re := by
  rw [real_inner_eq_jointParts, Fintype.sum_sum_type, ← add_assoc]
  rfl

/-- The joint state of a tied state: left factor `[code U]`, right factor `[v V]`, readout
`code`. -/
def tiedEmbed : JointSpace C C k (C ⊕ C) →ₗ[ℝ] JointSpace C C (Unit ⊕ k) C where
  toFun x := jointFlatten ((fromCols (replicateCol Unit (tiedState x).2.1) (tiedState x).1.1,
    fromCols (replicateCol Unit (tiedState x).2.2) (tiedState x).1.2), (tiedState x).2.1)
  map_add' x y := by
    ext (⟨i | i, _ | j⟩ | q) <;>
      simp [jointFlatten, flatten, stack, tiedState, jointParts, jointFactorVec, factors]
  map_smul' t x := by
    ext (⟨i | i, _ | j⟩ | q) <;>
      simp [jointFlatten, flatten, stack, tiedState, jointParts, jointFactorVec, factors]

omit [Fintype C] [Fintype k] in
lemma jointParts_tiedEmbed (x : JointSpace C C k (C ⊕ C)) :
    jointParts (tiedEmbed x) = ((fromCols (replicateCol Unit (tiedState x).2.1) (tiedState x).1.1,
      fromCols (replicateCol Unit (tiedState x).2.2) (tiedState x).1.2), (tiedState x).2.1) :=
  jointParts_flatten _

/-- `‖[x P]‖² = Σ |x_i|² + ‖P‖²`. -/
lemma frobeniusSq_fromCols_replicateCol (x : C → ℂ) (P : Matrix C k ℂ) :
    frobeniusSq (fromCols (replicateCol Unit x) P) = ∑ q, ‖x q‖ ^ 2 + frobeniusSq P := by
  simp [frobeniusSq, Fintype.sum_sum_type, Finset.sum_add_distrib]

omit [Fintype C] in
/-- `[x P] [y Q]ᴴ = x yᴴ + P Qᴴ`. -/
lemma fromCols_mul_conjTranspose_fromCols (x y : C → ℂ) (P Q : Matrix C k ℂ) :
    fromCols (replicateCol Unit x) P * (fromCols (replicateCol Unit y) Q)ᴴ =
      tiedCodeOffset x y + P * Qᴴ := by
  rw [conjTranspose_fromCols_eq_fromRows_conjTranspose, fromCols_mul_fromRows,
    conjTranspose_replicateCol, ← vecMulVec_eq]
  rfl

/-- The tied embedding does not shrink norms: it lists the code twice. -/
lemma norm_le_norm_tiedEmbed (x : JointSpace C C k (C ⊕ C)) : ‖x‖ ≤ ‖tiedEmbed x‖ := by
  refine (pow_le_pow_iff_left₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).1 ?_
  rw [norm_sq_eq_jointParts, norm_sq_eq_jointParts, jointParts_tiedEmbed,
    frobeniusSq_fromCols_replicateCol, frobeniusSq_fromCols_replicateCol, Fintype.sum_sum_type]
  have h : 0 ≤ ∑ q, ‖(tiedState x).2.1 q‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  change _ ≤ ∑ q, ‖(tiedState x).2.1 q‖ ^ 2 + frobeniusSq (tiedState x).1.1 +
    (∑ q, ‖(tiedState x).2.2 q‖ ^ 2 + frobeniusSq (tiedState x).1.2) +
      ∑ q, ‖(tiedState x).2.1 q‖ ^ 2
  simp only [tiedState] at h ⊢
  linarith

end Transformer.Grokking.FlatSpectrum.Training
