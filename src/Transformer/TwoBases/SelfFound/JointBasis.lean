module

public import Transformer.TwoBases.SelfFound.JointScales

/-!
# With one wave every basis of the functions of the denominator is as good as the table

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`tableNetwork` has one additive wave and, for each of the `96` denominators, one unit of the first
layer that answers to it alone. `basisNetwork` has the same wave and the same scales, and in place
of the lines of the table any `96` orthonormal functions of `b`.

* `jointScores_basisNetwork`, `jointLoss_basisNetwork`: it gives every score that the table gives,
  and it has the same loss at every weight decay.
* `eventually_jointLoss_basis_le`: where the table is a local minimum, it is one too.

The `96` Dirichlet characters are such functions (`exists_basis_of_characters`). So for one wave the
table and the characters are two places in one family of networks with the same answers and the same
loss, and neither the loss nor the weight decay prefers one of them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} {living : Finset (ZMod 97)ˣ} (wave : AddChar (ZMod 97) ℂ)
  (place : living ↪ k) (unit : l) (lines : living → (ZMod 97)ˣ → ℂ) (first second : Fin 3 → ℂ)

open scoped Classical in
/-- One additive wave, and in the first layer one unit for each of the functions `lines` of `b`,
with the numerators that suit it best (`partner`). The scales are those of `tableNetwork`. -/
noncomputable def basisNetwork : AllWeights k l := WithLp.toLp 2 fun
  | .inl (j, .inl a) => ∑ b, if place b = j then first 0 * partner wave (lines b) a else 0
  | .inl (j, .inr (.inl b')) => ∑ b, if place b = j then first 1 * lines b b' else 0
  | .inl (j, .inr (.inr channel)) => ∑ b, if place b = j then
      if channel = 0 then first 2 else 0 else 0
  | .inr index => tableNetwork wave place unit first second (.inr index)

lemma numerators_basis (b) (a : ZMod 97) :
    numerators (basisNetwork wave place unit lines first second) (place b) a =
      first 0 * partner wave (lines b) a := by
  simp [numerators, basisNetwork]

lemma denominators_basis (b) (b' : (ZMod 97)ˣ) :
    denominators (basisNetwork wave place unit lines first second) (place b) b' =
      first 1 * lines b b' := by
  simp [denominators, basisNetwork]

lemma writes_basis (b) : writes (basisNetwork wave place unit lines first second) (place b) =
    writes (tableNetwork wave place unit first second) (place b) := by
  ext channel
  rw [writes_table]
  simp [writes, basisNetwork]

lemma bond_basis (b) : bond place unit (basisNetwork wave place unit lines first second) b =
    second 0 * first 2 := by
  rw [← bond_table wave place unit first second b, bond, writes_basis]
  rfl

variable {lines} (full : ∀ b, b ∈ living)
  (orthonormal : ∀ i j, ∑ b, lines i b * conj (lines j b) = if i = j then 1 else 0)

include full orthonormal in
/-- Orthonormal functions of `b`, as many as there are values of `b`, are a complete system. -/
lemma sum_conj_lines (b b' : (ZMod 97)ˣ) :
    ∑ i, conj (lines i b) * lines i b' = if b = b' then 1 else 0 := by
  let matrix : Matrix living (ZMod 97)ˣ ℂ := Matrix.of lines
  have rows : matrix * matrix.conjTranspose = 1 := by
    ext i j
    rw [Matrix.mul_apply, Matrix.one_apply, ← orthonormal i j]
    rfl
  have columns := (Matrix.mul_eq_one_comm_of_card_eq _ _ _ (by
    rw [Fintype.card_coe, eq_univ_iff_forall.mpr full, card_univ])).mp rows
  have h := congrFun (congrFun columns b) b'
  rwa [Matrix.mul_apply, Matrix.one_apply] at h

include full orthonormal in
/-- What the second layer reads of `a` and `b` is the same as from the table. -/
lemma livingRead_basis (pair : Pair) :
    livingRead place unit (basisNetwork wave place unit lines first second) pair =
      livingRead place unit (tableNetwork wave place unit first second) pair := by
  rw [livingRead_table, ite_eq_left (full _), livingRead]
  simp only [bond_basis, numerators_basis, denominators_basis]
  have total : ∑ i, partner wave (lines i) pair.1 * lines i pair.2 =
      ((√97 : ℝ) : ℂ)⁻¹ * wave (pair.1 / (pair.2 : ZMod 97)) := by
    simp only [partner, mul_assoc, ← mul_sum, sum_mul]
    rw [sum_comm]
    simp only [← mul_sum, sum_conj_lines full orthonormal, mul_ite, mul_one, mul_zero, sum_ite_eq',
      mem_univ, ite_true]
  rw [← total, mul_sum]
  exact sum_congr rfl fun i _ => by ring

variable [Fintype k] [Fintype l]

lemma restSquares_basis :
    restSquares place unit (basisNetwork wave place unit lines first second) = 0 := by
  refine restSquares_eq_zero (fun j outside index => ?_)
    fun u outside index => second_table_eq_zero wave place unit first second outside index
  have h (b) : place b ≠ j := fun same => outside ⟨b, same⟩
  rcases index with a | b | channel <;> simp [basisNetwork, h]

include full orthonormal in
/-- **With one wave every basis gives the scores of the table.** -/
theorem jointScores_basisNetwork (question : Question) (candidate : ZMod 97) :
    jointScores (basisNetwork wave place unit lines first second) question candidate =
      jointScores (tableNetwork wave place unit first second) question candidate := by
  rw [jointScores_eq_living (restSquares_basis wave place unit first second),
    jointScores_eq_living (restSquares_table wave place unit first second),
    livingRead_basis wave place unit first second full orthonormal]
  rfl

omit [Fintype k] [Fintype l] in
include orthonormal in
/-- Each unit has the squares of a unit of the table. -/
lemma firstSquares_basis {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) (b) :
    firstSquares (basisNetwork wave place unit lines first second) (place b) =
      firstSquares (tableNetwork wave place unit first second) (place b) := by
  have one : size (lines b) ^ 2 = 1 := by
    have h := orthonormal b b
    simp only [Complex.mul_conj', ite_true] at h
    rw [size_sq_eq_sum]
    exact Complex.ofReal_injective (by push_cast; exact h)
  have best : size (fun a => partner wave (lines b) a) ^ 2 = 1 := by
    rw [show size _ = _ from (EuclideanSpace.norm_eq _).symm, norm_partner wave_ne, one]
  rw [firstSquares_table, firstSquares, writes_basis, size_writes_table,
    funext (numerators_basis wave place unit lines first second b),
    funext (denominators_basis wave place unit lines first second b), size_sq_mul, size_sq_mul, one,
    best, mul_one, mul_one]

include full orthonormal in
/-- **With one wave every basis has the loss of the table**, at every weight decay. -/
theorem jointLoss_basisNetwork {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    (decay : ℝ) :
    jointLoss decay (basisNetwork wave place unit lines first second) =
      jointLoss decay (tableNetwork wave place unit first second) := by
  have second_eq : secondSquares (basisNetwork wave place unit lines first second) unit =
      secondSquares (tableNetwork wave place unit first second) unit := rfl
  simp only [jointLoss, jointError, jointScores_basisNetwork wave place unit first second full
    orthonormal, norm_sq_eq_living_add_rest place unit, restSquares_basis, restSquares_table,
    firstSquares_basis place unit first second orthonormal wave_ne, second_eq]

include full orthonormal in
/-- **With one wave every basis is a local minimum where the table is one.** -/
theorem eventually_jointLoss_basis_le [Nonempty living] {wave : AddChar (ZMod 97) ℂ}
    (wave_ne : wave ≠ 1) {decay : ℝ} (decay_pos : 0 < decay)
    (critical : gradient (jointLoss decay) (tableNetwork wave place unit first second) = 0)
    (below : jointLoss decay (tableNetwork wave place unit first second) < 903264 / 2) :
    ∀ᶠ weights in 𝓝 (basisNetwork wave place unit lines first second),
      jointLoss decay (basisNetwork wave place unit lines first second) +
        decay / 4 * restSquares place unit weights ≤ jointLoss decay weights := by
  obtain ⟨radius, radius_pos, first_norm, second_norm, product, shallow, deep, decay_eq⟩ :=
    scales_of_critical decay_pos critical below
  have height_pos : 0 < √living.card * radius := by
    refine mul_pos ?_ radius_pos
    rw [Real.sqrt_pos, Nat.cast_pos, ← Fintype.card_coe]
    exact Fintype.card_pos
  have table := oneWaveAtRest_table place unit wave_ne radius_pos height_pos first_norm second_norm
  have read := livingRead_basis wave place unit first second full orthonormal
  refine eventually_jointLoss_le_of_atRest place unit wave_ne radius_pos rfl
    { bond := fun b => by rw [bond_basis, norm_mul, second_norm, first_norm]
      numerators := fun i j => ?_
      partners := fun i j => ?_
      single := fun other differs => by simp only [read]; exact table.single other differs
      amount := by simp only [read]; exact table.amount
      summands := table.summands
      outs := table.outs
      first := fun b => by
        rw [firstSquares_basis place unit first second orthonormal wave_ne, table.first]
      second := table.second }
    (restSquares_basis wave place unit first second) ?_ shallow
    (by linarith [Real.sqrt_nonneg (97 : ℝ)]) decay_eq
  · have vector (i) : numeratorVector place (basisNetwork wave place unit lines first second) i =
        first 0 • partner wave (lines i) := by
      ext a
      exact numerators_basis wave place unit lines first second i a
    rw [vector, vector, inner_smul_left, inner_smul_right, inner_partner wave_ne, orthonormal,
      ← mul_assoc, Complex.conj_mul', first_norm]
    split_ifs <;> simp
  · have h : ∑ b, first 1 * lines i b * conj (first 1 * lines j b) =
        first 1 * conj (first 1) * ∑ b, lines i b * conj (lines j b) := by
      rw [mul_sum]
      exact sum_congr rfl fun b _ => by rw [map_mul]; ring
    simp only [partnerVector, inner_partner wave_ne, denominators_basis]
    rw [h, orthonormal, Complex.mul_conj', first_norm]
    split_ifs <;> simp
  · rw [jointLoss_basisNetwork place unit first second full orthonormal wave_ne,
      jointLoss_tableNetwork place unit first second, product]
    simp only [first_norm, second_norm, Complex.ofReal_re, Complex.norm_real, Real.norm_eq_abs,
      sq_abs]
    rw [add_assoc, rest_value rfl decay_eq]

end Transformer.TwoBases.SelfFound
