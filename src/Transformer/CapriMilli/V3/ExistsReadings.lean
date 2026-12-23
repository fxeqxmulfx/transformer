module

public import Transformer.CapriMilli.V3.ExistsWeights

/-!
# Weights that answer: the table and the attention of block `0`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. At every scale the table's rows are the desired ones (`tableRow_weights`), a
head weighs the three positions by its gaze, whatever the tokens are (`attentionWeight_weights`),
and the attention of block `0` writes at the third position the difference of the first two
logarithms, after RMSNorm (`attentionWrite_difference`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Capri (Channel Head HeadChannel Layer Row rowEps)
open Landscape.Neural (dense meanSquare rmsNorm)

variable {shape : Shape} (plan : Plan shape) (activationBound scale : ℝ)

/-- **The table's rows.** -/
theorem tableRow_weights (residue : ZMod 97)
    (below : meanSquare (spread plan.channels (plan.rowValues residue)) < 1) :
    tableRow (plan.weights activationBound scale) (residueToken residue) =
      spread plan.channels (plan.rowValues residue) := by
  have token : (((residueToken (shape := shape) residue).val : ℕ) : ZMod 97) = residue :=
    ZMod.natCast_zmod_val residue
  unfold tableRow
  simp only [weights, token]
  exact rmsNorm_unnormalize rowEps_pos below

/-- A matrix that reads one channel. -/
private theorem dense_single {row : Row (divisionShape shape).toShape ℝ} {output : Type}
    (channel : Channel (divisionShape shape).toShape) (column : output → ℝ) (at_output : output) :
    dense (fun input output => if input = channel then column output else 0) row at_output =
      row channel * column at_output := by
  simp [dense]

variable {block : Layer (divisionShape shape).toShape}
  {head : Head (divisionShape shape).toShape} {row : Row (divisionShape shape).toShape ℝ}

private theorem projected_query (one : row (plan.channels (.inr .constant)) = 1)
    (output : HeadChannel (divisionShape shape).toShape) :
    projected (plan.weights activationBound scale) block 0 row (head, output) =
      queryOf (divisionShape shape) (gazeOf block head) output := by
  have value := dense_single (row := row) (output := HeadChannel (divisionShape shape).toShape)
    (plan.channels (.inr .constant)) (queryOf (divisionShape shape) (gazeOf block head)) output
  rw [one, one_mul] at value
  exact value

private theorem projected_key (one : row (plan.channels (.inr .constant)) = 1)
    (output : HeadChannel (divisionShape shape).toShape) :
    projected (plan.weights activationBound scale) block 1 row (head, output) =
      aim (divisionShape shape) 0 output := by
  have value := dense_single (row := row) (output := HeadChannel (divisionShape shape).toShape)
    (plan.channels (.inr .constant)) (aim (divisionShape shape) 0) output
  rw [one, one_mul] at value
  exact value

private theorem projected_exponent (first : block.val = 0)
    (output : HeadChannel (divisionShape shape).toShape) :
    projected (plan.weights activationBound scale) block 2 row (head, output) =
      row (plan.channels (.inr .exponent)) * aim (divisionShape shape) 0 output := by
  rw [← dense_single (row := row) (output := HeadChannel (divisionShape shape).toShape)
    (plan.channels (.inr .exponent)) (aim (divisionShape shape) 0) output]
  simp only [projected, dense, weights, first, ite_true]
  rfl

/-- **The weights of a head at the third position are those of its gaze**, whatever the tokens
are. -/
theorem attentionWeight_weights {visible : Fin (2 + 1) → Row (divisionShape shape).toShape ℝ}
    (one : ∀ key, visible key (plan.channels (.inr .constant)) = 1) (key : Fin (2 + 1)) :
    attentionWeight (plan.weights activationBound scale) block head 2 visible key =
      gazeWeight (sharpness (divisionShape shape) 2) (gazeOf block head) key := by
  have scores (other : Fin (2 + 1)) :
      score (plan.weights activationBound scale) block head 2 visible other =
        gazeScore (sharpness (divisionShape shape) 2) (gazeOf block head) other := by
    have query := projected_query plan activationBound scale (block := block) (head := head)
      (one (Fin.last 2))
    cases gaze : gazeOf block head with
    | none =>
      rw [gaze] at query
      exact score_of_zero query other
    | some place =>
      rw [gaze] at query
      rw [score_of_aim rfl rfl query
        (fun earlier => projected_key plan activationBound scale (one earlier)), gazeScore,
        Nat.cast_ofNat, sub_add_cancel]
  simp only [attentionWeight, gazeWeight, scores]

/-- Writing a mixture along a vector of length `1` and reading it off along the same vector. -/
private theorem sum_read {key channel : Type} [Fintype key] [Fintype channel]
    (share value : key → ℝ) (factor : ℝ) {along : channel → ℝ}
    (unit : ∑ place, along place * along place = 1) :
    ∑ place, (∑ other, share other * (value other * along place)) * (factor * along place) =
      factor * ∑ other, share other * value other := by
  have pull (place : channel) : ∑ other, share other * (value other * along place) =
      (∑ other, share other * value other) * along place := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun other _ => by ring
  calc _ = ∑ place, factor * (∑ other, share other * value other) *
        (along place * along place) := Finset.sum_congr rfl fun place _ => by rw [pull]; ring
    _ = _ := by rw [← Finset.mul_sum, unit, mul_one]

/-- A sum over the heads that only the first three enter. -/
private theorem sum_first_three {count : ℕ} (three : 3 ≤ count) (term : Fin 3 → ℝ) :
    ∑ head : Fin count, (if few : head.val < 3 then term ⟨head.val, few⟩ else 0) =
      ∑ look, term look := by
  obtain ⟨rest, rfl⟩ := Nat.exists_eq_add_of_le three
  rw [Fin.sum_univ_add]
  simp

/-- **The attention of block `0`** writes the difference of the logarithms of the first two
tokens, after RMSNorm. The mixture is that of `exists_difference_mix`. -/
theorem attentionWrite_difference (three : 3 ≤ (shape.heads : ℕ))
    (mixes : ∀ value : Fin 3 → ℝ, ∑ look, plan.differenceMix look * ∑ position,
      gazeWeight (sharpness (divisionShape shape) 2) (differenceGaze look) position *
        value position = value 0 - value 1)
    {visible : Fin (2 + 1) → Row (divisionShape shape).toShape ℝ}
    (one : ∀ key, visible key (plan.channels (.inr .constant)) = 1) (first : block.val = 0) :
    attentionWrite (plan.weights activationBound scale) block 2 visible =
      spread plan.channels (Pi.single (.inr .difference)
        (squash rowEps (Fintype.card (Channel (divisionShape shape).toShape))
          (visible 0 (plan.channels (.inr .exponent)) -
            visible 1 (plan.channels (.inr .exponent))))) := by
  rw [← rmsNorm_single, attentionWrite]
  congr 1
  funext output
  by_cases here : output = plan.channels (.inr .difference)
  · rw [here, spread_apply, Pi.single_eq_same, ← mixes fun key =>
      visible key (plan.channels (.inr .exponent)), ← sum_first_three three, dense,
      Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun head _ => ?_
    simp only [weights, first, ite_true, mixedValues]
    split_ifs with few
    · have value (key : Fin (2 + 1)) := projected_exponent plan activationBound scale
        (head := head) (row := visible key) first
      have gaze : gazeOf 0 head = differenceGaze ⟨head.val, few⟩ := by
        obtain ⟨number, inside⟩ := head
        interval_cases number <;> rfl
      simp only [attentionWeight_weights plan activationBound scale one, value, first, gaze]
      exact sum_read _ _ _ ((sum_aim_mul 0 0).trans (by rw [sub_self, Real.cos_zero]))
    · simp
  · rw [spread_single_of_ne _ _ here]
    simp [dense, weights, here, first]

end Transformer.CapriMilli.V3.Plan
