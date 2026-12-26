module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRowsFit

/-!
# A row at a limit of AdamW for a table of phases

Source: `review/flat_spectrum.md`, items WD10 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit. The statement is not there.

Let the factors satisfy the identity `decay · θ = -g / (|g| + ε)` of a limit for the table
`K i c = left i · right c`. A row of `U` with the reading `r` (`AnswersPhases`) has an energy of at
most `|r| - |r|² / n`, for `n` columns, so at most `n / 4`. That bounds what it sends to the kernel
of `V`, by `4 / 27 · |r|² / ε²`, and what the frame of the kernel pays in it. With `RowsFit` it has
one of the two bounds that `reading_nonneg` asks for (`exists_row_bound`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k index : Type*} [Fintype n] [Fintype k] [Fintype index] {eps decay : ℝ}

/-- A frame of the kernel of `V` does not see the rows of `G V`. -/
lemma sum_mul_frame_eq_zero {V : Matrix n k ℂ} {frame : index → k → ℂ}
    (isFrame : IsKernelFrame V frame) (G : Matrix m n ℂ) (row : m) (l : index) :
    ∑ j, (G * V) row j * frame l j = 0 := by
  have product : (G * V) *ᵥ frame l = 0 := by
    rw [← mulVec_mulVec, isFrame.kernel l, mulVec_zero]
  exact congrFun product row

/-- **What the limit says of one row of `U`**, for a table of phases with `columns` columns and
constants for which `RowsFit` holds: one of the two bounds that `reading_nonneg` asks for, with
`-gain |r|² / (ε decay)` on the right, a bound on what the row sends to the kernel of `V`, and one
on what a frame of the kernel pays in it. -/
theorem exists_row_bound [Fintype m] {Ω : Set (m × n)} {left : m → ℂ} {right : n → ℂ}
    {U : Matrix m k ℂ} {V : Matrix n k ℂ} {frame : index → k → ℂ} {gain : ℝ}
    (isFrame : IsKernelFrame V frame) (count_pos : 0 < Fintype.card index)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (left_unit : ∀ i, ‖left i‖ = 1) (right_unit : ∀ c, ‖right c‖ = 1)
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - vecMulVec left right)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - vecMulVec left right)) (pairCoords U V) q| + eps)))
    (fits : RowsFit (Fintype.card n) (Fintype.card index) (eps / decay) gain) (i : m) :
    ((∃ turn : ℝ, -(4 * Fintype.card index * turn *
          ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2) +
        turn ^ 2 * ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2 *
          frameCost (firstWeight eps decay (eps * decay / 100)
            (mask Ω (U * Vᴴ - vecMulVec left right)) V i) frame +
        2 * Fintype.card n * ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 ≤
          -(gain * ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2 /
            (eps * decay))) ∨
      ∃ turn most : ℝ, (∀ j part, firstWeight eps decay (eps * decay / 100)
          (mask Ω (U * Vᴴ - vecMulVec left right)) V i j part ≤ most) ∧
        -(4 * Fintype.card index * turn *
          ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2) +
        2 * (turn ^ 2 * ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2 *
          frameCost (firstWeight eps decay (eps * decay / 100)
            (mask Ω (U * Vᴴ - vecMulVec left right)) V i) frame) +
        2 * (∑ l, ‖∑ j, U i j * frame l j‖ ^ 2) *
          (∑ c, ‖mask Ω (U * Vᴴ - vecMulVec left right) i c‖ ^ 2 +
            2 * most * ∑ j, ‖U i j‖ ^ 2) ≤
          -(gain * ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2 /
            (eps * decay))) ∧
      ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 ≤
        4 / 27 * ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2 / eps ^ 2 ∧
      ∀ share bound : ℝ, 0 < share → Fintype.card n / 4 ≤ eps / decay * bound →
        frameCost (firstWeight eps decay (eps * decay / 100)
          (mask Ω (U * Vᴴ - vecMulVec left right)) V i) frame ≤
            eps * decay * costLevel (Fintype.card index) share (bound ^ 2 + 2 * bound) := by
  set G := mask Ω (U * Vᴴ - vecMulVec left right) with G_def
  set energy := -∑ place : k × Bool, reIm ((G * V) i place.1) place.2 *
    reIm (U i place.1) place.2 with energy_def
  set errors := ∑ c, ‖G i c‖ ^ 2
  set square := ‖reading G right i‖
  set sent := ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2
  set high := (∑ j, ‖(G * V) i j‖ ^ 2) / eps ^ 2
  have ratio_pos : 0 < eps / decay := div_pos eps_pos decay_pos
  have count_pos' : (0 : ℝ) < Fintype.card index := by exact_mod_cast count_pos
  have energy_le : energy + errors ≤ square := row_energy_add_le left_unit i
  have square_le : square ^ 2 ≤ Fintype.card n * errors := norm_reading_sq_le G right_unit i
  have errors_nonneg : 0 ≤ errors := by positivity
  have sent_nonneg : 0 ≤ sent := by positivity
  obtain ⟨middle, middle_eq⟩ : ∃ middle : ℝ, middle * eps = decay * energy :=
    ⟨decay * energy / eps, by field_simp⟩
  have energy_eq : eps / decay * middle = energy := by
    field_simp
    linarith
  have places (place : k × Bool) : decay * reIm (U i place.1) place.2 =
      -(reIm ((G * V) i place.1) place.2 / (|reIm ((G * V) i place.1) place.2| + eps)) := by
    have := limit (Sum.inl (i, place.1), place.2)
    rwa [pairField_pairCoords] at this
  obtain ⟨peak, peak_nonneg, single, -, peak_le, above, below, weights_le, quarter, cubic⟩ :=
    isFrame.exists_peak_escape_le eps_pos decay_pos places (sum_mul_frame_eq_zero isFrame G i)
      middle_eq
  have middle_nonneg := peak_nonneg.trans peak_le
  have cost (share : ℝ) (share_pos : 0 < share) : frameCost (firstWeight eps decay
      (eps * decay / 100) G V i) frame ≤ eps * decay * costLevel (Fintype.card index) share high :=
    frameCost_le_costLevel isFrame eps_pos decay_pos share_pos _
  have high_nonneg : 0 ≤ high := by positivity
  have bessel := isFrame.bessel (U i)
  have escape_le : decay ^ 2 * sent ≤ middle :=
    (mul_le_mul_of_nonneg_left bessel (sq_nonneg decay)).trans weights_le
  refine ⟨?_, ?_, fun share bound share_pos bound_ge => ?_⟩
  · obtain ⟨share, share_pos, first | second⟩ := fits square errors middle peak high
      (decay ^ 2 * sent) (norm_nonneg _) errors_nonneg peak_nonneg (by positivity)
      (by rw [energy_eq]; exact energy_le) square_le peak_le above below escape_le quarter cubic
    · exact Or.inl ⟨_, plain_row_le eps_pos decay_pos (costLevel_pos count_pos' share_pos
        high_nonneg) (sq_nonneg _) (cost share share_pos) rfl first⟩
    · exact Or.inr ⟨_, _, fun j part => coordinateWeight_le eps_pos decay_pos peak_nonneg
        (single (j, part)), rescaled_row_le eps_pos decay_pos (costLevel_pos count_pos' share_pos
          high_nonneg) (by nlinarith) (sq_nonneg _) sent_nonneg (cost share share_pos) rfl weights_le
            second⟩
  · have scaled : decay ^ 2 * sent ≤ 4 / 27 * middle ^ 2 := by
      rcases middle_nonneg.eq_or_lt with zero | positive
      · rw [← zero] at escape_le ⊢
        linarith
      · refine le_of_mul_le_mul_right ?_ positive
        have := mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg peak] : middle ≤ high)
          (by positivity : 0 ≤ decay ^ 2 * sent)
        linarith
    have read : (eps / decay * middle) ^ 2 ≤ square ^ 2 :=
      pow_le_pow_left₀ (by positivity) (by linarith) 2
    rw [le_div_iff₀ (by positivity)]
    have value : sent * eps ^ 2 = (eps / decay) ^ 2 * (decay ^ 2 * sent) := by field_simp
    rw [value]
    nlinarith [mul_le_mul_of_nonneg_left scaled (sq_nonneg (eps / decay))]
  · have quarter_le : energy ≤ Fintype.card n / 4 := by
      rcases (Nat.cast_nonneg (α := ℝ) (Fintype.card n)).eq_or_lt with zero | positive
      · rw [← zero] at square_le ⊢
        nlinarith [norm_nonneg (reading G right i)]
      · refine le_of_mul_le_mul_left ?_ positive
        nlinarith [sq_nonneg (square - Fintype.card n / 2)]
    have middle_le : middle ≤ bound := by
      refine le_of_mul_le_mul_left ?_ ratio_pos
      linarith
    refine (cost share share_pos).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
    unfold costLevel
    have : high ≤ bound ^ 2 + 2 * bound := by nlinarith
    gcongr

/-- The kernel of `(1, 0)`, for one row of `G V`. -/
example := sum_mul_frame_eq_zero (V := !![(1 : ℂ), 0]) (index := Fin 1) (frame := fun _ => ![0, 1])
  ⟨fun _ => by ext; simp [Matrix.mulVec, dotProduct], by simp, fun row => by simp⟩
  (!![2] : Matrix (Fin 1) (Fin 1) ℂ) 0 0

end Transformer.Grokking.Protocol.AdamConvergence
