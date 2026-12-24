module

public import Transformer.CapriMilli.Wide.StageBall
public import Transformer.CapriMilli.Wide.StageCost

/-!
# A much wider Capri-Milli at one learning rate: nearly orthogonal rows of the classes

`EvenRows size rows`: the rows of the classes have squared lengths between `size` and `2 size`,
and two different rows pair to at most `size / 6`. Then the slope of the loss of a question in
its write

* points away from the row of the right class, against every other row at once, by at least
  `scale · size / 2` times the probability of the wrong classes
  (`EvenRows.costSlope_difference_le`);
* is at most `scale · 5 / 2 √size` times this probability
  (`EvenRows.abs_costSlope_dotProduct_le`).

The rows are free here. In the network they are the normalized rows of a table that starts small
(`JointRateFit.lean`).
-/

@[expose] public section

open Transformer.Grokking.Geometry (crossEntropy_eq_neg_log_probability probability probability_pos
  sum_probability)
open Transformer.Landscape.Neural (crossEntropy)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category]

/-- Rows of squared lengths between `size` and `2 size` whose pairings are at most `size / 6`. -/
structure EvenRows (size : ℝ) (rows : category → channel → ℝ) : Prop where
  low : ∀ row, size ≤ rows row ⬝ᵥ rows row
  high : ∀ row, rows row ⬝ᵥ rows row ≤ 2 * size
  apart : ∀ row other, row ≠ other → |rows row ⬝ᵥ rows other| ≤ size / 6

variable {size : ℝ} {rows : category → channel → ℝ}

omit [Fintype category] in
/-- Two differences from the same row point the same way. -/
theorem EvenRows.differences_le (even : EvenRows size rows) (size_pos : 0 < size)
    {target first second : category} (first_ne : first ≠ target) (second_ne : second ≠ target) :
    size / 2 ≤ (rows target - rows first) ⬝ᵥ (rows target - rows second) := by
  have own := even.low target
  have left := (abs_le.1 (even.apart target second second_ne.symm)).2
  have right := (abs_le.1 (even.apart first target first_ne)).2
  have cross : -(size / 6) ≤ rows first ⬝ᵥ rows second := by
    by_cases same : first = second
    · subst same
      linarith [even.low first]
    · exact (abs_le.1 (even.apart first second same)).1
  simp only [sub_dotProduct, dotProduct_sub]
  linarith

omit [Fintype category] in
/-- A difference of two rows has at most the length `5 / 2 √size`. -/
theorem EvenRows.difference_le (even : EvenRows size rows) (size_pos : 0 < size)
    {target other : category} (different : other ≠ target) :
    √((rows target - rows other) ⬝ᵥ (rows target - rows other)) ≤ 5 / 2 * √size := by
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  have first := even.high target
  have second := even.high other
  have cross := (abs_le.1 (even.apart target other different.symm)).1
  rw [mul_pow, Real.sq_sqrt size_pos.le]
  simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm (rows other) (rows target)]
  linarith

variable (scale : ℝ) (base : channel → ℝ) (target : category) (write : channel → ℝ)

/-- The probability of the wrong classes after a write. -/
noncomputable def wrongPart (scale : ℝ) (rows : category → channel → ℝ) (base : channel → ℝ)
    (target : category) (write : channel → ℝ) : ℝ :=
  1 - probability (scoresAfter scale rows base write) target

theorem wrongPart_pos [Nontrivial category] : 0 < wrongPart scale rows base target write := by
  classical
  obtain ⟨other, different⟩ := exists_ne target
  rw [wrongPart, ← sum_probability (scoresAfter scale rows base write) target,
    ← Finset.add_sum_erase _ _ (Finset.mem_univ target), add_sub_cancel_left]
  exact (probability_pos (scoresAfter scale rows base write) other).trans_le (Finset.single_le_sum
    (f := probability (scoresAfter scale rows base write))
    (fun _ _ => (probability_pos _ _).le) (Finset.mem_erase.2 ⟨different, Finset.mem_univ _⟩))

/-- A loss of at least `loss` leaves at least `1 - exp (-loss)` to the wrong classes. -/
theorem wrongPart_ge {loss : ℝ}
    (large : loss ≤ crossEntropy (scoresAfter scale rows base write) target) :
    1 - Real.exp (-loss) ≤ wrongPart scale rows base target write := by
  rw [crossEntropy_eq_neg_log_probability] at large
  have := (Real.log_le_iff_le_exp (probability_pos (scoresAfter scale rows base write) target)).1
    (le_neg.1 large)
  rw [wrongPart]
  linarith

theorem costSlope_dotProduct_eq (direction : channel → ℝ) :
    costSlope scale rows base target write ⬝ᵥ direction =
      -(scale * ∑ answer, probability (scoresAfter scale rows base write) answer *
        ((rows target - rows answer) ⬝ᵥ direction)) := by
  have total := sum_probability (scoresAfter scale rows base write) target
  rw [costSlope_dotProduct]
  simp only [sub_dotProduct, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  rw [total, Finset.mul_sum]
  simp only [one_mul, neg_sub, sub_left_inj]
  exact Finset.sum_congr rfl fun answer _ => by ring

/-- A mean over the classes that is `0` at the right one, with the same bound at all others. -/
theorem sum_probability_mul_le [DecidableEq category] (scores : category → ℝ) (target : category)
    {value : category → ℝ} {bound : ℝ} (own : value target ≤ 0)
    (others : ∀ answer ≠ target, value answer ≤ bound) :
    ∑ answer, probability scores answer * value answer ≤
      (1 - probability scores target) * bound := by
  have total := sum_probability scores target
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ target)] at total ⊢
  have rest : ∑ answer ∈ Finset.univ.erase target, probability scores answer * value answer ≤
      ∑ answer ∈ Finset.univ.erase target, probability scores answer * bound :=
    Finset.sum_le_sum fun answer member => mul_le_mul_of_nonneg_left
      (others answer (Finset.ne_of_mem_erase member)) (probability_pos _ _).le
  rw [← Finset.sum_mul] at rest
  have first := mul_nonpos_of_nonneg_of_nonpos (probability_pos scores target).le own
  rw [← eq_sub_iff_add_eq'] at total
  rw [total] at rest
  linarith

variable {scale}

/-- The slope of the loss of a question points away from the right row. -/
theorem EvenRows.costSlope_difference_le (even : EvenRows size rows) (size_pos : 0 < size)
    (scale_nonneg : 0 ≤ scale) {other : category} (different : other ≠ target) :
    costSlope scale rows base target write ⬝ᵥ (rows target - rows other) ≤
      -(scale * wrongPart scale rows base target write * size / 2) := by
  classical
  have mean := sum_probability_mul_le (scoresAfter scale rows base write) target
    (value := fun answer => -((rows target - rows answer) ⬝ᵥ (rows target - rows other)))
    (bound := -(size / 2)) (by simp) fun answer wrong =>
      neg_le_neg (even.differences_le size_pos wrong different)
  simp only [mul_neg, Finset.sum_neg_distrib] at mean
  rw [costSlope_dotProduct_eq, wrongPart]
  have := mul_le_mul_of_nonneg_left (neg_le_neg_iff.1 mean) scale_nonneg
  linarith

/-- The slope of the loss of a question is at most `5 / 2 √size` times the wrong part. -/
theorem EvenRows.abs_costSlope_dotProduct_le (even : EvenRows size rows) (size_pos : 0 < size)
    (scale_nonneg : 0 ≤ scale) (direction : channel → ℝ) :
    |costSlope scale rows base target write ⬝ᵥ direction| ≤
      scale * wrongPart scale rows base target write *
        (5 / 2 * √size * √(direction ⬝ᵥ direction)) := by
  classical
  have mean := sum_probability_mul_le (scoresAfter scale rows base write) target
    (value := fun answer => |(rows target - rows answer) ⬝ᵥ direction|)
    (bound := 5 / 2 * √size * √(direction ⬝ᵥ direction)) (by simp) fun answer wrong =>
      (abs_dotProduct_le _ _).trans (mul_le_mul_of_nonneg_right
        (even.difference_le size_pos wrong) (Real.sqrt_nonneg _))
  rw [costSlope_dotProduct_eq, abs_neg, abs_mul, abs_of_nonneg scale_nonneg, mul_assoc, wrongPart]
  refine mul_le_mul_of_nonneg_left (((Finset.abs_sum_le_sum_abs _ _).trans_eq
    (Finset.sum_congr rfl fun answer _ => ?_)).trans mean) scale_nonneg
  rw [abs_mul, abs_of_pos (probability_pos _ _)]

/-! The witness: two unit rows of two channels. -/

theorem evenRows_unit :
    EvenRows 1 (fun row index : Fin 2 => if row = index then (1 : ℝ) else 0) where
  low row := by simp [dotProduct]
  high row := by simp [dotProduct]
  apart row other different := by
    simp [dotProduct, different]

example := evenRows_unit.costSlope_difference_le (scale := 1) 0 0 0 one_pos zero_le_one
  (other := 1) (by decide)

example := evenRows_unit.abs_costSlope_dotProduct_le (scale := 1) 0 0 0 one_pos zero_le_one 1

example := wrongPart_ge 1 (rows := fun row index : Fin 2 => if row = index then (1 : ℝ) else 0) 0 0
  0 (loss := 0) (Landscape.Neural.crossEntropy_nonneg _ _)

example := sum_probability_mul_le (fun _ : Fin 2 => 0) 0 (value := fun answer => answer.val)
  (bound := 1) (by simp) (fun answer _ => by fin_cases answer <;> simp)

end Transformer.CapriMilli.Wide
