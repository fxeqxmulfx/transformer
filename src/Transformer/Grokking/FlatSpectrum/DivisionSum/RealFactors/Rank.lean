module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Errors

/-!
# Pairs that are asked the same have the same code, so the codes have a small rank

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`, for the identity of a limit;
the pairs `(x, c)`, `x = a / b`, of `experiments/capri_milli_convergence/task.md`, which are hidden
whole. The statements are not there.

With real numbers one wave is two columns of the table for each summand, `194` in all, and a width of
`128` leaves no vector that the readout must send to zero. The codes do better. Given the readout,
the code of a pair is the minimum of a strictly convex function: the squared errors of the pair and
the penalty of AdamW. The function depends on the labels of the pair and on the summands it is
seen with, and on nothing else. So at a limit two pairs with the same labels and the same seen
summands have the same code (`code_eq_of_same`). If the seen questions are given by `a / b` and `c`,
there are at most `97` different codes, and their rank is at most `97` (`rank_code_le`). That leaves
`31` of `128` dimensions.

Only the identity of a limit is used, not the second-order form. For a set of questions in which
pairs with the same quotient are seen with different summands, such as a random half of all
questions, the bound is the number of all pairs and says nothing: there the codes may be all different.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {summand pair width : Type*} [Fintype summand] [Fintype pair] [Fintype width]
  {seen : Set (summand × pair)} {table : Matrix summand pair ℂ} {eps decay : ℝ}
  {readout : Matrix summand width ℂ} {code : Matrix pair width ℝ}

/-- The normalized gradient increases strictly with the gradient. -/
lemma div_abs_add_lt {low high : ℝ} (eps_pos : 0 < eps) (less : low < high) :
    low / (|low| + eps) < high / (|high| + eps) := by
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  rcases le_total 0 low with nonneg | nonpos
  · rw [abs_of_nonneg nonneg, abs_of_nonneg (nonneg.trans less.le)]
    nlinarith
  · rcases le_total 0 high with nonneg' | nonpos'
    · rw [abs_of_nonpos nonpos, abs_of_nonneg nonneg']
      nlinarith [mul_nonneg (neg_nonneg.2 nonpos) nonneg']
    · rw [abs_of_nonpos nonpos, abs_of_nonpos nonpos']
      nlinarith

/-- **The normalized gradient turns against the weight**: if two numbers satisfy the identity of a
limit, the product of their difference with that of their gradients is not positive, and it is `0`
only for equal numbers. -/
lemma sub_mul_sub_nonpos {first second firstSlope secondSlope : ℝ} (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (firstLimit : decay * first = -(firstSlope / (|firstSlope| + eps)))
    (secondLimit : decay * second = -(secondSlope / (|secondSlope| + eps))) :
    (firstSlope - secondSlope) * (first - second) ≤ 0 ∧
      ((firstSlope - secondSlope) * (first - second) = 0 → first = second) := by
  have scaled : decay * ((firstSlope - secondSlope) * (first - second)) =
      -((firstSlope - secondSlope) * (firstSlope / (|firstSlope| + eps) -
        secondSlope / (|secondSlope| + eps))) := by
    linear_combination (firstSlope - secondSlope) * (firstLimit - secondLimit)
  have strict (different : 0 < (firstSlope - secondSlope) * (firstSlope / (|firstSlope| + eps) -
      secondSlope / (|secondSlope| + eps))) : (firstSlope - secondSlope) * (first - second) < 0 := by
    by_contra! nonneg
    linarith [mul_nonneg decay_pos.le nonneg]
  rcases lt_trichotomy firstSlope secondSlope with less | equal | greater
  · have negative := strict (mul_pos_of_neg_of_neg (sub_neg.2 less)
      (sub_neg.2 (div_abs_add_lt eps_pos less)))
    exact ⟨negative.le, fun zero => absurd zero negative.ne⟩
  · refine ⟨by rw [equal, sub_self, zero_mul], fun _ => ?_⟩
    refine mul_left_cancel₀ decay_pos.ne' ?_
    rw [firstLimit, secondLimit, equal]
  · have negative := strict (mul_pos (sub_pos.2 greater)
      (sub_pos.2 (div_abs_add_lt eps_pos greater)))
    exact ⟨negative.le, fun zero => absurd zero negative.ne⟩

omit [Fintype pair] in
/-- The gradient of a code against a code. -/
lemma sum_code_slope_mul (gradient : Matrix summand pair ℂ) (row : pair) (vector : width → ℝ) :
    ∑ place, ((gradientᴴ * readout) row place).re * vector place =
      ∑ column, (star (gradient column row) * ∑ place, readout column place * vector place).re := by
  simp only [Matrix.mul_apply, conjTranspose_apply, Complex.re_sum, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun column _ => Finset.sum_congr rfl fun place _ => ?_
  rw [← mul_assoc, Complex.re_mul_ofReal]

omit [Fintype pair] in
/-- The gradients of two codes against the difference of the codes. -/
lemma sum_slope_sub_mul_code_sub (gradient : Matrix summand pair ℂ) (first second : pair) :
    ∑ place, (((gradientᴴ * readout) first place).re - ((gradientᴴ * readout) second place).re) *
        (code first place - code second place) =
      ∑ column, (star (gradient column first - gradient column second) *
        ((readout * (asComplex code)ᴴ) column first -
          (readout * (asComplex code)ᴴ) column second)).re := by
  have entry (column : summand) :
      ∑ place, readout column place * ((code first place - code second place : ℝ) : ℂ) =
        (readout * (asComplex code)ᴴ) column first - (readout * (asComplex code)ᴴ) column second := by
    simp only [Matrix.mul_apply, conjTranspose_apply, asComplex_apply, Complex.star_def,
      Complex.conj_ofReal]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun place _ => ?_
    push_cast
    ring
  simp only [sub_mul, Finset.sum_sub_distrib]
  rw [sum_code_slope_mul gradient first fun place => code first place - code second place,
    sum_code_slope_mul gradient second fun place => code first place - code second place]
  simp only [entry, star_sub, sub_mul, Complex.sub_re, Finset.sum_sub_distrib]

/-- **At a limit two pairs with the same labels and the same seen summands have the same code.** -/
theorem code_eq_of_same (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : RealLimit seen table eps decay readout code) {first second : pair}
    (sameSeen : ∀ column, (column, first) ∈ seen ↔ (column, second) ∈ seen)
    (sameTable : ∀ column, table column first = table column second) : code first = code second := by
  have places (place : width) := sub_mul_sub_nonpos eps_pos decay_pos (limit.codes first place)
    (limit.codes second place)
  have total : 0 ≤ ∑ place, ((((mask seen (readout * (asComplex code)ᴴ - table))ᴴ * readout) first
      place).re - (((mask seen (readout * (asComplex code)ᴴ - table))ᴴ * readout) second place).re) *
        (code first place - code second place) := by
    rw [sum_slope_sub_mul_code_sub]
    refine Finset.sum_nonneg fun column _ => ?_
    by_cases member : (column, second) ∈ seen
    · simp only [mask, of_apply, Matrix.sub_apply, (sameSeen column).2 member, member, ite_true,
        sameTable column]
      rw [sub_sub_sub_cancel_right, Complex.star_def, Complex.conj_mul', ← Complex.ofReal_pow,
        Complex.ofReal_re]
      positivity
    · have outside : (column, first) ∉ seen := fun other => member ((sameSeen column).1 other)
      simp [mask, member, outside]
  have zero := (Finset.sum_eq_zero_iff_of_nonpos fun place _ => (places place).1).1
    (le_antisymm (Finset.sum_nonpos fun place _ => (places place).1) total)
  exact funext fun place => (places place).2 (zero place (Finset.mem_univ place))

/-- A matrix whose rows depend on the kind of the row alone has at most the rank of the number of the
kinds. -/
theorem rank_le_of_same_rows {kind : Type*} [Fintype kind] (kindOf : pair → kind)
    (same : ∀ first second, kindOf first = kindOf second → code first = code second) :
    code.rank ≤ Fintype.card kind := by
  classical
  have factors : code = (of fun row chosen => if kindOf row = chosen then (1 : ℝ) else 0) *
      of fun chosen place => if found : ∃ row, kindOf row = chosen then code found.choose place
        else 0 := by
    ext row place
    have found : ∃ other, kindOf other = kindOf row := ⟨row, rfl⟩
    rw [Matrix.mul_apply, Finset.sum_eq_single (kindOf row) (fun chosen _ different => by
      simp [different.symm]) (by simp)]
    simp only [of_apply, ite_true, dite_eq_left found, one_mul, same _ _ found.choose_spec]
  rw [factors]
  exact (rank_mul_le_left _ _).trans (rank_le_card_width _)

/-- **The codes have at most as many dimensions as there are kinds of pairs.** The kind of a pair
says its labels and the summands it is seen with. `RealLimit` is the identity for the summed loss: for the
mean over `count` questions `eps` is `count` times the `ε` of AdamW. -/
theorem rank_code_le {kind : Type*} [Fintype kind] (kindOf : pair → kind) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (limit : RealLimit seen table eps decay readout code)
    (sameSeen : ∀ first second, kindOf first = kindOf second → ∀ column,
      (column, first) ∈ seen ↔ (column, second) ∈ seen)
    (sameTable : ∀ first second, kindOf first = kindOf second → ∀ column,
      table column first = table column second) : code.rank ≤ Fintype.card kind :=
  rank_le_of_same_rows kindOf fun first second same => code_eq_of_same eps_pos decay_pos limit
    (sameSeen first second same) (sameTable first second same)

/-- Three rows of two kinds. -/
example := rank_le_of_same_rows (code := !![1, 2; 1, 2; 3, 4]) ![false, false, true]
  fun first second same => by fin_cases first <;> fin_cases second <;> first | rfl | simp at same

/-- The numbers `-1 / 3` with the gradient `1 / 2` and `1 / 2` with the gradient `-1`. -/
example := sub_mul_sub_nonpos (eps := 1) (decay := 1) (first := -1 / 3) (second := 1 / 2)
  (firstSlope := 1 / 2) (secondSlope := -1) one_pos one_pos
  (by rw [abs_of_pos] <;> norm_num) (by rw [abs_of_neg] <;> norm_num)

example := div_abs_add_lt (eps := 1) (low := -1) (high := 2) one_pos (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
