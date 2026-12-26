module

public import Mathlib.Algebra.Order.Chebyshev
public import Mathlib.Tactic

/-!
# How far a row of weights is from its own gradient at a limit of AdamW

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`, for the identity
`decay · θ = -g / (|g| + ε)` of a limit; `review/flat_spectrum.md`, items WD13 and WD20. The
statements are not there.

With gradient descent and weight decay the weights of a limit are a multiple of the gradient. With
AdamW they are not: `decay · |θ| = r / (1 + r)` for the ratio `r = |g| / ε`. For the ratios of one
row the three sums

`low = ∑ (r / (1 + r))²`, `middle = ∑ r² / (1 + r)`, `high = ∑ r²`

are the squares of the weights, their product with the gradient and the squares of the gradient, in
units of `1 / decay²`, `ε / decay` and `ε²`. The squared distance of the row from the line of its
gradient is `(low · high - middle²) / high`, and this file bounds it by the energy `middle` alone,
whatever the number of the weights is (`exists_peak_spread_le`): `low · high - middle²` is at most
`4 / 27 · middle³` and at most `middle² · peak / 4`, where `peak` is the largest `r² / (1 + r)`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- The bounds of `exists_peak_spread_le` from what the largest ratio `top` says of the sums. -/
lemma spread_le_of_top {low middle high top peak : ℝ} (top_nonneg : 0 ≤ top)
    (peak_eq : peak * (1 + top) = top ^ 2) (low_nonneg : 0 ≤ low) (peak_le : peak ≤ middle)
    (between : high + (1 + top) * low ≤ (2 + top) * middle)
    (first : (1 + top) * low ≤ (1 + top) * middle - peak * top) :
    low * high - middle ^ 2 ≤ middle ^ 2 * peak / 4 ∧
      low * high - middle ^ 2 ≤ 4 / 27 * middle ^ 3 := by
  have room : 0 < 1 + top := by linarith
  have peak_nonneg : 0 ≤ peak := by
    by_contra negative
    nlinarith [mul_neg_of_neg_of_pos (not_le.1 negative) room, sq_nonneg top]
  have middle_nonneg := peak_nonneg.trans peak_le
  have product : (1 + top) * (low * high) ≤
      (1 + top) * low * ((2 + top) * middle - (1 + top) * low) := by
    nlinarith [mul_le_mul_of_nonneg_left between (mul_nonneg room.le low_nonneg)]
  have quarter : low * high - middle ^ 2 ≤ middle ^ 2 * peak / 4 := by
    refine le_of_mul_le_mul_left ?_ room
    have value : (1 + top) * (middle ^ 2 * peak / 4) = middle ^ 2 * top ^ 2 / 4 := by
      rw [← peak_eq]
      ring
    rw [value]
    nlinarith [sq_nonneg ((2 + top) * middle - 2 * ((1 + top) * low))]
  refine ⟨quarter, ?_⟩
  rcases le_total (2 * peak) middle with small | large
  · nlinarith [mul_le_mul_of_nonneg_left small (sq_nonneg middle), pow_nonneg middle_nonneg 3]
  · have sharp : low * high ≤ middle ^ 2 + middle * peak ^ 2 - peak ^ 3 := by
      refine le_of_mul_le_mul_left (product.trans ?_) room
      have value : (1 + top) * (middle ^ 2 + middle * peak ^ 2 - peak ^ 3) =
          ((1 + top) * middle - peak * top) * (middle + peak * top) := by
        linear_combination (middle * peak - peak ^ 2) * peak_eq
      rw [value]
      set scaled := (1 + top) * low
      have half : 0 ≤ top * (2 * peak - middle) := mul_nonneg top_nonneg (by linarith)
      nlinarith [mul_nonneg (sub_nonneg.2 first) (sub_nonneg.2 first),
        mul_nonneg (sub_nonneg.2 first) half]
    nlinarith [mul_nonneg (sq_nonneg (2 * middle - 3 * peak))
      (by linarith : 0 ≤ middle + 3 * peak)]

/-- **The energy of a row bounds its distance from the line of its gradient**: for ratios `r ≥ 0`
with the largest `r² / (1 + r)` equal to `peak`, or `peak = 0` if there is no ratio, and `low`,
`middle`, `high` the sums of `(r / (1 + r))²`, `r² / (1 + r)` and `r²`,

`low · high - middle² ≤ middle² · peak / 4` and `low · high - middle² ≤ 4 / 27 · middle³`,

and `middle + peak² ≤ high`. No bound has the number of the ratios in it. The constant `4 / 27` is
that of one large ratio among very many small ones that together have half its energy. -/
theorem exists_peak_spread_le {index : Type*} [Fintype index] {ratio : index → ℝ}
    (ratio_nonneg : ∀ i, 0 ≤ ratio i) : ∃ peak : ℝ, 0 ≤ peak ∧
      (∀ i, ratio i ^ 2 ≤ peak * (1 + ratio i)) ∧
      (Nonempty index → ∃ i, ratio i ^ 2 = peak * (1 + ratio i)) ∧
      peak ≤ ∑ i, ratio i ^ 2 / (1 + ratio i) ∧
      ∑ i, ratio i ^ 2 / (1 + ratio i) + peak ^ 2 ≤ ∑ i, ratio i ^ 2 ∧
      (∑ i, (ratio i / (1 + ratio i)) ^ 2) * ∑ i, ratio i ^ 2 -
        (∑ i, ratio i ^ 2 / (1 + ratio i)) ^ 2 ≤
          (∑ i, ratio i ^ 2 / (1 + ratio i)) ^ 2 * peak / 4 ∧
      (∑ i, (ratio i / (1 + ratio i)) ^ 2) * ∑ i, ratio i ^ 2 -
        (∑ i, ratio i ^ 2 / (1 + ratio i)) ^ 2 ≤
          4 / 27 * (∑ i, ratio i ^ 2 / (1 + ratio i)) ^ 3 := by
  rcases isEmpty_or_nonempty index with empty | inhabited
  · exact ⟨0, le_rfl, fun i => (empty.false i).elim, fun ⟨i⟩ => (empty.false i).elim, by simp,
      by simp, by simp, by simp⟩
  obtain ⟨highest, -, largest⟩ := Finset.exists_max_image Finset.univ ratio Finset.univ_nonempty
  have room (i : index) : 0 < 1 + ratio i := by linarith [ratio_nonneg i]
  have energy_nonneg (i : index) : 0 ≤ ratio i ^ 2 / (1 + ratio i) :=
    div_nonneg (sq_nonneg _) (room i).le
  set top := ratio highest
  set peak := top ^ 2 / (1 + top) with peak_def
  have peak_eq : peak * (1 + top) = top ^ 2 := div_mul_cancel₀ _ (room highest).ne'
  have peak_le : peak ≤ ∑ i, ratio i ^ 2 / (1 + ratio i) :=
    Finset.single_le_sum (f := fun i => ratio i ^ 2 / (1 + ratio i))
      (fun i _ => energy_nonneg i) (Finset.mem_univ highest)
  have between : ∑ i, ratio i ^ 2 + (1 + top) * ∑ i, (ratio i / (1 + ratio i)) ^ 2 ≤
      (2 + top) * ∑ i, ratio i ^ 2 / (1 + ratio i) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i member => ?_
    have below : 0 ≤ ratio i * (top - ratio i) :=
      mul_nonneg (ratio_nonneg i) (sub_nonneg.2 (largest i member))
    have gap : (2 + top) * (ratio i ^ 2 / (1 + ratio i)) - (ratio i ^ 2 + (1 + top) *
        (ratio i / (1 + ratio i)) ^ 2) =
          ratio i ^ 2 * (ratio i * (top - ratio i)) / (1 + ratio i) ^ 2 := by
      have := (room i).ne'
      field_simp
      ring
    have : 0 ≤ ratio i ^ 2 * (ratio i * (top - ratio i)) / (1 + ratio i) ^ 2 := by positivity
    linarith
  have first : (1 + top) * ∑ i, (ratio i / (1 + ratio i)) ^ 2 ≤
      (1 + top) * ∑ i, ratio i ^ 2 / (1 + ratio i) - peak * top := by
    have lost (i : index) : ratio i ^ 2 / (1 + ratio i) - (ratio i / (1 + ratio i)) ^ 2 =
        ratio i ^ 3 / (1 + ratio i) ^ 2 := by
      have := (room i).ne'
      field_simp
      ring
    have single := Finset.single_le_sum (f := fun i => ratio i ^ 3 / (1 + ratio i) ^ 2)
      (fun i _ => div_nonneg (pow_nonneg (ratio_nonneg i) 3) (sq_nonneg _)) (Finset.mem_univ highest)
    simp only [← lost, Finset.sum_sub_distrib] at single
    have value : (1 + top) * (ratio highest ^ 2 / (1 + ratio highest) -
        (ratio highest / (1 + ratio highest)) ^ 2) = peak * top := by
      have nonzero : 1 + top ≠ 0 := (room highest).ne'
      rw [lost, peak_def]
      change (1 + top) * (top ^ 3 / (1 + top) ^ 2) = top ^ 2 / (1 + top) * top
      field_simp
    have := mul_le_mul_of_nonneg_left single (room highest).le
    rw [value, mul_sub] at this
    linarith
  have above : ∑ i, ratio i ^ 2 / (1 + ratio i) + peak ^ 2 ≤ ∑ i, ratio i ^ 2 := by
    have each (i : index) : ratio i ^ 2 / (1 + ratio i) + (ratio i ^ 2 / (1 + ratio i)) ^ 2 ≤
        ratio i ^ 2 := by
      have gap : ratio i ^ 2 - (ratio i ^ 2 / (1 + ratio i) + (ratio i ^ 2 / (1 + ratio i)) ^ 2) =
          ratio i ^ 3 / (1 + ratio i) ^ 2 := by
        have := (room i).ne'
        field_simp
        ring
      have : 0 ≤ ratio i ^ 3 / (1 + ratio i) ^ 2 :=
        div_nonneg (pow_nonneg (ratio_nonneg i) 3) (sq_nonneg _)
      linarith
    have total := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
    rw [Finset.sum_add_distrib] at total
    have single := Finset.single_le_sum (f := fun i => (ratio i ^ 2 / (1 + ratio i)) ^ 2)
      (fun i _ => sq_nonneg _) (Finset.mem_univ highest)
    exact (add_le_add_right single _).trans total
  refine ⟨peak, div_nonneg (sq_nonneg _) (room highest).le, fun i => ?_,
    fun _ => ⟨highest, peak_eq.symm⟩, peak_le, above, spread_le_of_top (ratio_nonneg highest)
      peak_eq (Finset.sum_nonneg fun i _ => sq_nonneg _) peak_le between first⟩
  have below := largest i (Finset.mem_univ i)
  rw [peak_def, div_mul_eq_mul_div, le_div_iff₀ (room highest)]
  nlinarith [mul_nonneg (mul_nonneg (ratio_nonneg i) (ratio_nonneg highest)) (sub_nonneg.2 below),
    mul_nonneg (ratio_nonneg i) (sub_nonneg.2 below),
    mul_nonneg (ratio_nonneg highest) (sub_nonneg.2 below)]

/-- One ratio `1` and one ratio `0`. -/
example := exists_peak_spread_le (ratio := ![1, 0]) fun i => by fin_cases i <;> simp

/-- The sums of one ratio `1`, for which the bounds of the middle are equalities. -/
example := spread_le_of_top (low := 1 / 4) (middle := 1 / 2) (high := 1) (top := 1) (peak := 1 / 2)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
