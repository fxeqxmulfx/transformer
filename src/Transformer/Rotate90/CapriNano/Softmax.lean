module

public import Transformer.Rotate90.CapriNano.Norm
public import Mathlib.Analysis.Complex.Exponential

/-!
# Error of softmax from the error of its logits

Moving every logit by at most `ζ` changes each probability by at most
slightly more than `2 ζ` times itself. The probability of the answer moves by the total of
the others, so its error is also proportional to the remaining mass.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

variable {ι : Type*} [Fintype ι]

/-- The softmax probabilities. -/
noncomputable def softmax (z : ι → ℝ) (q : ι) : ℝ := Real.exp (z q) / ∑ j, Real.exp (z j)

private theorem sum_exp_pos [Nonempty ι] (z : ι → ℝ) : 0 < ∑ j, Real.exp (z j) :=
  sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty

theorem softmax_pos [Nonempty ι] (z : ι → ℝ) (q : ι) : 0 < softmax z q :=
  div_pos (Real.exp_pos _) (sum_exp_pos z)

private theorem sum_softmax [Nonempty ι] (z : ι → ℝ) : ∑ q, softmax z q = 1 := by
  simp only [softmax, ← sum_div]
  exact div_self (sum_exp_pos z).ne'

theorem softmax_le_one [Nonempty ι] (z : ι → ℝ) (q : ι) : softmax z q ≤ 1 := by
  rw [← sum_softmax z]
  exact single_le_sum (fun j _ => (softmax_pos z j).le) (mem_univ q)

private theorem softmax_le_mul [Nonempty ι] {z z' : ι → ℝ} {ζ : ℝ} (h : ∀ q, |z q - z' q| ≤ ζ) (q : ι) :
    softmax z q ≤ softmax z' q * Real.exp (2 * ζ) := by
  have hn : Real.exp (z q) ≤ Real.exp (z' q) * Real.exp ζ := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.2 (by linarith [(abs_le.1 (h q)).2])
  have hd : (∑ j, Real.exp (z' j)) ≤ (∑ j, Real.exp (z j)) * Real.exp ζ := by
    rw [sum_mul]
    refine sum_le_sum fun j _ => ?_
    rw [← Real.exp_add]
    exact Real.exp_le_exp.2 (by linarith [(abs_le.1 (h j)).1])
  rw [softmax, softmax, div_mul_eq_mul_div, div_le_div_iff₀ (sum_exp_pos z) (sum_exp_pos z'), two_mul,
    Real.exp_add]
  calc Real.exp (z q) * ∑ j, Real.exp (z' j)
      ≤ Real.exp (z' q) * Real.exp ζ * ((∑ j, Real.exp (z j)) * Real.exp ζ) :=
        mul_le_mul hn hd (sum_exp_pos z').le (by positivity)
    _ = _ := by ring

theorem abs_softmax_sub_le [Nonempty ι] {z z' : ι → ℝ} {ζ : ℝ} (hζ : ζ ≤ 1 / 256)
    (h : ∀ q, |z q - z' q| ≤ ζ) (q : ι) : |softmax z q - softmax z' q| ≤ 129 / 64 * ζ * softmax z' q := by
  have h0 : 0 ≤ ζ := (abs_nonneg _).trans (h q)
  have hp := softmax_pos z' q
  have hexp : Real.exp (2 * ζ) - 1 ≤ 129 / 64 * ζ := by
    have hx : |2 * ζ| ≤ 1 := by
      rw [abs_of_nonneg (by linarith)]
      linarith
    have := (abs_le.1 (Real.abs_exp_sub_one_sub_id_le hx)).2
    nlinarith
  have hup := softmax_le_mul h q
  have hlo := softmax_le_mul (z := z') (z' := z) (fun j => by rw [abs_sub_comm]; exact h j) q
  have hneg : 1 - 129 / 64 * ζ ≤ Real.exp (-(2 * ζ)) := by
    have := Real.add_one_le_exp (-(2 * ζ))
    linarith
  have hlo' : softmax z' q * Real.exp (-(2 * ζ)) ≤ softmax z q := by
    have := mul_le_mul_of_nonneg_right hlo (Real.exp_pos (-(2 * ζ))).le
    rwa [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one] at this
  rw [abs_le]
  constructor
  · nlinarith
  · nlinarith

/-- The answer's probability moves by at most the total movement of the others. -/
theorem abs_softmax_answer_sub_le [Nonempty ι] [DecidableEq ι] {z z' : ι → ℝ} {ζ : ℝ} (hζ : ζ ≤ 1 / 256)
    (h : ∀ q, |z q - z' q| ≤ ζ) (t : ι) :
    |softmax z t - softmax z' t| ≤ 129 / 64 * ζ * (1 - softmax z' t) := by
  have split (v : ι → ℝ) : softmax v t = 1 - ∑ q ∈ univ.erase t, softmax v q := by
    rw [eq_sub_iff_add_eq, add_sum_erase _ _ (mem_univ t), sum_softmax]
  have e : softmax z t - softmax z' t = -∑ q ∈ univ.erase t, (softmax z q - softmax z' q) := by
    rw [split z, split z', sum_sub_distrib]
    ring
  rw [e, abs_neg]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun q _ => abs_softmax_sub_le hζ h q).trans_eq ?_)
  rw [← mul_sum, split z']
  ring

end Transformer.Rotate90.CapriNano
