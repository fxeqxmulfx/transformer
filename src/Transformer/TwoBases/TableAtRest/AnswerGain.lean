module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.TwoBases.TableAtRest.SeenLoss

/-!
# How much the lift of an answer can take off the cross-entropy

Source: `experiments/capri_milli_convergence/task.md`: the network is trained by the cross-entropy
of the 97 candidates at the answer. The *lift* of the answer is its score less the mean score of the
candidates. What the cross-entropy loses against no scores at all is bounded by it.

* `mean_le_log_sum_exp`: the log of the sum of the exponentials is at least any mean of the scores
  plus the entropy of its weights.
* `crossEntropy_ge`: so the cross-entropy is above a line in the lift, one for every share that the
  wrong candidates are given.
* `crossEntropy_ge_97`: three such lines for 97 candidates. At a small lift the first is the best, at
  a large one the last, and between them the second.
* `seenLoss_ge_97`: the same for the mean over the seen pairs.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open Transformer.DirichletClocks (crossEntropy crossEntropy_nonneg)

/-- **Any mean of the scores, with the entropy of its weights, is below the log of the sum of the
exponentials.** -/
lemma mean_le_log_sum_exp {ι : Type*} [Fintype ι] (scores : ι → ℝ) {weight : ι → ℝ}
    (positive : ∀ q, 0 < weight q) (total : ∑ q, weight q = 1) :
    ∑ q, weight q * (scores q - Real.log (weight q)) ≤ Real.log (∑ q, Real.exp (scores q)) := by
  set mean := ∑ q, weight q * (scores q - Real.log (weight q)) with mean_def
  have some : ∃ q : ι, True := by
    by_contra! none
    have : IsEmpty ι := ⟨fun q => none q⟩
    simp at total
  obtain ⟨place, -⟩ := some
  rw [Real.le_log_iff_exp_le (DirichletClocks.sum_exp_pos scores place)]
  have each : ∀ q, Real.exp mean * (weight q * (scores q - Real.log (weight q)) +
      weight q * (1 - mean)) ≤ Real.exp (scores q) := fun q => by
    have split : Real.exp (scores q) =
        Real.exp mean * (weight q * Real.exp (scores q - Real.log (weight q) - mean)) := by
      have own := (positive q).ne'
      have whole := (Real.exp_pos mean).ne'
      rw [Real.exp_sub, Real.exp_sub, Real.exp_log (positive q)]
      field_simp
    rw [split, ← mul_add]
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (positive q).le)
      (Real.exp_pos _).le
    linarith [Real.add_one_le_exp (scores q - Real.log (weight q) - mean)]
  refine le_trans (le_of_eq ?_) (sum_le_sum fun q _ => each q)
  rw [← mul_sum, sum_add_distrib, ← mean_def, ← sum_mul, total]
  ring

/-- **The cross-entropy is above a line in the lift of the answer.** Give the wrong candidates, of
which there are `rivals`, the part `share` of the weight. -/
lemma crossEntropy_ge {ι : Type*} [Fintype ι] (scores : ι → ℝ) (answer : ι) {share rivals : ℝ}
    (low : 0 < share) (high : share < 1) (some : 0 < rivals)
    (count : (Fintype.card ι : ℝ) = rivals + 1) :
    share * Real.log (rivals / share) + (1 - share) * Real.log (1 / (1 - share)) -
        share * ((rivals + 1) / rivals) * (scores answer - (∑ q, scores q) / (rivals + 1)) ≤
      crossEntropy scores answer := by
  classical
  have rest : 0 < 1 - share := sub_pos.mpr high
  set weight : ι → ℝ := fun q => if q = answer then 1 - share else share / rivals with weight_def
  have split : ∀ value : ι → ℝ, ∑ q, weight q * value q =
      (1 - share) * value answer + share / rivals * (∑ q, value q - value answer) := fun value => by
    rw [← add_sum_erase _ _ (mem_univ answer), ← add_sum_erase _ value (mem_univ answer),
      add_sub_cancel_left, mul_sum]
    refine congrArg₂ _ (by simp [weight_def]) (sum_congr rfl fun q member => ?_)
    simp [weight_def, ne_of_mem_erase member]
  have total : ∑ q, weight q = 1 := by
    have h := split fun _ => 1
    simp only [mul_one, sum_const, card_univ, nsmul_eq_mul, count] at h
    rw [h]
    field_simp
    ring
  have h := mean_le_log_sum_exp scores (weight := weight) (fun q => by
    simp only [weight_def]
    split_ifs <;> positivity) total
  have entropy : ∑ q, weight q * Real.log (weight q) =
      -(share * Real.log (rivals / share) + (1 - share) * Real.log (1 / (1 - share))) := by
    have value : ∀ q, weight q * Real.log (weight q) =
        if q = answer then (1 - share) * Real.log (1 - share)
          else share / rivals * Real.log (share / rivals) := fun q => by
      simp only [weight_def]
      split_ifs <;> rfl
    rw [sum_congr rfl fun q _ => value q, ← add_sum_erase _ _ (mem_univ answer),
      sum_congr rfl fun q member => ite_eq_right (ne_of_mem_erase member), sum_const,
      card_erase_of_mem (mem_univ _), card_univ, nsmul_eq_mul, Nat.cast_pred
        (Fintype.card_pos_iff.mpr ⟨answer⟩), count, ite_eq_left rfl, ← inv_div rivals share,
      Real.log_inv, one_div, Real.log_inv]
    field_simp
    ring
  simp only [mul_sub, sum_sub_distrib] at h
  rw [split, entropy] at h
  rw [crossEntropy]
  have line : share * ((rivals + 1) / rivals) * (scores answer - (∑ q, scores q) / (rivals + 1)) =
      share * scores answer - share / rivals * (∑ q, scores q - scores answer) := by
    field_simp
    ring
  rw [line]
  linarith

/-- The loss without weights, in numbers. -/
lemma log_97_le : Real.log 97 ≤ 24 / 5 := by
  rw [Real.log_le_iff_le_exp (by norm_num)]
  have euler : (97 : ℝ) ^ 5 ≤ Real.exp (24 / 5) ^ 5 := by
    rw [← Real.exp_natCast_mul, show ((5 : ℕ) : ℝ) * (24 / 5) = (24 : ℕ) * 1 by norm_num,
      Real.exp_natCast_mul]
    exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le 24)
  exact le_of_pow_le_pow_left₀ (by norm_num) (Real.exp_pos _).le euler

/-- **Three bounds for 97 candidates.** The first is sharp for small lifts and the last for large
ones. The second is best near the lift `4.2`. -/
lemma crossEntropy_ge_97 {ι : Type*} [Fintype ι] (count : Fintype.card ι = 97) (scores : ι → ℝ)
    (answer : ι) :
    Real.log 97 - (scores answer - (∑ q, scores q) / 97) ≤ crossEntropy scores answer ∧
    Real.log 97 - 9 / 7 - 97 / 168 * (scores answer - (∑ q, scores q) / 97) ≤
      crossEntropy scores answer := by
  have cast : (Fintype.card ι : ℝ) = 96 + 1 := by rw [count]; norm_num
  constructor
  · refine le_trans (le_of_eq ?_) (crossEntropy_ge scores answer (share := 96 / 97) (rivals := 96)
      (by norm_num) (by norm_num) (by norm_num) cast)
    norm_num
    ring
  · refine le_trans ?_ (crossEntropy_ge scores answer (share := 4 / 7) (rivals := 96)
      (by norm_num) (by norm_num) (by norm_num) cast)
    have numbers : 7 * Real.log 97 ≤ 4 * Real.log 168 + 3 * Real.log (7 / 3) + 9 := by
      have euler : (97 : ℝ) ^ 7 ≤ 168 ^ 4 * (7 / 3) ^ 3 * Real.exp 1 ^ 9 :=
        le_trans (by norm_num) (mul_le_mul_of_nonneg_left
          (pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le 9) (by norm_num))
      have logs := Real.log_le_log (by norm_num) euler
      rw [Real.log_mul (by norm_num) (by positivity), Real.log_mul (by norm_num) (by norm_num),
        Real.log_pow, Real.log_pow, Real.log_pow, Real.log_pow, Real.log_exp] at logs
      push_cast at logs
      linarith
    norm_num
    linarith

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The mean lift of the seen answers. -/
noncomputable def meanLift (seen : Finset (G × G)) (scores : Scores G) : ℝ :=
  (∑ pair ∈ seen, (scores pair.1 pair.2 (pair.1 + pair.2) -
    (∑ q, scores pair.1 pair.2 q) / Fintype.card G)) / #seen

/-- **The three bounds for the training loss**, in the mean lift of the seen answers. -/
lemma seenLoss_ge_97 (count : Fintype.card G = 97) {seen : Finset (G × G)} (some : seen.Nonempty)
    (scores : Scores G) :
    Real.log 97 - meanLift seen scores ≤ seenLoss seen scores ∧
    Real.log 97 - 9 / 7 - 97 / 168 * meanLift seen scores ≤ seenLoss seen scores ∧
    0 ≤ seenLoss seen scores := by
  have number : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  have cast : (Fintype.card G : ℝ) = 97 := by rw [count]; norm_num
  have mean : ∀ constant slope : ℝ, (∀ pair ∈ seen, constant - slope *
      (scores pair.1 pair.2 (pair.1 + pair.2) - (∑ q, scores pair.1 pair.2 q) / 97) ≤
        crossEntropy (scores pair.1 pair.2) (pair.1 + pair.2)) →
      constant - slope * meanLift seen scores ≤ seenLoss seen scores := fun constant slope each => by
    have h := sum_le_sum each
    rw [sum_sub_distrib, sum_const, nsmul_eq_mul, ← mul_sum] at h
    rw [seenLoss, le_div_iff₀ number, meanLift, cast, sub_mul, mul_assoc,
      div_mul_cancel₀ _ number.ne']
    linarith
  refine ⟨?_, ?_, div_nonneg (sum_nonneg fun pair _ => crossEntropy_nonneg _ _) number.le⟩
  · simpa using mean (Real.log 97) 1 fun pair _ => by
      simpa using (crossEntropy_ge_97 count (scores pair.1 pair.2) (pair.1 + pair.2)).1
  · exact mean _ _ fun pair _ => (crossEntropy_ge_97 count (scores pair.1 pair.2) _).2

/-- The scores of one unit that writes a three at the answer `0`. -/
example := crossEntropy_ge_97 (ι := ZMod 97) (ZMod.card 97) (Pi.single 0 3) 0

example := seenLoss_ge_97 (G := ZMod 97) (ZMod.card 97) (seen := univ) univ_nonempty
  fun x c => Pi.single (x + c) 3

end Transformer.TwoBases.TableAtRest
