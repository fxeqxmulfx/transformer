module

public import Transformer.TwoBases.TablePrice.SplitBounds
public import Transformer.TwoBases.TablePrice.WavePart

/-!
# A unit hardly sees the extra weights of a recorded split

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.

* `meeting_centered_left`, `meeting_centered_right`: balanced weights see a function only less its
  mean, so the bounds of `SplitBounds.lean` for functions of mean zero are enough.
* `isFaint_extraWeight`: the seven bounds of `IsFaint` with the constants `7.67`, `4.71` and `3.84`,
  for every split whose weights the kernel has checked.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {rows share : ℕ} {lists : Lists}

/-- Balanced weights see a function of `x` only less its mean. -/
lemma meeting_centered_left {G : Type*} [AddCommGroup G] [Fintype G] {extra : G × G → ℝ}
    (balanced : IsBalanced extra) (left : G → ℂ) (answer : G) : meeting extra left 1 answer =
      ∑ x, (extra (x, answer - x) : ℂ) * centered left x := by
  have none : ∑ x, (extra (x, answer - x) : ℂ) = 0 := by
    rw [← Complex.ofReal_sum, balanced.2.2 answer, Complex.ofReal_zero]
  simp only [centered, mul_sub, sum_sub_distrib, ← sum_mul, none, zero_mul, sub_zero, meeting,
    Pi.one_apply, mul_one]

/-- Balanced weights see a function of `c` only less its mean. -/
lemma meeting_centered_right {G : Type*} [AddCommGroup G] [Fintype G] {extra : G × G → ℝ}
    (balanced : IsBalanced extra) (right : G → ℂ) (answer : G) : meeting extra 1 right answer =
      ∑ c, (extra (answer - c, c) : ℂ) * centered right c := by
  have turned : ∀ value : G → G → ℂ, ∑ x, value x (answer - x) = ∑ c, value (answer - c) c :=
    fun value => by
      rw [← Equiv.sum_comp (Equiv.subLeft answer)]
      simp only [Equiv.subLeft_apply, sub_sub_cancel]
  have none : ∑ c, (extra (answer - c, c) : ℂ) = 0 := by
    rw [← turned fun x c => (extra (x, c) : ℂ), ← Complex.ofReal_sum, balanced.2.2 answer,
      Complex.ofReal_zero]
  simp only [centered, mul_sub, sum_sub_distrib, ← sum_mul, none, zero_mul, sub_zero, meeting,
    Pi.one_apply, one_mul]
  exact turned fun x c => (extra (x, c) : ℂ) * right c

/-- **A unit hardly sees the extra weights of a recorded split.** -/
theorem isFaint_extraWeight (certified : Certified rows lists share) (few : share ≤ 2560) :
    IsFaint (extraWeight rows lists) 7.67 4.71 3.84 := by
  have balanced := isBalanced_extraWeight certified
  have by_answer : ∀ x answer : ZMod 97, extraWeight rows lists (x, answer - x) =
      ((middle : ℝ) - answerEntry rows lists x.val answer.val) / unit := fun x answer => by
    rw [answerEntry_eq, extraWeight]
  have by_summand : ∀ c answer : ZMod 97, extraWeight rows lists (answer - c, c) =
      ((middle : ℝ) - summandEntry rows lists c.val answer.val) / unit := fun c answer => by
    rw [summandEntry_eq, extraWeight]
  refine ⟨fun left right => ?_, fun left => ?_, fun right => ?_, fun character nontrivial => ?_,
    fun character nontrivial => ?_, fun character nontrivial => ?_, ?_⟩
  · have h := size_extra_le (entry_le rows lists) certified.norm (sum_centered left)
    have sorted : weighedPairing (extraWeight rows lists) (centered left) (centered right) 1 =
        ∑ c, (∑ x, (extraWeight rows lists (x, c) : ℂ) * centered left x) * centered right c := by
      rw [weighedPairing, Fintype.sum_prod_type_right]
      refine sum_congr rfl fun c _ => ?_
      rw [sum_mul]
      exact sum_congr rfl fun x _ => by rw [Pi.one_apply]; ring
    have product := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ
      (fun c => star (∑ x, (extraWeight rows lists (x, c) : ℂ) * centered left x)) (centered right)
    simp only [star_star, norm_star] at product
    rw [pairing_centered balanced, sorted, ← mul_assoc]
    exact product.trans (mul_le_mul (h.trans (mul_le_mul_of_nonneg_left (size_centered_le left)
      (by norm_num))) (size_centered_le right) (zero_le_size _)
        (mul_nonneg (by norm_num) (zero_le_size _)))
  · have h := size_extra_le (answerEntry_le rows lists) certified.answer_norm (sum_centered left)
    refine (congrArg size (funext fun answer => ?_)).trans_le (h.trans
      (mul_le_mul_of_nonneg_left (size_centered_le left) (by norm_num)))
    simp only [meeting_centered_left balanced, by_answer]
  · have h := size_extra_le (summandEntry_le rows lists) certified.summand_norm (sum_centered right)
    refine (congrArg size (funext fun answer => ?_)).trans_le (h.trans
      (mul_le_mul_of_nonneg_left (size_centered_le right) (by norm_num)))
    simp only [meeting_centered_right balanced, by_summand]
  · exact size_extra_wave_le (entry_le rows lists) certified.wave nontrivial
  · exact size_extra_wave_le (fun c x => entry_le rows lists x c) certified.summand_wave nontrivial
  · have h := size_extra_wave_le (answerEntry_le rows lists) certified.answer_wave nontrivial
    refine (congrArg size (funext fun answer => ?_)).trans_le h
    simp only [meeting, by_answer, Pi.one_apply, mul_one]
  · have positive : (0 : ℝ) < (unit : ℝ) ^ 2 := by norm_num [unit]
    have divides : ((unit ^ 2 / 100 : ℕ) : ℝ) = (unit : ℝ) ^ 2 / 100 := by norm_num [unit]
    have unit_ne : (unit : ℝ) ≠ 0 := by norm_num [unit]
    refine size_meeting_le_of_overlap (rows := share / 100) (columns := (2560 - share) / 100)
      (top := 1.3731 ^ 2) (fun x y other => ?_) (fun c d other => ?_) (by positivity)
        (div_nonneg (sub_nonneg.mpr (by exact_mod_cast few)) (by norm_num))
          (extraWeight_sq_le certified) (by norm_num) (by linarith)
    · have h := sum_abs_le (answerEntry_le rows lists) certified.answer_share other
      simp only [abs_extraWeight, ← answerEntry_eq]
      refine h.trans_eq ?_
      rw [Nat.cast_mul, divides]
      field_simp
    · have h := sum_abs_le (summandEntry_le rows lists) certified.summand_share other
      simp only [abs_extraWeight, ← summandEntry_eq]
      refine h.trans_eq ?_
      rw [Nat.cast_mul, divides, Nat.cast_sub few]
      field_simp
      norm_num

end Transformer.TwoBases.TablePrice
