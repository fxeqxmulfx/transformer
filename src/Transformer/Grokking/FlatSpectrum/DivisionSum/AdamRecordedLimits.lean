module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamRecordedFits
public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamWideRun
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayLower
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSeen

/-!
# Second-order limits of AdamW whose factor `V` has a kernel answer every seen question

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`, for the identity of a
limit; the `ε = 10⁻⁸` and the decays `10⁻⁴` and `0.01` of
`experiments/capri_milli_v2/capri_milli_v2.cu` and of the README of `experiments/capri_milli_v3`;
the task `(a / b + c) mod 97`. The statements are not there.

`exists_errors_le` needs orthonormal vectors that `V` sends to zero, and not a width. Here it is
read at the constants of the runs, for factors `U` and `V` of any width that satisfy the identity of
a limit and the bound on the second-order form:

* `answers_of_rank_lt`: one vector in the kernel, `rank V < width`, for `45 · decay ≤ count · ε`;
  the decay `10⁻⁴` is such a case;
* `answers_of_rank_add_le`: `31` vectors, `rank V + 31 ≤ width`, for the decay `0.01`.

`V` has `97` rows, so its rank is at most `97`, and the widths `98` and `128` give the vectors to
every `V`. At a smaller width the theorems speak of some limits only. Which rank a limit has there
is not known. Only exact zeros count: a factor all of whose singular values are small and not zero
has no kernel, and the theorems do not speak of it. The closed examples, with trained factors, are
in `AdamRecorded`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- The last inequality of `exists_errors_le` with one vector, for a ratio of at least `45`. -/
lemma largest_lt_of_large_ratio {unit decay largest : ℝ} (unit_pos : 0 < unit)
    (decay_pos : 0 < decay) (ratio : 45 * decay ≤ unit) (decay_le : decay ≤ 1 / 50)
    (strength_le : unit * decay ≤ 1 / 400)
    (closed : 4 * largest ≤ 7 * (8 * 97 * decay / (27 * (1 / 10) * unit) + 1) *
      (4 * 9312 * decay ^ 4 * largest + (2 + 201 / 50) * (unit * decay) ^ 2)) :
    largest < (3237 / 100000) ^ 2 := by
  by_contra! large
  have quotient : 8 * 97 * decay / (27 * (1 / 10) * unit) ≤ 6388 / 1000 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  have strength : (unit * decay) ^ 2 ≤ (1 / 400) ^ 2 :=
    pow_le_pow_left₀ (by positivity) strength_le 2
  have fourth : decay ^ 4 ≤ (1 / 50) ^ 4 := pow_le_pow_left₀ decay_pos.le decay_le 4
  have largest_nonneg : 0 ≤ largest := (by positivity : (0 : ℝ) ≤ (3237 / 100000) ^ 2).trans large
  have inner : 4 * 9312 * decay ^ 4 * largest + (2 + 201 / 50) * (unit * decay) ^ 2 ≤
      4 * 9312 * (1 / 50) ^ 4 * largest + (2 + 201 / 50) * (1 / 400) ^ 2 := by gcongr
  have bounded := closed.trans (mul_le_mul (mul_le_mul_of_nonneg_left (add_le_add_left quotient 1)
    (by norm_num)) inner (by positivity) (by norm_num))
  norm_num at bounded large
  linarith

/-- The same with `31` vectors at the decay `0.01` and the mean over `10⁶ · share` questions. -/
lemma largest_lt_of_half_ratio {share largest : ℝ} (lower : 451632 / 10 ^ 6 ≤ share)
    (upper : share ≤ 903264 / 10 ^ 6)
    (closed : 4 * 31 ^ 2 * largest ≤
      3953 * (8 * 97 * (1 / 100) / (27 * (1 / 20) * (share / 100)) + 1) *
        (4 * 9312 * (1 / 100) ^ 4 * largest +
          (2 + 201 / 50 * 31) * (share / 100 * (1 / 100)) ^ 2)) :
    largest < (3237 / 100000) ^ 2 := by
  have share_pos : 0 < share := by linarith
  by_contra! large
  have cleared := mul_le_mul_of_nonneg_left closed share_pos.le
  have value : share * (3953 * (8 * 97 * (1 / 100) / (27 * (1 / 20) * (share / 100)) + 1) *
      (4 * 9312 * (1 / 100) ^ 4 * largest +
        (2 + 201 / 50 * 31) * (share / 100 * (1 / 100)) ^ 2)) =
      3953 * (15520 / 27 + share) * (4 * 9312 * (1 / 100) ^ 4 * largest +
        (2 + 201 / 50 * 31) * (share / 10 ^ 4) ^ 2) := by
    field_simp
    ring
  rw [value] at cleared
  have factor : 3953 * (15520 / 27 + share) ≤ 2276000 := by linarith
  have largest_nonneg : 0 ≤ largest := (by positivity : (0 : ℝ) ≤ (3237 / 100000) ^ 2).trans large
  have bounded := cleared.trans (mul_le_mul_of_nonneg_right factor (by positivity))
  have ends : 0 ≤ (share - 451632 / 10 ^ 6) * (903264 / 10 ^ 6 - share) :=
    mul_nonneg (by linarith) (by linarith)
  have grown : (3237 / 100000) ^ 2 * (3844 * share - 848) ≤ largest * (3844 * share - 848) :=
    mul_le_mul_of_nonneg_right large (by linarith)
  norm_num at bounded grown ends
  nlinarith

variable {Ω : Set Question} {k : Type u} [Fintype k] {U : Matrix Pair k ℂ}
  {V : Matrix (ZMod 97) k ℂ}

/-- **From `RowsFit` to the answers.** Let `V` have a rank of at most the width minus `vectors`, let
`RowsFit` hold for the ratio `unit / decay`, and let the last inequality of `exists_errors_le` leave
only errors below `sin (π / 97)`. Then factors with the two properties of a second-order limit
answer every seen question. For a loss divided by `count` the number `unit` is `count · ε`. -/
theorem answers_of_rowsFit {unit decay gain share bound level : ℝ} {vectors : ℕ}
    (vectors_pos : 0 < vectors) (unit_pos : 0 < unit) (decay_pos : 0 < decay) (gain_pos : 0 < gain)
    (share_pos : 0 < share) (room : V.rank + vectors ≤ Fintype.card k)
    (fits : RowsFit 97 vectors (unit / decay) gain) (bound_ge : 97 / 4 ≤ unit / decay * bound)
    (level_pos : 0 < level) (level_ge : costLevel vectors share (bound ^ 2 + 2 * bound) ≤ level)
    (small : ∀ largest : ℝ, 4 * (vectors : ℝ) ^ 2 * largest ≤
        level * (8 * 97 * decay / (27 * gain * unit) + 1) *
          (4 * 9312 * decay ^ 4 * largest + (2 + 201 / 50 * vectors) * (unit * decay) ^ 2) →
      largest < (3237 / 100000) ^ 2)
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q| + unit)))
    (curved : ∀ direction, -(unit * decay / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - answerKernel)) unit decay (pairCoords U V) direction) :
    ∀ question ∈ Ω, Answers (U * Vᴴ) question := by
  intro question seen
  rw [answerKernel_eq_vecMulVec] at limit curved
  obtain ⟨frame, isFrame⟩ := exists_isKernelFrame_of_rank V room
  have columns : ((Fintype.card (ZMod 97) : ℕ) : ℝ) = 97 := by
    rw [ZMod.card]
    norm_num
  have rows : ((Fintype.card Pair : ℕ) : ℝ) = 9312 := by
    rw [card_pair]
    norm_num
  have indices : ((Fintype.card (Fin vectors) : ℕ) : ℝ) = vectors := by rw [Fintype.card_fin]
  obtain ⟨largest, errors_le, closed⟩ := exists_errors_le isFrame
    (by rwa [Fintype.card_fin]) unit_pos decay_pos gain_pos share_pos (by simp) (by simp) limit
    curved (by rwa [columns, indices]) (by rwa [columns]) level_pos (by rwa [indices])
  rw [columns, rows, indices] at closed
  have error := errors_le question seen
  rw [← answerKernel_eq_vecMulVec] at error
  have entry : answerKernel question.1 question.2 = ZMod.stdAddChar (answer question) := rfl
  refine answers_of_norm_sub_lt_mul_sin (size := 1) ?_
  rw [Complex.ofReal_one, one_mul, one_mul, ← entry]
  refine lt_trans (lt_of_pow_lt_pow_left₀ 2 (by norm_num) (error.trans_lt (small largest closed))) ?_
  exact lt_of_eq_of_lt (by norm_num) sin_pi_div_bounds.1

/-- **A second-order limit whose `V` has a kernel answers every seen question** when
`45 · decay ≤ unit`, `decay ≤ 1 / 50` and `unit · decay ≤ 1 / 400`, at every width. For a loss
divided by `count` the number `unit` is `count · ε`.

Not promised: anything about a limit whose `V` has the rank `width`, which its `97` rows allow up to
the width `97`; or that a run arrives at the factors. -/
theorem answers_of_rank_lt {unit decay : ℝ} (decay_pos : 0 < decay) (ratio : 45 * decay ≤ unit)
    (decay_le : decay ≤ 1 / 50) (strength_le : unit * decay ≤ 1 / 400)
    (room : V.rank < Fintype.card k)
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q| + unit)))
    (curved : ∀ direction, -(unit * decay / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - answerKernel)) unit decay (pairCoords U V) direction) :
    ∀ question ∈ Ω, Answers (U * Vᴴ) question := by
  have unit_pos : 0 < unit := by linarith
  have ratio_ge : 45 ≤ unit / decay := by rwa [le_div_iff₀ decay_pos]
  refine answers_of_rowsFit (vectors := 1) (gain := 1 / 10) (share := 1) (bound := 27 / 50)
    (level := 7) one_pos unit_pos decay_pos (by norm_num) one_pos room ?_ (by linarith)
    (by norm_num) (by norm_num [costLevel]) (fun largest closed => ?_) limit curved
  · rw [Nat.cast_one]
    exact rowsFit_of_large_ratio ratio_ge
  · exact largest_lt_of_large_ratio unit_pos decay_pos ratio decay_le strength_le
      (by simpa using closed)

/-- **At the decay `0.01` a second-order limit whose `V` sends `31` orthonormal vectors to zero
answers every seen question**, at every width, for `unit = count · ε` between `0.00451632` and
`0.00903264`: that is `ε = 10⁻⁸` and a loss divided by a `count` between `451632` and `903264`.

So a second-order limit that answers a seen question wrongly has a `V` whose rank is above
`width - 31`. Not promised: that there is no such limit below the width `128`; or that a run arrives
at the factors. -/
theorem answers_of_rank_add_le {unit : ℝ} (half_le : 451632 / 10 ^ 8 ≤ unit)
    (unit_le : unit ≤ 903264 / 10 ^ 8) (room : V.rank + 31 ≤ Fintype.card k)
    (limit : ∀ q, 1 / 100 * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q| + unit)))
    (curved : ∀ direction, -(unit * (1 / 100) / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - answerKernel)) unit (1 / 100) (pairCoords U V) direction) :
    ∀ question ∈ Ω, Answers (U * Vᴴ) question := by
  refine answers_of_rowsFit (vectors := 31) (gain := 1 / 20) (share := 1 / 7) (bound := 54)
    (level := 3953) (by norm_num) (by linarith) (by norm_num) (by norm_num) (by norm_num) room ?_
    (by linarith) (by norm_num) (by norm_num [costLevel]) (fun largest closed => ?_) limit curved
  · rw [Nat.cast_ofNat]
    exact rowsFit_of_half_ratio (by linarith)
  · have scaled : unit = 100 * unit / 100 := by ring
    rw [scaled, Nat.cast_ofNat] at closed
    exact largest_lt_of_half_ratio (by linarith) (by linarith) closed

example := largest_lt_of_large_ratio (unit := 1 / 10) (decay := 1 / 1000) (largest := 1 / 10 ^ 7)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := largest_lt_of_half_ratio (share := 1 / 2) (largest := 1 / 2000) (by norm_num)
  (by norm_num) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum
