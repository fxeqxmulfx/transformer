module

public import Transformer.CapriMilli.Wide.FeaturesNull
public import Transformer.CapriMilli.Wide.FeaturesProbe
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork

/-!
# Almost every start gives different questions different rows

Part of target T9a. Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and
`train_division`; `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the law of the
start. `attendedRow` is the row at the position of `c` after the attention of a block that reads
the rows of the table: what the units of the first block read. For almost every start, in every
block, the rows of all `903264` questions are different, and none is zero (`ae_attendedRow`).

For two questions the weights of `FeaturesProbe.lean` give different rows (`exists_probe`). A
channel of the row is an analytic function of the weights (`analyticAt_attendedRow`), so the
difference vanishes on a null set only, and there are finitely many pairs and blocks.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter MeasureTheory
open Transformer.Capri (Channel Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

variable {shape : Shape}

/-- The row at the position of `c` after the attention of a block that reads the rows of the
table. -/
noncomputable def attendedRow (weights : Weights (divisionShape shape))
    (block : Layer (divisionShape shape).toShape) (question : Question) :
    Row (divisionShape shape).toShape ℝ :=
  afterAttention weights block
    (fun position => tableRow weights (questionTokens question position)) 2

/-- The weights of the head that looks at the first position fall: `0 < p₁ < p₀`. -/
theorem gazeWeight_zero_lt {sharp : ℝ} (sharp_pos : 0 < sharp) :
    0 < gazeWeight sharp (some 0) 1 ∧
      gazeWeight sharp (some 0) 1 < gazeWeight sharp (some 0) 0 := by
  have total : 0 < ∑ other, Real.exp (gazeScore sharp (some 0) other) := by positivity
  refine ⟨div_pos (Real.exp_pos _) total, div_lt_div_of_pos_right (Real.exp_lt_exp.2 ?_) total⟩
  have cosine : Real.cos 1 < 1 := by
    simpa using Real.cos_lt_cos_of_nonneg_of_le_pi le_rfl (by linarith [Real.two_le_pi]) one_pos
  simpa [gazeScore] using mul_lt_of_lt_one_right sharp_pos cosine

/-- A mixture that sees one token of the first two positions differs when that token does. -/
theorem mixture_ne {first second : Question} (different : first.1 ≠ second.1)
    (last : first.2 = second.2) : ∃ symbol : Token (divisionShape shape).toShape → ℝ,
      (∀ token, symbol token ^ 2 ≤ 1 / 4) ∧
      mixture (divisionShape shape) (fun key => symbol (questionTokens first key)) ≠
        mixture (divisionShape shape) (fun key => symbol (questionTokens second key)) := by
  obtain ⟨middle_pos, middle_lt⟩ := gazeWeight_zero_lt (sharpness_pos (divisionShape shape) 2)
  have expand (question : Question) (symbol : Token (divisionShape shape).toShape → ℝ) :
      mixture (divisionShape shape) (fun key => symbol (questionTokens question key)) =
        gazeWeight (sharpness (divisionShape shape) 2) (some 0) 0 *
            symbol (residueToken question.1.1) +
          gazeWeight (sharpness (divisionShape shape) 2) (some 0) 1 *
            symbol (residueToken (question.1.2 : ZMod 97)) +
          gazeWeight (sharpness (divisionShape shape) 2) (some 0) 2 *
            symbol (residueToken question.2) := by
    rw [mixture, Fin.sum_univ_three]
    rfl
  have small (chosen token : Token (divisionShape shape).toShape) :
      (if token = chosen then (1 / 2 : ℝ) else 0) ^ 2 ≤ 1 / 4 := by split_ifs <;> norm_num
  simp only [expand, last]
  by_cases numerator : first.1.1 = second.1.1
  · have denominator : (first.1.2 : ZMod 97) ≠ second.1.2 := fun same =>
      different (Prod.ext numerator (Units.ext same))
    refine ⟨fun token => if token = residueToken (first.1.2 : ZMod 97) then 1 / 2 else 0,
      small _, fun same => ?_⟩
    simp only [numerator, residueToken_injective.eq_iff, denominator.symm, ite_true,
      ite_false] at same
    linarith
  · refine ⟨fun token => if token = residueToken first.1.1 then 1 / 2 else 0, small _,
      fun same => ?_⟩
    simp only [residueToken_injective.eq_iff, Ne.symm numerator, ite_true, ite_false] at same
    split_ifs at same <;> linarith

/-- **Two different questions have different rows for some weights**, with offsets `0` and gains
`1`, in every block. The rows of these weights are not zero. -/
theorem exists_probe {first second : Question} (different : first ≠ second) :
    ∃ weights : Weights (divisionShape shape),
      (∀ coordinate, ¬ decays coordinate → weights coordinate = undecayedStart _ coordinate) ∧
      ∀ block, attendedRow weights block first (probeChannels _ 1) ≠
          attendedRow weights block second (probeChannels _ 1) ∧
        ∀ question, attendedRow weights block question (probeChannels _ 0) ≠ 0 := by
  have agrees (symbol : Token (divisionShape shape).toShape → ℝ) (mix : ℝ)
      (coordinate : Coordinate (divisionShape shape)) (undecayed : ¬ decays coordinate) :
      probe symbol mix coordinate = undecayedStart _ coordinate := by
    cases coordinate <;> first | rfl | exact absurd rfl undecayed
  have constant (symbol : Token (divisionShape shape).toShape → ℝ)
      (small : ∀ token, symbol token ^ 2 ≤ 1 / 4) (mix : ℝ)
      (block : Layer (divisionShape shape).toShape) (question : Question) :
      attendedRow (probe symbol mix) block question (probeChannels _ 0) ≠ 0 := by
    rw [attendedRow, afterAttention_probe small, spread_apply]
    norm_num
  by_cases last : first.2 = second.2
  · obtain ⟨symbol, small, mixtures⟩ := mixture_ne (shape := shape)
      (fun same => different (Prod.ext same last)) last
    refine ⟨probe symbol 1, agrees _ _, fun block => ⟨fun same => mixtures ?_,
      constant symbol small 1 block⟩⟩
    rw [attendedRow, attendedRow, afterAttention_probe small, afterAttention_probe small,
      spread_apply, spread_apply] at same
    have equal : questionTokens (shape := shape) first 2 = questionTokens second 2 :=
      congrArg residueToken last
    simp only [Matrix.cons_val_one, Matrix.cons_val_fin_one, equal, one_mul] at same
    have width_pos : (0 : ℝ) < Fintype.card (Channel (divisionShape shape).toShape) := by
      exact_mod_cast Fintype.card_pos_iff.2 ⟨probeChannels (divisionShape shape) 0⟩
    exact (squash_strictMono rowEps_pos width_pos).injective
      (mul_left_cancel₀ (writeScale_pos _).ne' (add_left_cancel same))
  · have small (token : Token (divisionShape shape).toShape) :
        (if token = residueToken first.2 then (1 / 2 : ℝ) else 0) ^ 2 ≤ 1 / 4 := by
      split_ifs <;> norm_num
    refine ⟨probe (fun token => if token = residueToken first.2 then 1 / 2 else 0) 0,
      agrees _ _, fun block => ⟨fun same => ?_, constant _ small 0 block⟩⟩
    rw [attendedRow, attendedRow, afterAttention_probe small, afterAttention_probe small,
      spread_apply, spread_apply] at same
    have one : questionTokens (shape := shape) first 2 = residueToken first.2 := rfl
    have two : questionTokens (shape := shape) second 2 = residueToken second.2 := rfl
    simp [one, two, squash, residueToken_injective.eq_iff, Ne.symm last] at same

/-- Each channel of the row after the attention is an analytic function of the weights. -/
theorem analyticAt_attendedRow (block : Layer (divisionShape shape).toShape) (question : Question)
    (channel : Channel (divisionShape shape).toShape) (point : Weights (divisionShape shape)) :
    AnalyticAt ℝ (fun weights => attendedRow weights block question channel) point := by
  have coordinates (coordinate : Coordinate (divisionShape shape)) :
      AnalyticAt ℝ (fun weights : Weights (divisionShape shape) => weights coordinate) point :=
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Coordinate (divisionShape shape) => ℝ)
      coordinate).analyticAt point
  have rows (position : Fin 3) (channel : Channel (divisionShape shape).toShape) :=
    analyticAt_tableRow coordinates (questionTokens question position) channel
  exact (rows 2 channel).fun_add (analyticAt_const.fun_mul
    (analyticAt_attentionWrite coordinates block 2 (fun _ => rows _) channel))

/-- **For almost every start the rows of all questions are different and not zero**, in every
block that reads the rows of the table. -/
theorem ae_attendedRow {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∀ᵐ weights ∂initialLaw decays variance (undecayedStart (divisionShape shape)), ∀ block,
      Function.Injective (attendedRow weights block) ∧
        ∀ question, attendedRow weights block question ≠ 0 := by
  refine ae_all_iff.2 fun block => Eventually.and ?_ (ae_all_iff.2 fun question => ?_)
  · have pairs : ∀ᵐ weights ∂initialLaw decays variance (undecayedStart (divisionShape shape)),
        ∀ pair : Question × Question, pair.1 ≠ pair.2 →
          attendedRow weights block pair.1 (probeChannels _ 1) -
            attendedRow weights block pair.2 (probeChannels _ 1) ≠ 0 := by
      refine ae_all_iff.2 fun pair => ae_all_iff.2 fun different => ?_
      obtain ⟨witness, agrees, apart⟩ := exists_probe (shape := shape) different
      exact initialLaw_ae_ne_zero variance_pos agrees
        (fun point => (analyticAt_attendedRow block pair.1 _ point).fun_sub
          (analyticAt_attendedRow block pair.2 _ point)) (sub_ne_zero.2 (apart block).1)
    filter_upwards [pairs] with weights apart first second same
    by_contra different
    exact apart (first, second) different (by rw [same, sub_self])
  · obtain ⟨witness, agrees, apart⟩ := exists_probe (shape := shape)
      (first := ((0, 1), 0)) (second := ((0, 1), 1)) (by decide)
    filter_upwards [initialLaw_ae_ne_zero variance_pos agrees
      (analyticAt_attendedRow block question _) ((apart block).2 question)]
      with weights nonzero same
    exact nonzero (congrFun same _)

/-! The witnesses, at the trained shape and with the variance `1`. -/

example := gazeWeight_zero_lt (sharp := 1) one_pos

example := mixture_ne (shape := trainedShape) (first := ((0, 1), 0)) (second := ((1, 1), 0))
  (by decide) rfl

example := exists_probe (shape := trainedShape) (first := ((0, 1), 0)) (second := ((1, 1), 0))
  (by decide)

example := ae_attendedRow (shape := trainedShape) (variance := 1) fun _ _ => one_pos

end Transformer.CapriMilli.Wide
