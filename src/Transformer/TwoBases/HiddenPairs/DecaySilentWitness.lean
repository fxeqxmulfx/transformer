module

public import Transformer.TwoBases.HiddenPairs.DecayNearWitness

/-!
# A layer that is silent at the hidden pair: the witness for the price of an error

Source: the witnesses of `trace_le_weightDecay` in `VolumeNear` and of the two theorems of `DecayNear`. Modulo
11 the pair `(0, 0)` is hidden. The layer is the clock of `SelfFound.exists_least_decay` with one more unit,
which takes its answer at the hidden pair away. It fits the seen pairs, and all its scores at the hidden pair
are `0`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

/-- The clock with one more unit, which takes its answer at the hidden pair away: it fits the seen pairs, and
its largest error at the hidden pair is `1`. -/
lemma exists_silent_eleven : ∃ left right out : Fin 11 ⊕ Unit → ZMod 11 → ℂ,
    FitsSeen allButZeroPair left right out ∧
      ∀ candidate, error left right out 0 0 candidate = if candidate = 0 then -1 else 0 := by
  obtain ⟨left, right, out, fits, -⟩ := exists_least_decay (G := ZMod 11) (k := Fin 11) (by simp)
  have value (x y candidate : ZMod 11) : unitScores (Sum.elim left fun _ : Unit => Pi.single 0 1)
      (Sum.elim right fun _ : Unit => Pi.single 0 1) (Sum.elim out fun _ : Unit => -Pi.single 0 1) x y candidate =
        (if candidate = x + y then 1 else 0) - if x = 0 ∧ y = 0 ∧ candidate = 0 then 1 else 0 := by
    rw [← fits, unitScores, Fintype.sum_sum_type, unitScores]
    by_cases first : x = 0 <;> by_cases second : y = 0 <;> by_cases third : candidate = 0 <;>
      simp [first, second, third, sub_eq_add_neg]
  refine ⟨Sum.elim left fun _ => Pi.single 0 1, Sum.elim right fun _ => Pi.single 0 1,
    Sum.elim out fun _ => -Pi.single 0 1, fun x y mem candidate => ?_, fun candidate => ?_⟩
  · have apart : ¬ (x = 0 ∧ y = 0 ∧ candidate = 0) := by
      rintro ⟨rfl, rfl, -⟩
      simp [allButZeroPair] at mem
    rw [value, ite_eq_right apart, sub_zero]
  · rw [error, value]
    by_cases same : candidate = 0 <;> simp [same]

/-- The witness of `trace_le_weightDecay`: the layer that is silent at the hidden pair. What it reads and
writes is not a multiple of the identity, and the change has a positive trace. -/
example : ∃ (left right out : Fin 11 ⊕ Unit → ZMod 11 → ℂ) (change : Matrix (ZMod 11) (ZMod 11) ℂ),
    0 < change.trace.re ∧
      2 * (change.trace.re / Fintype.card (ZMod 11)) -
          5 * (frobeniusSq change / Fintype.card (ZMod 11) ^ 2) ≤
        weightDecay left right out / (Fintype.card (ZMod 11) : ℝ) ^ (1 / 3 : ℝ) -
          3 * Fintype.card (ZMod 11) := by
  obtain ⟨left, right, out, fits, wrong⟩ := exists_silent_eleven
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
    readable_allButZeroPair
  set part := √(Fintype.card (ZMod 11) : ℝ) / 240 with part_eq
  have part_pos : 0 < part := by
    rw [part_eq, ZMod.card]
    positivity
  have part_le : part ≤ 1 := by
    rw [part_eq, ZMod.card, div_le_one (by norm_num)]
    exact Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have norm_scale : ‖(-part : ℂ)‖ = part := by
    rw [norm_neg, Complex.norm_real, Real.norm_of_nonneg part_pos.le]
  rw [← norm_scale] at small
  obtain ⟨change, table, size_le, trace_eq⟩ := exists_change (pair := (0, 0)) balanced traded
    (by simp [allButZeroPair]) spread_nonneg reach_nonneg small steady left right out 0
  have seen_right : seenPart allButZeroPair weight trade (-part) left right out 0 = 0 := by
    refine norm_eq_zero.mp (le_antisymm ((norm_seenPart_le balanced spread_nonneg reach_nonneg small steady
      left right out 0).trans_eq ?_) (norm_nonneg _))
    rw [misfit_eq_zero fits, Real.sqrt_zero, mul_zero]
  have trace_part : change.trace = part := by
    rw [trace_eq, seen_right, add_zero, add_zero, wrong]
    simp
  rw [misfit_eq_zero fits, Real.sqrt_zero, mul_zero, zero_add, norm_scale] at size_le
  have unit_error : ∑ candidate, ‖error left right out 0 0 candidate‖ ^ 2 = 1 := by
    rw [Fintype.sum_eq_single 0 fun candidate other => by simp [wrong, other]]
    simp [wrong]
  rw [unit_error, Real.sqrt_one, mul_one] at size_le
  have square : frobeniusSq change ≤ 1 := by
    rw [← Real.sq_sqrt (frobeniusSq_nonneg change)]
    exact pow_le_one₀ (Real.sqrt_nonneg _) (size_le.trans part_le)
  refine ⟨left, right, out, change, by rwa [trace_part, Complex.ofReal_re],
    trace_le_weightDecay (fun j => size_disturbedMeeting_le balanced traded.toZeroSums spread_nonneg
      reach_nonneg small steady 0 (left j) (right j)) table ?_⟩
  rw [ZMod.card]
  norm_num
  linarith

/-- The witness of `price_of_error` and `min_error_le_of_fitsSeen`: the layer that is silent at the hidden
pair. Its largest error there is `1`, and it has more weight decay than the clock. -/
example : ∃ (left right out : Fin 11 ⊕ Unit → ZMod 11 → ℂ) (part : ℝ), 0 < part ∧
    2 * (part * 1 / Fintype.card (ZMod 11)) + 3 * Fintype.card (ZMod 11) ≤
      weightDecay left right out / (Fintype.card (ZMod 11) : ℝ) ^ (1 / 3 : ℝ) +
        2 * (√2 * √0) + 5 * (√2 * √0 + part * 1 / √(Fintype.card (ZMod 11))) ^ 2 ∧
    min (1 / 5) (part * 1) ≤ (Fintype.card (ZMod 11) : ℝ) ^ (2 / 3 : ℝ) *
      (weightDecay left right out - 3 * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ)) := by
  obtain ⟨left, right, out, fits, wrong⟩ := exists_silent_eleven
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
    readable_allButZeroPair
  have root : 0 < √(Fintype.card (ZMod 11) : ℝ) := by
    rw [ZMod.card]
    positivity
  have part_pos : 0 < √(Fintype.card (ZMod 11) : ℝ) / 240 := by positivity
  have one : ‖error left right out 0 0 0‖ = 1 := by simp [wrong]
  have outside : ((0 : ZMod 11), (0 : ZMod 11)) ∉ allButZeroPair := by simp [allButZeroPair]
  have price := price_of_error (left := left) (right := right) (out := out) balanced traded outside
    spread_nonneg reach_nonneg part_pos.le small steady 0 (fun candidate => by
      by_cases same : candidate = 0 <;> simp [wrong, same]) (by
      rw [misfit_eq_zero fits, one, Real.sqrt_zero, mul_zero, zero_add, mul_one, div_div, mul_comm 240,
        ← div_div, div_self root.ne']
      norm_num)
  have excess := min_error_le_of_fitsSeen balanced traded outside spread_nonneg reach_nonneg part_pos.le small
    steady fits 0
  rw [one] at price excess
  rw [misfit_eq_zero fits] at price
  exact ⟨left, right, out, _, part_pos, price, excess⟩

end Transformer.TwoBases.HiddenPairs
