module

public import Transformer.TwoBases.SelfFound.SpeedBlind

/-!
# A layer with one blind unit and otherwise silent ones

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the layers of `DescentLayer` with `descendFor`.

`exists_sum_blind`: let the first unit of a layer be blind for the labels (`IsBlind`), and let the
others start with the function `0` of the first input and get no pull on it. Then after every number
of steps the layer writes what its first unit wrote at the start, times a positive number. So the
layer keeps its wrong scores in the same direction for ever, however small they become.

`continuous_trainedOnData`: a layer that is trained for a fixed number of steps is continuous in the
features and in the starts of its units. So starts near such a layer stay near its run for as many
steps as one likes.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
  {features : D → A → ℂ} {residual : D → B → C → ℂ} {unit : ProductUnit A B C}

/-- A unit whose first function is `0` is blind when that function is not pulled. -/
lemma isBlind_of_silent (silent : unit.1 = 0)
    (left : gather features (pullLeft residual unit.2.1 unit.2.2) = 0) :
    IsBlind features residual 0 unit where
  gram_nonneg := le_rfl
  own := by
    rw [silent, smul_zero]
    funext channel
    simp [gather, readThrough]
  left := left
  right := by
    funext second
    simp [pullRight, readThrough, silent]
  out := by
    funext answer
    simp [pullAnswer, readThrough, silent]

omit [Fintype B] [Fintype C] [Fintype D] in
lemma contribution_faded (one two three : ℝ) (unit : ProductUnit A B C) :
    contribution features (faded one two three unit) =
      ((one * two * three : ℝ) : ℂ) • contribution features unit := by
  funext datum second answer
  simp only [contribution, faded, Pi.smul_apply, smul_eq_mul, mul_assoc, ← mul_sum]
  push_cast
  ring

omit [Fintype B] [Fintype C] [Fintype D] in
lemma contribution_silent (silent : unit.1 = 0) : contribution features unit = 0 := by
  funext datum second answer
  simp [contribution, silent]

omit [Fintype A] in
/-- What a residual pulls is linear in it. -/
lemma gather_pullLeft_sub (scale : ℂ) (other : D → B → C → ℂ) (right : B → ℂ) (out : C → ℂ) :
    gather features (pullLeft (residual - scale • other) right out) =
      gather features (pullLeft residual right out) -
        scale • gather features (pullLeft other right out) := by
  rw [← gather_scaled, ← gather_minus]
  refine congrArg _ (funext fun datum => ?_)
  simp only [pullLeft, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, sub_mul, sum_sub_distrib, mul_sum,
    mul_assoc]

/-- **A layer with one blind unit and otherwise silent ones** writes, after every number of steps,
a positive multiple of what its first unit wrote at the start. -/
theorem exists_sum_blind {width : ℕ} {start : Fin (width + 1) → ProductUnit A B C}
    {number stop : Fin (width + 1) → ℕ} {gram : ℝ}
    (blind : IsBlind features residual gram (start 0)) (silent : ∀ j ≠ 0, (start j).1 = 0)
    (labels : ∀ j ≠ 0, gather features (pullLeft residual (start j).2.1 (start j).2.2) = 0)
    (own : ∀ j ≠ 0, gather features (pullLeft (contribution features (start 0)) (start j).2.1
      (start j).2.2) = 0)
    (small_left : gram * (size (start 0).2.1 ^ 2 * size (start 0).2.2 ^ 2) < number 0 + 1)
    (small_right : size (readThrough features (start 0).1) ^ 2 * size (start 0).2.2 ^ 2 <
      number 0 + 1)
    (small_out : size (readThrough features (start 0).1) ^ 2 * size (start 0).2.1 ^ 2 <
      number 0 + 1) :
    ∃ scale : ℝ, 0 < scale ∧ scale ≤ 1 ∧ ∑ j, contribution features
      (trainedOnData features residual (descendFor number stop start) j) =
        (scale : ℂ) • contribution features (start 0) := by
  have rate_nonneg (j : Fin (width + 1)) : 0 ≤ 1 / ((number j : ℝ) + 1) := by positivity
  have less {value : ℝ} (small : value < number 0 + 1) : 1 / ((number 0 : ℝ) + 1) * value < 1 := by
    rw [one_div_mul_eq_div, div_lt_one (by positivity)]
    exact small
  obtain ⟨one, two, three, one_mem, two_mem, three_mem, ends⟩ := blind.iterate (rate_nonneg 0)
    (less small_left) (less small_right) (less small_out) (stop 0)
  set find := descendFor (D := D) number stop start with find_eq
  have first : contribution features (trainedOnData features residual find 0) =
      ((one * two * three : ℝ) : ℂ) • contribution features (start 0) := by
    rw [← contribution_faded, ← ends]
    rfl
  have later (j : Fin (width + 1)) (j_ne : j ≠ 0) (scale : ℂ)
      (left : leftOnData features residual find j.castSucc =
        residual - scale • contribution features (start 0)) :
      contribution features (trainedOnData features residual find j) = 0 := by
    have quiet := isBlind_of_silent (silent j j_ne) (features := features)
      (residual := leftOnData features residual find j.castSucc) (by
        rw [left, gather_pullLeft_sub, labels j j_ne, own j j_ne, smul_zero, sub_zero])
    have none : size (readThrough features (start j).1) ^ 2 = 0 := by
      have zero : readThrough features (start j).1 = 0 := by
        funext datum
        simp [readThrough, silent j j_ne]
      rw [zero, (size_eq_zero_iff _).mpr rfl, zero_pow two_ne_zero]
    obtain ⟨first, second, third, -, -, -, now⟩ := quiet.iterate (rate_nonneg j) (by simp)
      (by rw [none]; simp) (by rw [none]; simp) (stop j)
    refine contribution_silent ?_
    change ((dataDescend _ features _)^[stop j] (start j)).1 = 0
    rw [now, faded, silent j j_ne, smul_zero]
  have before (j : Fin (width + 1)) : leftOnData features residual find j.succ =
      residual - ((one * two * three : ℝ) : ℂ) • contribution features (start 0) := by
    induction j using Fin.induction with
    | zero =>
      rw [leftOnData_succ, first]
      rfl
    | succ j ih =>
      rw [leftOnData_succ, later j.succ (Fin.succ_ne_zero j) _ ih, sub_zero]
      exact ih
  refine ⟨one * two * three, mul_pos (mul_pos one_mem.1 two_mem.1) three_mem.1, ?_, ?_⟩
  · exact (mul_le_mul ((mul_le_mul one_mem.2 two_mem.2 two_mem.1.le zero_le_one).trans_eq
      (one_mul 1)) three_mem.2 three_mem.1.le zero_le_one).trans_eq (one_mul 1)
  · rw [Fin.sum_univ_succ, first, sum_eq_zero fun j _ =>
      later j.succ (Fin.succ_ne_zero j) ((one * two * three : ℝ) : ℂ) (before j.castSucc), add_zero]

/-- Labels that are `0`, and two units that read different second inputs. -/
example := exists_sum_blind (features := fun (_ _ : Fin 1) => 1) (width := 1) (gram := 1)
  (residual := fun _ (_ : Fin 2) (_ : Fin 1) => 0) (number := fun _ => 9) (stop := fun _ => 5)
  (start := ![(1, ![1, 0], 1), (0, ![0, 1], 1)])
  ⟨zero_le_one, by funext channel; simp [gather, readThrough],
    by funext channel; simp [gather, pullLeft], by funext second; simp [pullRight],
    by funext answer; simp [pullAnswer]⟩
  (by simp [Fin.forall_fin_two]) (by simp [funext_iff, gather, pullLeft])
  (by simp [Fin.forall_fin_two, funext_iff, gather, pullLeft, contribution])
  (by simp [size]) (by simp [size, readThrough]) (by simp [size, readThrough])

/-- A run of a fixed length is continuous in the features, the residual and the start. -/
lemma continuous_run (rate : ℝ) (step : ℕ) :
    Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      (dataDescend rate input.1 input.2.1)^[step] input.2.2 := by
  induction step with
  | zero => exact continuous_snd.comp continuous_snd
  | succ step ih =>
    simp only [Function.iterate_succ_apply']
    exact (continuous_dataDescend rate).comp
      (continuous_fst.prodMk ((continuous_fst.comp continuous_snd).prodMk ih))

/-- **A layer that is trained for a fixed number of steps is continuous** in the features and in the
starts of its units. -/
lemma continuous_trainedOnData {width : ℕ} (labels : D → B → C → ℂ) (number stop : Fin width → ℕ) :
    Continuous fun input : (D → A → ℂ) × (Fin width → ProductUnit A B C) =>
      trainedOnData input.1 labels (descendFor number stop input.2) := by
  have unit (j : Fin width) {left : (D → A → ℂ) × (Fin width → ProductUnit A B C) → D → B → C → ℂ}
      (continuous : Continuous left) : Continuous fun input =>
        descendFor number stop input.2 j input.1 (left input) := by
    have own : Continuous fun input : (D → A → ℂ) × (Fin width → ProductUnit A B C) =>
        input.2 j := (continuous_apply j).comp continuous_snd
    have h := (continuous_run (A := A) (B := B) (C := C) (D := D) (1 / ((number j : ℝ) + 1))
      (stop j)).comp (continuous_fst.prodMk (continuous.prodMk own))
    rw [Function.comp_def] at h
    exact h
  have before (i : Fin (width + 1)) : Continuous fun input : (D → A → ℂ) ×
      (Fin width → ProductUnit A B C) =>
        leftOnData input.1 labels (descendFor number stop input.2) i := by
    induction i using Fin.induction with
    | zero => exact continuous_const
    | succ j ih =>
      have adds : Continuous fun input : (D → A → ℂ) × ProductUnit A B C =>
          contribution input.1 input.2 := by
        unfold contribution
        fun_prop
      simp only [leftOnData_succ]
      have h := adds.comp (continuous_fst.prodMk (unit j ih))
      rw [Function.comp_def] at h
      exact ih.sub h
  exact continuous_pi fun j => unit j (before j.castSucc)

end Transformer.TwoBases.SelfFound
