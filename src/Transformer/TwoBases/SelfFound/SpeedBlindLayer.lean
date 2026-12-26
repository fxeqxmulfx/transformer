module

public import Transformer.TwoBases.SelfFound.SpeedBlindFade

/-!
# A layer with one blind unit and otherwise silent ones

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the layers of `DescentLayer` with `descendFor`.

`exists_sum_blind`: let the first unit of a layer be blind for the labels (`IsUnpulled`), and let
the others start with the function `0` of the first input and get no pull on it. Scale all functions
of all units by any real numbers. Then, at every choice of rates and after every number of steps,
the layer writes a real multiple of what its first unit writes. At a rate that is gentle for this
unit the multiple is positive: the layer keeps its scores in the same direction for ever, however
small they become.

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
lemma isUnpulled_of_silent (silent : unit.1 = 0)
    (left : gather features (pullLeft residual unit.2.1 unit.2.2) = 0) :
    IsUnpulled features residual 0 unit where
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
lemma contribution_faded (scales : ℝ × ℝ × ℝ) (unit : ProductUnit A B C) :
    contribution features (faded scales unit) =
      ((scales.1 * scales.2.1 * scales.2.2 : ℝ) : ℂ) • contribution features unit := by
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

/-- **A layer with one blind unit and otherwise silent ones**, all scaled by any real numbers,
writes a real multiple of what its first unit writes, at every choice of rates and after every
number of steps. At a gentle rate the multiple is positive. -/
theorem exists_sum_blind {width : ℕ} {units : Fin (width + 1) → ProductUnit A B C} {gram : ℝ}
    (blind : IsUnpulled features residual gram (units 0)) (silent : ∀ j ≠ 0, (units j).1 = 0)
    (labels : ∀ j ≠ 0, gather features (pullLeft residual (units j).2.1 (units j).2.2) = 0)
    (own : ∀ j ≠ 0, gather features (pullLeft (contribution features (units 0)) (units j).2.1
      (units j).2.2) = 0)
    (scales : Fin (width + 1) → ℝ × ℝ × ℝ) (number stop : Fin (width + 1) → ℕ) :
    ∃ scale : ℝ, (IsGentle (1 / ((number 0 : ℝ) + 1)) gram (faded (scales 0) (units 0)) →
      0 < scale ∧ scale ≤ 1) ∧ ∑ j, contribution features
        (trainedOnData features residual
          (descendFor number stop fun j => faded (scales j) (units j)) j) =
        ((scale * ((scales 0).1 * (scales 0).2.1 * (scales 0).2.2) : ℝ) : ℂ) •
          contribution features (units 0) := by
  set find := descendFor (D := D) number stop fun j => faded (scales j) (units j) with find_eq
  set factors := (fadeStep (1 / ((number 0 : ℝ) + 1)) gram (faded (scales 0) (units 0)))^[stop 0]
    (1, 1, 1) with factors_eq
  set product := (scales 0).1 * (scales 0).2.1 * (scales 0).2.2
  set scale := factors.1 * factors.2.1 * factors.2.2 with scale_eq
  have first : contribution features (trainedOnData features residual find 0) =
      ((scale * product : ℝ) : ℂ) • contribution features (units 0) := by
    have run : trainedOnData features residual find 0 =
        faded factors (faded (scales 0) (units 0)) :=
      (blind.scaled (scales 0)).iterate (1 / ((number 0 : ℝ) + 1)) (stop 0)
    rw [run, contribution_faded, contribution_faded, smul_smul, ← Complex.ofReal_mul]
  have later (j : Fin (width + 1)) (j_ne : j ≠ 0) (some : ℂ)
      (left : leftOnData features residual find j.castSucc =
        residual - some • contribution features (units 0)) :
      contribution features (trainedOnData features residual find j) = 0 := by
    have quiet := (isUnpulled_of_silent (silent j j_ne) (features := features)
      (residual := leftOnData features residual find j.castSucc) (by
        rw [left, gather_pullLeft_sub, labels j j_ne, own j j_ne, smul_zero, sub_zero])).scaled
          (scales j)
    refine contribution_silent ?_
    change ((dataDescend _ features _)^[stop j] (faded (scales j) (units j))).1 = 0
    rw [quiet.iterate, faded, faded, silent j j_ne, smul_zero, smul_zero]
  have before (j : Fin (width + 1)) : leftOnData features residual find j.succ =
      residual - ((scale * product : ℝ) : ℂ) • contribution features (units 0) := by
    induction j using Fin.induction with
    | zero =>
      rw [leftOnData_succ, first]
      rfl
    | succ j ih =>
      rw [leftOnData_succ, later j.succ (Fin.succ_ne_zero j) _ ih, sub_zero]
      exact ih
  refine ⟨scale, fun gentle => ?_, ?_⟩
  · obtain ⟨one, two, three⟩ := fade_mem gentle (stop 0)
    exact ⟨mul_pos (mul_pos one.1 two.1) three.1, (mul_le_mul ((mul_le_mul one.2 two.2 two.1.le
      zero_le_one).trans_eq (one_mul 1)) three.2 three.1.le zero_le_one).trans_eq (one_mul 1)⟩
  · rw [Fin.sum_univ_succ, first, sum_eq_zero fun j _ =>
      later j.succ (Fin.succ_ne_zero j) ((scale * product : ℝ) : ℂ) (before j.castSucc), add_zero]

/-- Labels that are `0`, and two units that read different second inputs. -/
example := exists_sum_blind (features := fun (_ _ : Fin 1) => 1) (width := 1) (gram := 1)
  (residual := fun _ (_ : Fin 2) (_ : Fin 1) => 0) (units := ![(1, ![1, 0], 1), (0, ![0, 1], 1)])
  ⟨zero_le_one, by funext channel; simp [gather, readThrough],
    by funext channel; simp [gather, pullLeft], by funext second; simp [pullRight],
    by funext answer; simp [pullAnswer]⟩
  (by simp [Fin.forall_fin_two]) (by simp [funext_iff, gather, pullLeft])
  (by simp [Fin.forall_fin_two, funext_iff, gather, pullLeft, contribution])
  (fun _ => (1, 2, 3)) (fun _ => 9) fun _ => 5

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
