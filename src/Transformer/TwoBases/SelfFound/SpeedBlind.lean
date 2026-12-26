module

public import Transformer.TwoBases.SelfFound.DescentLayer

/-!
# A unit that the labels do not pull only shrinks

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the steps `dataDescend` of `DescentData`.

`IsBlind`: what the residual holds for two of the three functions of the unit is zero, for each
choice of the two. So the gradient has only the part that makes the unit smaller.
`IsBlind.iterate`: then the unit stays blind, and after every number of steps each function is a
positive multiple of what it was at the start. The unit never turns, however long it is trained.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
  {features : D → A → ℂ} {residual : D → B → C → ℂ} {gram rate : ℝ} {unit : ProductUnit A B C}

/-- **The residual does not pull the unit.** -/
structure IsBlind (features : D → A → ℂ) (residual : D → B → C → ℂ) (gram : ℝ)
    (unit : ProductUnit A B C) : Prop where
  /-- The features scale the first function by a number that is not negative. -/
  gram_nonneg : 0 ≤ gram
  /-- They do not turn it. -/
  own : gather features (readThrough features unit.1) = (gram : ℂ) • unit.1
  /-- The first function is not pulled. -/
  left : gather features (pullLeft residual unit.2.1 unit.2.2) = 0
  /-- The second function is not pulled. -/
  right : pullRight residual (readThrough features unit.1) unit.2.2 = 0
  /-- The third function is not pulled. -/
  out : pullAnswer residual (readThrough features unit.1) unit.2.1 = 0

/-- The unit with its three functions scaled by three real numbers. -/
noncomputable def faded (one two three : ℝ) (unit : ProductUnit A B C) : ProductUnit A B C :=
  ((one : ℂ) • unit.1, (two : ℂ) • unit.2.1, (three : ℂ) • unit.2.2)

omit [Fintype D] [Fintype B] [Fintype C] in
lemma readThrough_scaled (scale : ℂ) (function : A → ℂ) :
    readThrough features (scale • function) = scale • readThrough features function := by
  funext datum
  simp only [readThrough, Pi.smul_apply, smul_eq_mul, mul_sum, mul_assoc]

omit [Fintype A] [Fintype B] [Fintype C] in
lemma gather_scaled (scale : ℂ) (values : D → ℂ) :
    gather features (scale • values) = scale • gather features values := by
  funext channel
  simp only [gather, Pi.smul_apply, smul_eq_mul, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

omit [Fintype A] [Fintype B] [Fintype C] in
lemma gather_minus (first second : D → ℂ) :
    gather features (first - second) = gather features first - gather features second := by
  funext channel
  simp only [gather, Pi.sub_apply, mul_sub, sum_sub_distrib]

private lemma size_scaled {Z : Type*} [Fintype Z] (scale : ℝ) (function : Z → ℂ) :
    size ((scale : ℂ) • function) ^ 2 = scale ^ 2 * size function ^ 2 := by
  rw [size_smul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]

/-- **One step makes a blind unit smaller** and does nothing else. -/
lemma IsBlind.step (blind : IsBlind features residual gram unit) (one two three : ℝ) :
    dataDescend rate features residual (faded one two three unit) =
      faded (one * (1 - rate * (gram * ((two ^ 2 * size unit.2.1 ^ 2) *
          (three ^ 2 * size unit.2.2 ^ 2)))))
        (two * (1 - rate * ((one ^ 2 * size (readThrough features unit.1) ^ 2) *
          (three ^ 2 * size unit.2.2 ^ 2))))
        (three * (1 - rate * ((one ^ 2 * size (readThrough features unit.1) ^ 2) *
          (two ^ 2 * size unit.2.1 ^ 2)))) unit := by
  have left : pullLeft residual ((two : ℂ) • unit.2.1) ((three : ℂ) • unit.2.2) =
      ((two * three : ℝ) : ℂ) • pullLeft residual unit.2.1 unit.2.2 := by
    funext datum
    simp only [pullLeft, Pi.smul_apply, smul_eq_mul, map_mul, Complex.conj_ofReal, mul_sum]
    refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
    push_cast
    ring
  have right : pullRight residual ((one : ℂ) • readThrough features unit.1)
      ((three : ℂ) • unit.2.2) = 0 := by
    have h : pullRight residual ((one : ℂ) • readThrough features unit.1)
        ((three : ℂ) • unit.2.2) = ((one * three : ℝ) : ℂ) •
          pullRight residual (readThrough features unit.1) unit.2.2 := by
      funext second
      simp only [pullRight, Pi.smul_apply, smul_eq_mul, map_mul, Complex.conj_ofReal, mul_sum]
      refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
      push_cast
      ring
    rw [h, blind.right, smul_zero]
  have out : pullAnswer residual ((one : ℂ) • readThrough features unit.1)
      ((two : ℂ) • unit.2.1) = 0 := by
    have h : pullAnswer residual ((one : ℂ) • readThrough features unit.1)
        ((two : ℂ) • unit.2.1) = ((one * two : ℝ) : ℂ) •
          pullAnswer residual (readThrough features unit.1) unit.2.1 := by
      funext answer
      simp only [pullAnswer, Pi.smul_apply, smul_eq_mul, map_mul, Complex.conj_ofReal, mul_sum]
      refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
      push_cast
      ring
    rw [h, blind.out, smul_zero]
  simp only [dataDescend, dataGradient, unitGradient, faded, readThrough_scaled, left, right, out,
    size_scaled, gather_minus, gather_scaled, blind.own, blind.left, smul_zero, sub_zero]
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> funext place <;>
    simp only [Prod.fst_sub, Prod.snd_sub, Prod.smul_fst, Prod.smul_snd, Pi.sub_apply,
      Pi.smul_apply, smul_eq_mul, Complex.real_smul] <;> push_cast <;> ring

/-- **A blind unit never turns.** At a small rate each function stays a positive multiple of what it
was at the start. -/
theorem IsBlind.iterate (blind : IsBlind features residual gram unit) (rate_nonneg : 0 ≤ rate)
    (small_left : rate * (gram * (size unit.2.1 ^ 2 * size unit.2.2 ^ 2)) < 1)
    (small_right : rate * (size (readThrough features unit.1) ^ 2 * size unit.2.2 ^ 2) < 1)
    (small_out : rate * (size (readThrough features unit.1) ^ 2 * size unit.2.1 ^ 2) < 1)
    (step : ℕ) : ∃ one two three : ℝ, (0 < one ∧ one ≤ 1) ∧ (0 < two ∧ two ≤ 1) ∧
      (0 < three ∧ three ≤ 1) ∧
        (dataDescend rate features residual)^[step] unit = faded one two three unit := by
  have shrinks {scale first second rest : ℝ} (scale_mem : 0 < scale ∧ scale ≤ 1)
      (first_mem : 0 < first ∧ first ≤ 1) (second_mem : 0 < second ∧ second ≤ 1)
      (rest_nonneg : 0 ≤ rest) (small : rate * rest < 1) :
      0 < scale * (1 - rate * (first ^ 2 * second ^ 2 * rest)) ∧
        scale * (1 - rate * (first ^ 2 * second ^ 2 * rest)) ≤ 1 := by
    have both : first ^ 2 * second ^ 2 ≤ 1 :=
      (mul_le_mul (pow_le_one₀ first_mem.1.le first_mem.2)
        (pow_le_one₀ second_mem.1.le second_mem.2) (sq_nonneg _) zero_le_one).trans_eq (one_mul 1)
    have positive := mul_nonneg rate_nonneg rest_nonneg
    have less := mul_le_mul_of_nonneg_right both positive
    have more : 0 ≤ first ^ 2 * second ^ 2 * (rate * rest) := by positivity
    have factor : rate * (first ^ 2 * second ^ 2 * rest) =
        first ^ 2 * second ^ 2 * (rate * rest) := by ring
    rw [factor]
    exact ⟨mul_pos scale_mem.1 (by linarith),
      (mul_le_mul scale_mem.2 (by linarith) (by linarith) zero_le_one).trans_eq (one_mul 1)⟩
  induction step with
  | zero =>
    exact ⟨1, 1, 1, ⟨one_pos, le_rfl⟩, ⟨one_pos, le_rfl⟩, ⟨one_pos, le_rfl⟩, by simp [faded]⟩
  | succ step ih =>
    obtain ⟨one, two, three, one_mem, two_mem, three_mem, now⟩ := ih
    refine ⟨_, _, _, ?_, ?_, ?_, by rw [Function.iterate_succ_apply', now, blind.step]⟩
    · convert shrinks one_mem two_mem three_mem (mul_nonneg blind.gram_nonneg
        (mul_nonneg (sq_nonneg (size unit.2.1)) (sq_nonneg (size unit.2.2)))) small_left using 5 <;>
        ring
    · convert shrinks two_mem one_mem three_mem (mul_nonneg
        (sq_nonneg (size (readThrough features unit.1))) (sq_nonneg (size unit.2.2))) small_right
          using 5 <;> ring
    · convert shrinks three_mem one_mem two_mem (mul_nonneg
        (sq_nonneg (size (readThrough features unit.1))) (sq_nonneg (size unit.2.1))) small_out
          using 5 <;> ring

/-- Labels that are `0` pull nothing. -/
example := IsBlind.iterate (features := fun (_ _ : Fin 1) => 1)
  (residual := fun _ (_ _ : Fin 1) => 0) (unit := (1, 1, 1)) (gram := 1) (rate := 1 / 2)
  ⟨zero_le_one, by funext channel; simp [gather, readThrough],
    by funext channel; simp [gather, pullLeft], by funext second; simp [pullRight],
    by funext answer; simp [pullAnswer]⟩
  (by norm_num) (by simp [size]; norm_num) (by simp [size, readThrough]; norm_num)
  (by simp [size, readThrough]; norm_num)

end Transformer.TwoBases.SelfFound
