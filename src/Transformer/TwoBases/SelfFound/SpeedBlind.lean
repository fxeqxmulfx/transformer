module

public import Transformer.TwoBases.SelfFound.SpeedUnit

/-!
# A unit that the labels do not pull only changes its sizes

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the steps `dataDescend` of `DescentData`.

`IsUnpulled`: what the residual holds for two of the three functions of the unit is zero, for each
choice of the two. So the gradient has only the part that makes the unit smaller. Such a
unit is called blind here.

`IsUnpulled.iterate`: then, at every rate and after every number of steps, each of the three
functions is a real multiple of what it was at the start, and `fadeStep` gives the three factors.
The unit never turns, however long it is trained. `SpeedBlindFade` says when the factors stay
positive, and what happens to the error.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
  {features : D → A → ℂ} {residual : D → B → C → ℂ} {gram rate : ℝ} {unit : ProductUnit A B C}

/-- **The residual does not pull the unit.** -/
structure IsUnpulled (features : D → A → ℂ) (residual : D → B → C → ℂ) (gram : ℝ)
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
noncomputable def faded (scales : ℝ × ℝ × ℝ) (unit : ProductUnit A B C) : ProductUnit A B C :=
  ((scales.1 : ℂ) • unit.1, (scales.2.1 : ℂ) • unit.2.1, (scales.2.2 : ℂ) • unit.2.2)

/-- What one step of descent does to the three scales of a blind unit. -/
noncomputable def fadeStep (rate gram : ℝ) (unit : ProductUnit A B C) (scales : ℝ × ℝ × ℝ) :
    ℝ × ℝ × ℝ :=
  (scales.1 * (1 - rate * (gram * ((scales.2.1 ^ 2 * roleSize unit 1) *
      (scales.2.2 ^ 2 * roleSize unit 2)))),
    scales.2.1 * (1 - rate * (gram * ((scales.1 ^ 2 * roleSize unit 0) *
      (scales.2.2 ^ 2 * roleSize unit 2)))),
    scales.2.2 * (1 - rate * (gram * ((scales.1 ^ 2 * roleSize unit 0) *
      (scales.2.1 ^ 2 * roleSize unit 1)))))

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

private lemma size_sq_eq_sum_conj {Z : Type*} [Fintype Z] (function : Z → ℂ) :
    ((size function ^ 2 : ℝ) : ℂ) = ∑ x, conj (function x) * function x :=
  (star_dotProduct_self function).symm

/-- What a blind unit reads on the data has `gram` times its squared size. -/
lemma IsUnpulled.size_read (blind : IsUnpulled features residual gram unit) :
    size (readThrough features unit.1) ^ 2 = gram * size unit.1 ^ 2 := by
  have h := sum_conj_mul_readThrough features (readThrough features unit.1) unit.1
  rw [← size_sq_eq_sum_conj, blind.own] at h
  refine Complex.ofReal_injective (h.trans ?_)
  rw [Complex.ofReal_mul, size_sq_eq_sum_conj, mul_sum]
  exact sum_congr rfl fun _ _ => by
    rw [Pi.smul_apply, smul_eq_mul, map_mul, Complex.conj_ofReal, mul_assoc]

/-- **A blind unit with scaled functions is blind.** -/
lemma IsUnpulled.scaled (blind : IsUnpulled features residual gram unit) (scales : ℝ × ℝ × ℝ) :
    IsUnpulled features residual gram (faded scales unit) where
  gram_nonneg := blind.gram_nonneg
  own := by
    change gather features (readThrough features ((scales.1 : ℂ) • unit.1)) = _
    rw [readThrough_scaled, gather_scaled, blind.own, smul_comm]
    rfl
  left := by
    have h : pullLeft residual ((scales.2.1 : ℂ) • unit.2.1) ((scales.2.2 : ℂ) • unit.2.2) =
        ((scales.2.1 * scales.2.2 : ℝ) : ℂ) • pullLeft residual unit.2.1 unit.2.2 := by
      funext datum
      simp only [pullLeft, Pi.smul_apply, smul_eq_mul, map_mul, Complex.conj_ofReal, mul_sum]
      refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
      push_cast
      ring
    exact (congrArg _ h).trans (by rw [gather_scaled, blind.left, smul_zero])
  right := by
    change pullRight residual (readThrough features ((scales.1 : ℂ) • unit.1)) _ = 0
    have h : pullRight residual ((scales.1 : ℂ) • readThrough features unit.1)
        ((scales.2.2 : ℂ) • unit.2.2) = ((scales.1 * scales.2.2 : ℝ) : ℂ) •
          pullRight residual (readThrough features unit.1) unit.2.2 := by
      funext second
      simp only [pullRight, Pi.smul_apply, smul_eq_mul, map_mul, Complex.conj_ofReal, mul_sum]
      refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
      push_cast
      ring
    rw [readThrough_scaled]
    exact h.trans (by rw [blind.right, smul_zero])
  out := by
    change pullAnswer residual (readThrough features ((scales.1 : ℂ) • unit.1)) _ = 0
    have h : pullAnswer residual ((scales.1 : ℂ) • readThrough features unit.1)
        ((scales.2.1 : ℂ) • unit.2.1) = ((scales.1 * scales.2.1 : ℝ) : ℂ) •
          pullAnswer residual (readThrough features unit.1) unit.2.1 := by
      funext answer
      simp only [pullAnswer, Pi.smul_apply, smul_eq_mul, map_mul, Complex.conj_ofReal, mul_sum]
      refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
      push_cast
      ring
    rw [readThrough_scaled]
    exact h.trans (by rw [blind.out, smul_zero])

omit [Fintype D] in
lemma roleSize_faded (scales : ℝ × ℝ × ℝ) (unit : ProductUnit A B C) :
    roleSize (faded scales unit) = ![scales.1 ^ 2 * roleSize unit 0,
      scales.2.1 ^ 2 * roleSize unit 1, scales.2.2 ^ 2 * roleSize unit 2] := by
  simp only [roleSize, faded, size_scaled, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val]

/-- **One step scales a blind unit** and does nothing else, at every rate. -/
lemma IsUnpulled.step (blind : IsUnpulled features residual gram unit) (rate : ℝ)
    (scales : ℝ × ℝ × ℝ) : dataDescend rate features residual (faded scales unit) =
      faded (fadeStep rate gram unit scales) unit := by
  have now := blind.scaled scales
  have sizes := roleSize_faded scales unit
  have one : size (faded scales unit).1 ^ 2 = _ := congrFun sizes 0
  have two : size (faded scales unit).2.1 ^ 2 = _ := congrFun sizes 1
  have three : size (faded scales unit).2.2 ^ 2 = _ := congrFun sizes 2
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at one two three
  simp only [dataDescend, dataGradient, unitGradient, gather_minus, gather_scaled, now.own,
    now.left, now.right, now.out, now.size_read, one, two, three, sub_zero]
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> funext place <;>
    simp only [faded, fadeStep, Prod.fst_sub, Prod.snd_sub, Prod.smul_fst, Prod.smul_snd,
      Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Complex.real_smul] <;> push_cast <;> ring

/-- **A blind unit never turns**, whatever the rate is: after every number of steps each function is
a real multiple of what it was at the start. -/
theorem IsUnpulled.iterate (blind : IsUnpulled features residual gram unit) (rate : ℝ) (step : ℕ) :
    (dataDescend rate features residual)^[step] unit =
      faded ((fadeStep rate gram unit)^[step] (1, 1, 1)) unit := by
  induction step with
  | zero => simp [faded]
  | succ step ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, blind.step]

/-- Labels that are `0` pull nothing. The rate `3` is far too large, and still nothing turns. -/
example := IsUnpulled.iterate (features := fun (_ _ : Fin 1) => 1)
  (residual := fun _ (_ _ : Fin 1) => 0) (unit := (1, 1, 1)) (gram := 1)
  ⟨zero_le_one, by funext channel; simp [gather, readThrough],
    by funext channel; simp [gather, pullLeft], by funext second; simp [pullRight],
    by funext answer; simp [pullAnswer]⟩ 3

end Transformer.TwoBases.SelfFound
