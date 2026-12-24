module

public import Transformer.TwoBases.SelfFound.TrainingBest
public import Transformer.TwoBases.SelfFound.TrainingContinuity

/-!
# The end of a run is a best unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on the tables of `TrainingTables`. The training is meant to
find a unit with the largest correlation with the residual among the units of size at most `1`.

* `correlation_le_of_form`: no unit of size at most `1` has a correlation above `gain * √mass`.
* `limit_is_best`: the unit that a run ends in reaches this bound, so no unit is better.

With `TrainingReady` this holds for almost every start: the run does not stop at a unit that only
the three single updates cannot improve.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate

private lemma tendsto_next {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    {step : X → Y → Y} {point : X} {limit : Y} {run : ℕ → Y}
    (continuous : ContinuousAt (fun input : X × Y => step input.1 input.2) (point, limit))
    (tends : Tendsto run atTop (𝓝 limit)) :
    Tendsto (fun round => step point (run round)) atTop (𝓝 (step point limit)) :=
  continuous.tendsto.comp (tendsto_const_nhds.prodMk_nhds tends)

section Form

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

omit [Fintype B] in
/-- Orthogonal parts of a function: the squared sizes add up. -/
lemma size_sum_part (parts : IsParts part) (scale : I → ℂ) (function : A → ℂ) :
    size (∑ i, scale i • part i *ᵥ function) ^ 2 =
      ∑ i, ‖scale i‖ ^ 2 * size (part i *ᵥ function) ^ 2 := by
  have cross (i j : I) : star (scale i • part i *ᵥ function) ⬝ᵥ (scale j • part j *ᵥ function) =
      if i = j then ((‖scale i‖ ^ 2 * size (part i *ᵥ function) ^ 2 : ℝ) : ℂ) else 0 := by
    split_ifs with h
    · subst h
      rw [star_dotProduct_self, size_smul, mul_pow]
    · rw [star_smul, smul_dotProduct, dotProduct_smul, star_mulVec, parts.adjoint,
        dotProduct_mulVec, vecMul_vecMul, parts.product, ite_eq_right h]
      simp
  have h := star_dotProduct_self (∑ i, scale i • part i *ᵥ function)
  rw [star_sum, sum_dotProduct] at h
  simp only [dotProduct_sum, cross, sum_ite_eq, mem_univ, ite_true] at h
  exact_mod_cast h.symm

omit [Fintype B] in
/-- Bessel's inequality for the parts. -/
lemma sum_size_part_le (parts : IsParts part) (function : A → ℂ) :
    ∑ i, size (part i *ᵥ function) ^ 2 ≤ size function ^ 2 := by
  have total := size_sum_part parts (fun _ => 1) function
  simp only [norm_one, one_pow, one_mul, one_smul] at total
  have pairing : (∑ x, conj (function x) * (∑ i, part i *ᵥ function) x).re =
      ∑ i, size (part i *ᵥ function) ^ 2 := by
    change (star function ⬝ᵥ ∑ i, part i *ᵥ function).re = _
    rw [dotProduct_sum, ← Complex.ofReal_re (∑ i, _), Complex.ofReal_sum]
    exact congrArg _ (sum_congr rfl fun i _ => by
      rw [star_dotProduct_part parts, star_dotProduct_self])
  have bound := (Complex.re_le_norm _).trans (norm_pairing_le function (∑ i, part i *ᵥ function))
  rw [pairing, ← total] at bound
  rw [← total]
  nlinarith [size_nonneg function, size_nonneg (∑ i, part i *ᵥ function)]

omit [Fintype A] [Fintype I] in
lemma size_wave (waves : IsOrthogonal wave mass) (i : I) : size (wave i) = √mass := by
  have h := waves.inner i i
  rw [ite_eq_left rfl] at h
  have h' : ((size (wave i) ^ 2 : ℝ) : ℂ) = mass := (star_dotProduct_self _).symm.trans h
  rw [← Real.sqrt_sq (size_nonneg (wave i)), Complex.ofReal_inj.mp h']

/-- **No unit of size at most `1` has a correlation above `gain * √mass`.** -/
theorem correlation_le_of_form (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (gain_pos : 0 < gain) {unit : ProductUnit A B A} (left_le : size unit.1 ≤ 1)
    (right_le : size unit.2.1 ≤ 1) (out_le : size unit.2.2 ≤ 1) :
    correlation ((gain : ℂ) • formTable wave part) unit ≤ gain * √mass := by
  obtain ⟨left, right, out⟩ := unit
  rw [correlation_eq_left]
  refine (Complex.re_le_norm _).trans ((norm_pairing_le _ _).trans
    ((mul_le_of_le_one_right (size_nonneg _) left_le).trans ?_))
  rw [pullLeft_form, size_smul, Complex.norm_real, Real.norm_of_nonneg gain_pos.le]
  refine mul_le_mul_of_nonneg_left (Real.le_sqrt_of_sq_le ?_) gain_pos.le
  rw [size_sum_part parts]
  have amount_le (i : I) : ‖conj (amount wave right i)‖ ^ 2 ≤ mass := by
    rw [RCLike.norm_conj, ← Real.sq_sqrt waves.mass_pos.le]
    refine pow_le_pow_left₀ (norm_nonneg _) ((norm_pairing_le _ _).trans ?_) 2
    rw [size_wave waves]
    exact mul_le_of_le_one_right (Real.sqrt_nonneg _) right_le
  calc _ ≤ ∑ i, mass * size (part i *ᵥ star out) ^ 2 :=
        sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (amount_le i) (sq_nonneg _)
    _ ≤ mass * size (star out) ^ 2 := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left (sum_size_part_le parts _) waves.mass_pos.le
    _ ≤ mass := by
        rw [size_star]
        exact mul_le_of_le_one_right waves.mass_pos.le (pow_le_one₀ (size_nonneg _) out_le)

example := correlation_le_of_form isParts_diagonal (isOrthogonal_diagonal (J := Fin 2)) one_pos
  (unit := (0, 0, 0)) (by simp [size]) (by simp [size]) (by simp [size])

/-- **The end of a run is a best unit**: its correlation with the table is `gain * √mass`, and no
unit of size at most `1` has more. -/
theorem limit_is_best (parts : IsParts part) (waves : IsOrthogonal wave mass) (gain_pos : 0 < gain)
    {start unit : ProductUnit A B A} {leader : I} (single : SingleWave wave part leader unit)
    (tends : Tendsto (alternation ((gain : ℂ) • formTable wave part) start) atTop (𝓝 unit)) :
    correlation ((gain : ℂ) • formTable wave part) unit = gain * √mass ∧
      ∀ other : ProductUnit A B A, size other.1 ≤ 1 → size other.2.1 ≤ 1 → size other.2.2 ≤ 1 →
        correlation ((gain : ℂ) • formTable wave part) other ≤
          correlation ((gain : ℂ) • formTable wave part) unit := by
  set table := (gain : ℂ) • formTable wave part with htable
  obtain ⟨scale, scale_ne, right_eq⟩ := single.right
  have mass_ne : (mass : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr waves.mass_pos.ne'
  have amounts (i : I) : amount wave unit.2.1 i = if i = leader then scale * mass else 0 := by
    rw [right_eq, amount_smul_wave waves]
  have after : (alternate table unit).1 ≠ 0 ∧
      (alternate table unit).2.1 ≠ 0 ∧ (alternate table unit).2.2 ≠ 0 := by
    obtain ⟨step, first, second, third⟩ := iterate_alternate parts waves gain_pos
      (start := unit) (leader := leader) (by rw [single.within]; exact single.nonzero)
      (by rw [amounts, ite_eq_left rfl]; exact mul_ne_zero scale_ne mass_ne) 0
    simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, zero_add] at step
    rw [step]
    exact ⟨normalized_ne_zero first,
      normalized_ne_zero second, normalized_ne_zero third⟩
  have fixed : alternate table unit = unit := by
    have next : Tendsto (fun round => alternate table (alternation table start round)) atTop
        (𝓝 (alternate table unit)) :=
      tendsto_next (continuousAt_alternate after.1 after.2.1 after.2.2) tends
    refine tendsto_nhds_unique (next.congr fun round => ?_)
      ((tendsto_add_atTop_iff_nat 1).mpr tends)
    exact (Function.iterate_succ_apply' _ _ _).symm
  have left_size : size unit.1 = 1 := by
    rw [← fixed]; exact size_normalized (ne_zero_of_normalized after.1)
  have right_size : ‖scale‖ * √mass = 1 := by
    rw [← size_wave waves leader, ← size_smul, ← right_eq, ← fixed]
    exact size_normalized (ne_zero_of_normalized after.2.1)
  have value : correlation table unit = gain * √mass := by
    have out_eq : unit.2.2 = normalized (pullAnswer table unit.1 unit.2.1) :=
      (congrArg (fun other => other.2.2) fixed).symm
    have h : correlation table unit = size (pullAnswer table unit.1 unit.2.1) := by
      rw [← pairing_normalized, ← out_eq]
      exact correlation_eq_answer table unit.1 unit.2.1 unit.2.2
    rw [h, htable, pullAnswer_form parts]
    simp only [amounts, ite_smul, zero_smul, sum_ite_eq', mem_univ, ite_true, single.within]
    rw [size_smul, size_star, size_smul, left_size, norm_mul, Complex.norm_real,
      Complex.norm_real, Real.norm_of_nonneg gain_pos.le, Real.norm_of_nonneg waves.mass_pos.le,
      mul_one]
    nth_rewrite 1 [← Real.mul_self_sqrt waves.mass_pos.le]
    rw [← mul_assoc ‖scale‖, right_size, one_mul]
  exact ⟨value, fun other left_le right_le out_le => value ▸
    correlation_le_of_form parts waves gain_pos left_le right_le out_le⟩

/-- The run of a ready start on the diagonal table ends in a best unit. -/
example : ∃ unit, correlation
    (((1 : ℝ) : ℂ) • formTable (diagonalWave (I := Fin 2)) diagonalPart) unit = 1 * √1 :=
  have ⟨_, unit, single, tends⟩ := (ready_diagonal (0 : Fin 2)).settles isParts_diagonal
    isOrthogonal_diagonal one_pos
  ⟨unit, (limit_is_best isParts_diagonal isOrthogonal_diagonal one_pos single tends).1⟩

end Form

end Transformer.TwoBases.SelfFound
