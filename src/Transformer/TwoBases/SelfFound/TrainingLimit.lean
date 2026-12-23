module

public import Transformer.TwoBases.SelfFound.TrainingFactors
public import Transformer.TwoBases.SelfFound.TrainingRace

/-!
# The run of one unit ends with a single character

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on a table of `TrainingForm`.

`tendsto_alternate`: when one character stands ahead of all others at the start (`standing`), the
run converges, and the limit has this character alone. Its component keeps the direction that it
had at the start. The function of the answer has no say: the first round sets it anew.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

variable {start : ProductUnit A B A} {k : I}

omit [Fintype I] in
/-- Relative to the character ahead, every other component goes to `0`, and so does every other
amount. -/
lemma factors_tendsto (left_ne : part k *ᵥ start.1 ≠ 0) (right_ne : amount wave start.2.1 k ≠ 0)
    (ahead : ∀ i ≠ k, standing wave part start i < standing wave part start k) (i : I) :
    Tendsto (fun t =>
        (((factors wave part start t i).1 / (factors wave part start t k).1 : ℝ) : ℂ) •
          part i *ᵥ start.1)
        atTop (𝓝 (if i = k then part k *ᵥ start.1 else 0)) ∧
      Tendsto (fun t => (((factors wave part start t i).2 / (factors wave part start t k).2 : ℝ) :
        ℂ) * amount wave start.2.1 i) atTop (𝓝 (if i = k then amount wave start.2.1 k else 0)) := by
  have first_pos := size_pos left_ne
  have second_pos := norm_pos_iff.mpr right_ne
  have pos (t : ℕ) : 0 < (factors wave part start t k).1 ∧ 0 < (factors wave part start t k).2 :=
    growth_pos first_pos second_pos t
  obtain rfl | h := eq_or_ne i k
  · simp only [ite_true]
    constructor
    · refine tendsto_const_nhds.congr fun t => ?_
      rw [div_self (pos t).1.ne', Complex.ofReal_one, one_smul]
    · refine tendsto_const_nhds.congr fun t => ?_
      rw [div_self (pos t).2.ne', Complex.ofReal_one, one_mul]
  · rw [ite_eq_right h, ite_eq_right h]
    set p := size (part i *ᵥ start.1) with hp
    set q := ‖amount wave start.2.1 i‖ with hq
    have race := race_tendsto_zero
      (first := fun t => (factors wave part start t i).1 * p /
        ((factors wave part start t k).1 * size (part k *ᵥ start.1)))
      (second := fun t => (factors wave part start t i).2 * q /
        ((factors wave part start t k).2 * ‖amount wave start.2.1 k‖))
      (by simp only [factors, growth, one_mul]; exact div_nonneg (size_nonneg _) (size_nonneg _))
      (by simp only [factors, growth, one_mul]; exact div_nonneg (norm_nonneg _) (norm_nonneg _))
      (fun t => by simp only [factors, growth, ← hp, ← hq]; ring)
      (fun t => by simp only [factors, growth, ← hp, ← hq]; ring)
      (by
        simp only [factors, growth, one_mul]
        rw [Real.div_rpow (norm_nonneg _) (norm_nonneg _), div_mul_div_comm,
          div_lt_one (mul_pos first_pos (Real.rpow_pos_of_pos second_pos _))]
        exact ahead i h)
    constructor
    · by_cases zero : part i *ᵥ start.1 = 0
      · simp [zero]
      · have p_ne : p ≠ 0 := (size_pos zero).ne'
        have h : Tendsto (fun t => (factors wave part start t i).1 /
            (factors wave part start t k).1) atTop (𝓝 0) := by
          have h := race.1.mul_const (size (part k *ᵥ start.1) / p)
          rw [zero_mul] at h
          refine h.congr fun t => ?_
          have := (pos t).1.ne'
          field_simp
        simpa using ((Complex.continuous_ofReal.tendsto 0).comp h).smul_const (part i *ᵥ start.1)
    · by_cases zero : amount wave start.2.1 i = 0
      · simp [zero]
      · have q_ne : q ≠ 0 := norm_ne_zero_iff.mpr zero
        have h : Tendsto (fun t => (factors wave part start t i).2 /
            (factors wave part start t k).2) atTop (𝓝 0) := by
          have h := race.2.mul_const (‖amount wave start.2.1 k‖ / q)
          rw [zero_mul] at h
          refine h.congr fun t => ?_
          have := (pos t).2.ne'
          field_simp
        simpa using ((Complex.continuous_ofReal.tendsto 0).comp h).mul_const
          (amount wave start.2.1 i)

/-- **One character is left at the end.** When one character stands ahead of all others at the
start, the run converges, and its limit has the single wave of this character. No round on the way
meets a zero function, so the run is continuous in the table at every round. -/
theorem tendsto_alternate (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (gain_pos : 0 < gain) (left_ne : part k *ᵥ start.1 ≠ 0)
    (right_ne : amount wave start.2.1 k ≠ 0)
    (ahead : ∀ i ≠ k, standing wave part start i < standing wave part start k) :
    ∃ unit, SingleWave wave part k unit ∧ Tendsto
      (fun round => (alternate ((gain : ℂ) • formTable wave part))^[round] start) atTop
      (𝓝 unit) := by
  set a := fun i => part i *ᵥ start.1 with ha
  set g := amount wave start.2.1 with hg
  have pos (t : ℕ) : 0 < (factors wave part start t k).1 ∧ 0 < (factors wave part start t k).2 :=
    growth_pos (size_pos left_ne) (norm_pos_iff.mpr right_ne) t
  have race := factors_tendsto left_ne right_ne ahead
  have wave_ne : wave k ≠ 0 := fun h => by
    have := waves.inner k k
    simp only [h, ite_true] at this
    exact waves.mass_pos.ne' (by simpa using this.symm)
  have line_ne : g k • wave k ≠ 0 := smul_ne_zero right_ne wave_ne
  have out_ne : star (g k • a k) ≠ 0 := star_ne_zero.mpr (smul_ne_zero right_ne left_ne)
  refine ⟨(normalized (a k), normalized (g k • wave k), normalized (star (g k • a k))), ?_, ?_⟩
  · refine ⟨?_, normalized_ne_zero left_ne, ⟨((size (g k • wave k) : ℝ) : ℂ)⁻¹ * g k, ?_, ?_⟩,
      ⟨((size (star (g k • a k)) : ℝ) : ℂ)⁻¹ * star (g k) * (size (a k) : ℝ), ?_, ?_⟩⟩
    · rw [normalized, mulVec_smul, mulVec_mulVec, parts.mul_self]
    · exact mul_ne_zero (inv_ne_zero (Complex.ofReal_ne_zero.mpr (size_pos line_ne).ne')) right_ne
    · change normalized (g k • wave k) = _
      rw [normalized, smul_smul]
    · exact mul_ne_zero (mul_ne_zero (inv_ne_zero (Complex.ofReal_ne_zero.mpr
        (size_pos out_ne).ne')) (star_ne_zero.mpr right_ne))
        (Complex.ofReal_ne_zero.mpr (size_pos left_ne).ne')
    · have h : ((size (a k) : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (size_pos left_ne).ne'
      have out : star (normalized (a k)) = ((size (a k) : ℝ) : ℂ)⁻¹ • star (a k) := by
        rw [← normalized_star, normalized, size_star]
      change normalized (star (g k • a k)) = _ • star (normalized (a k))
      rw [out, normalized]
      generalize ((size (star (g k • a k)) : ℝ) : ℂ)⁻¹ = scale
      rw [star_smul, smul_smul, smul_smul, mul_assoc (scale * _), mul_inv_cancel₀ h, mul_one]
  · refine (tendsto_add_atTop_iff_nat 1).mp ?_
    have step (t : ℕ) := (iterate_alternate parts waves gain_pos left_ne right_ne t).1
    simp only at step
    simp only [step]
    have first : Tendsto (fun t => ∑ i, (((factors wave part start t i).1 /
        (factors wave part start t k).1 : ℝ) : ℂ) • a i) atTop (𝓝 (a k)) := by
      simpa using tendsto_finsetSum univ fun i _ => (race i).1
    have second : Tendsto (fun t => ∑ i, ((((factors wave part start t i).2 /
        (factors wave part start t k).2 : ℝ) : ℂ) * g i) • wave i) atTop (𝓝 (g k • wave k)) := by
      simpa using tendsto_finsetSum univ fun i _ => (race i).2.smul_const (wave i)
    have third : Tendsto (fun t => ∑ i, ((((factors wave part start t i).2 /
        (factors wave part start t k).2 : ℝ) : ℂ) * g i) • (((factors wave part start t i).1 /
        (factors wave part start t k).1 : ℝ) : ℂ) • a i) atTop (𝓝 (g k • a k)) := by
      simpa using tendsto_finsetSum univ fun i _ => (race i).2.smul (race i).1
    refine Tendsto.prodMk_nhds ?_ (Tendsto.prodMk_nhds ?_ ?_)
    · refine tendsto_normalized (fun t => (pos (t + 1)).1) (fun t => ?_)
        ((tendsto_add_atTop_iff_nat 1).mpr first) left_ne
      rw [smul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [smul_smul, ← Complex.ofReal_mul, mul_div_cancel₀ _ (pos (t + 1)).1.ne']
      rfl
    · refine tendsto_normalized (fun t => (pos (t + 1)).2) (fun t => ?_)
        ((tendsto_add_atTop_iff_nat 1).mpr second) line_ne
      rw [smul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [smul_smul, ← mul_assoc, ← Complex.ofReal_mul, mul_div_cancel₀ _ (pos (t + 1)).2.ne']
      rfl
    · refine tendsto_normalized (fun t => mul_pos (pos t).1 (pos t).2) (fun t => ?_) third.star
        out_ne
      have out (scale : ℝ) (function : A → ℂ) :
          (scale : ℂ) • star function = star ((scale : ℂ) • function) := by
        rw [star_smul, RCLike.star_def, Complex.conj_ofReal]
      rw [out]
      refine congrArg star ?_
      rw [smul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [smul_smul, smul_smul]
      congr 1
      have first_ne : ((factors wave part start t k).1 : ℂ) ≠ 0 :=
        Complex.ofReal_ne_zero.mpr (pos t).1.ne'
      have second_ne : ((factors wave part start t k).2 : ℂ) ≠ 0 :=
        Complex.ofReal_ne_zero.mpr (pos t).2.ne'
      push_cast
      field_simp
      rfl

/-- In the diagonal table the unit that starts at one place stays there. -/
example := tendsto_alternate isParts_diagonal isOrthogonal_diagonal one_pos
  (ahead_diagonal (0 : Fin 2)).1 (ahead_diagonal (0 : Fin 2)).2.1 (ahead_diagonal (0 : Fin 2)).2.2

end Transformer.TwoBases.SelfFound
