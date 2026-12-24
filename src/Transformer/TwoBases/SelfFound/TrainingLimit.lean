module

public import Transformer.TwoBases.SelfFound.TrainingFactors
public import Transformer.TwoBases.SelfFound.TrainingRace

/-!
# The run of one unit ends with a single character

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on a table of `TrainingForm`.

`tendsto_alternate`: when one character, the `leader`, stands ahead of all others at the start
(`standing`), the run converges, and the limit has this character alone. Its component keeps the
direction that it had at the start. The function of the answer has no say: the first round sets it
anew.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

/-- The two factors of a character after a number of rounds, relative to those of the leader. -/
noncomputable def relativeFactors (wave : I → B → ℂ) (part : I → Matrix A A ℂ)
    (start : ProductUnit A B A) (leader : I) (time : ℕ) (i : I) : ℝ × ℝ :=
  ((factors wave part start time i).1 / (factors wave part start time leader).1,
    (factors wave part start time i).2 / (factors wave part start time leader).2)

variable {start : ProductUnit A B A} {leader : I}

omit [Fintype I] in
/-- Relative to the leader, every other component goes to `0`, and so does every other amount. -/
lemma factors_tendsto (left_ne : part leader *ᵥ start.1 ≠ 0)
    (right_ne : amount wave start.2.1 leader ≠ 0)
    (ahead : ∀ i ≠ leader, standing wave part start i < standing wave part start leader) (i : I) :
    Tendsto (fun time => ((relativeFactors wave part start leader time i).1 : ℂ) •
        part i *ᵥ start.1)
        atTop (𝓝 (if i = leader then part leader *ᵥ start.1 else 0)) ∧
      Tendsto (fun time => ((relativeFactors wave part start leader time i).2 : ℂ) *
        amount wave start.2.1 i)
        atTop (𝓝 (if i = leader then amount wave start.2.1 leader else 0)) := by
  have first_pos := size_pos left_ne
  have second_pos := norm_pos_iff.mpr right_ne
  have pos := factors_pos left_ne right_ne
  simp only [relativeFactors]
  obtain rfl | h := eq_or_ne i leader
  · simp only [ite_true]
    constructor
    · refine tendsto_const_nhds.congr fun time => ?_
      rw [div_self (pos time).1.ne', Complex.ofReal_one, one_smul]
    · refine tendsto_const_nhds.congr fun time => ?_
      rw [div_self (pos time).2.ne', Complex.ofReal_one, one_mul]
  · rw [ite_eq_right h, ite_eq_right h]
    set component := size (part i *ᵥ start.1) with component_eq
    set share := ‖amount wave start.2.1 i‖ with share_eq
    have race := race_tendsto_zero
      (first := fun time => (factors wave part start time i).1 * component /
        ((factors wave part start time leader).1 * size (part leader *ᵥ start.1)))
      (second := fun time => (factors wave part start time i).2 * share /
        ((factors wave part start time leader).2 * ‖amount wave start.2.1 leader‖))
      (by simp only [factors, growth, one_mul]; exact div_nonneg (size_nonneg _) (size_nonneg _))
      (by simp only [factors, growth, one_mul]; exact div_nonneg (norm_nonneg _) (norm_nonneg _))
      (fun time => by simp only [factors, growth, ← component_eq, ← share_eq]; ring)
      (fun time => by simp only [factors, growth, ← component_eq, ← share_eq]; ring)
      (by
        simp only [factors, growth, one_mul]
        rw [Real.div_rpow (norm_nonneg _) (norm_nonneg _), div_mul_div_comm,
          div_lt_one (mul_pos first_pos (Real.rpow_pos_of_pos second_pos _))]
        exact ahead i h)
    constructor
    · by_cases zero : part i *ᵥ start.1 = 0
      · simp [zero]
      · have component_ne : component ≠ 0 := (size_pos zero).ne'
        have h : Tendsto (fun time => (factors wave part start time i).1 /
            (factors wave part start time leader).1) atTop (𝓝 0) := by
          have h := race.1.mul_const (size (part leader *ᵥ start.1) / component)
          rw [zero_mul] at h
          refine h.congr fun time => ?_
          have := (pos time).1.ne'
          field_simp
        simpa using ((Complex.continuous_ofReal.tendsto 0).comp h).smul_const (part i *ᵥ start.1)
    · by_cases zero : amount wave start.2.1 i = 0
      · simp [zero]
      · have share_ne : share ≠ 0 := norm_ne_zero_iff.mpr zero
        have h : Tendsto (fun time => (factors wave part start time i).2 /
            (factors wave part start time leader).2) atTop (𝓝 0) := by
          have h := race.2.mul_const (‖amount wave start.2.1 leader‖ / share)
          rw [zero_mul] at h
          refine h.congr fun time => ?_
          have := (pos time).2.ne'
          field_simp
        simpa using ((Complex.continuous_ofReal.tendsto 0).comp h).mul_const
          (amount wave start.2.1 i)

omit [Fintype I] in
/-- The unit in which the run ends has the wave of the leader alone. -/
lemma singleWave_leader (waves : IsOrthogonal wave mass)
    {direction : A → ℂ} (within : part leader *ᵥ direction = direction)
    (direction_ne : direction ≠ 0) {share : ℂ} (share_ne : share ≠ 0) :
    SingleWave wave part leader (normalized direction, normalized (share • wave leader),
      normalized (star (share • direction))) := by
  have line_ne : share • wave leader ≠ 0 := smul_ne_zero share_ne (waves.ne_zero leader)
  have out_ne : star (share • direction) ≠ 0 :=
    star_ne_zero.mpr (smul_ne_zero share_ne direction_ne)
  have size_ne : ((size direction : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (size_pos direction_ne).ne'
  refine ⟨by rw [normalized, mulVec_smul, within], normalized_ne_zero direction_ne,
    ⟨((size (share • wave leader) : ℝ) : ℂ)⁻¹ * share, ?_, ?_⟩,
    ⟨((size (star (share • direction)) : ℝ) : ℂ)⁻¹ * star share * (size direction : ℝ), ?_, ?_⟩⟩
  · exact mul_ne_zero (inv_ne_zero (Complex.ofReal_ne_zero.mpr (size_pos line_ne).ne')) share_ne
  · change normalized (share • wave leader) = _
    rw [normalized, smul_smul]
  · exact mul_ne_zero (mul_ne_zero (inv_ne_zero (Complex.ofReal_ne_zero.mpr
      (size_pos out_ne).ne')) (star_ne_zero.mpr share_ne)) size_ne
  · have out : star (normalized direction) = ((size direction : ℝ) : ℂ)⁻¹ • star direction := by
      rw [← normalized_star, normalized, size_star]
    change normalized (star (share • direction)) = _ • star (normalized direction)
    rw [out, normalized]
    generalize ((size (star (share • direction)) : ℝ) : ℂ)⁻¹ = scale
    rw [star_smul, smul_smul, smul_smul, mul_assoc (scale * _), mul_inv_cancel₀ size_ne, mul_one]

/-- **One character is left at the end.** When one character stands ahead of all others at the
start, the run converges, and its limit has the single wave of this character. No round on the way
meets a zero function, so the run is continuous in the table at every round. -/
theorem tendsto_alternate (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (gain_pos : 0 < gain) (left_ne : part leader *ᵥ start.1 ≠ 0)
    (right_ne : amount wave start.2.1 leader ≠ 0)
    (ahead : ∀ i ≠ leader, standing wave part start i < standing wave part start leader) :
    ∃ unit, SingleWave wave part leader unit ∧ Tendsto
      (fun round => (alternate ((gain : ℂ) • formTable wave part))^[round] start) atTop
      (𝓝 unit) := by
  set directions := fun i => part i *ᵥ start.1 with directions_eq
  set amounts := amount wave start.2.1 with amounts_eq
  let relative := relativeFactors wave part start leader
  have pos := factors_pos left_ne right_ne
  have race := factors_tendsto left_ne right_ne ahead
  refine ⟨_, singleWave_leader waves (direction := directions leader)
    (by rw [directions_eq, mulVec_mulVec, parts.mul_self]) left_ne right_ne, ?_⟩
  refine (tendsto_add_atTop_iff_nat 1).mp ?_
  have step (time : ℕ) := (iterate_alternate parts waves gain_pos left_ne right_ne time).1
  simp only at step
  simp only [step]
  have first : Tendsto (fun time => ∑ i, ((relative time i).1 : ℂ) • directions i) atTop
      (𝓝 (directions leader)) := by
    simpa using tendsto_finsetSum univ fun i _ => (race i).1
  have second : Tendsto (fun time => ∑ i, (((relative time i).2 : ℂ) * amounts i) • wave i) atTop
      (𝓝 (amounts leader • wave leader)) := by
    simpa using tendsto_finsetSum univ fun i _ => (race i).2.smul_const (wave i)
  have third : Tendsto (fun time => ∑ i, (((relative time i).2 : ℂ) * amounts i) •
      ((relative time i).1 : ℂ) • directions i) atTop
      (𝓝 (amounts leader • directions leader)) := by
    simpa using tendsto_finsetSum univ fun i _ => (race i).2.smul (race i).1
  simp only [relative, relativeFactors] at first second third
  refine Tendsto.prodMk_nhds ?_ (Tendsto.prodMk_nhds ?_ ?_)
  · refine tendsto_normalized (fun time => (pos (time + 1)).1) (fun time => ?_)
      ((tendsto_add_atTop_iff_nat 1).mpr first) left_ne
    rw [smul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [smul_smul, ← Complex.ofReal_mul, mul_div_cancel₀ _ (pos (time + 1)).1.ne']
    rfl
  · refine tendsto_normalized (fun time => (pos (time + 1)).2) (fun time => ?_)
      ((tendsto_add_atTop_iff_nat 1).mpr second) (smul_ne_zero right_ne (waves.ne_zero leader))
    rw [smul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [smul_smul, ← mul_assoc, ← Complex.ofReal_mul, mul_div_cancel₀ _ (pos (time + 1)).2.ne']
    rfl
  · refine tendsto_normalized (fun time => mul_pos (pos time).1 (pos time).2) (fun time => ?_)
      third.star (star_ne_zero.mpr (smul_ne_zero right_ne left_ne))
    have out (scale : ℝ) (function : A → ℂ) :
        (scale : ℂ) • star function = star ((scale : ℂ) • function) := by
      rw [star_smul, RCLike.star_def, Complex.conj_ofReal]
    rw [out, smul_sum]
    refine congrArg star (sum_congr rfl fun i _ => ?_)
    rw [smul_smul, smul_smul]
    congr 1
    have first_ne := Complex.ofReal_ne_zero.mpr (pos time).1.ne'
    have second_ne := Complex.ofReal_ne_zero.mpr (pos time).2.ne'
    push_cast
    field_simp
    rfl

/-- In the diagonal table the unit that starts at one place stays there. -/
example := tendsto_alternate isParts_diagonal isOrthogonal_diagonal one_pos
  (ahead_diagonal (0 : Fin 2)).1 (ahead_diagonal (0 : Fin 2)).2.1 (ahead_diagonal (0 : Fin 2)).2.2

end Transformer.TwoBases.SelfFound
