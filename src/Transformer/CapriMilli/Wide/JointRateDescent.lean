module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Tactic

/-!
# A much wider Capri-Milli at one learning rate: how far and how low a descent goes

Two facts on runs in which every step lowers an energy by half its rate times the square of the
slope or more. The rate may change from step to step. `elapsed rates k` is the time after `k`
steps, the sum of their rates; at one rate `r` it is `k r` (`elapsed_const`).

* The run stays close to its start: after `k` steps it is at most `√(2 t (E₀ - Eₖ))` away, for
  the time `t` of these steps (`norm_sub_sq_le_of_descent`). So in a short time no weight moves far,
  whatever the network is.
* If each step of the size `h` lowers the energy by `h c / (A + B t)` or more, at the time `t`, the
  energy falls below `0` in a time that `A`, `B`, `c` and the energy at the start bound
  (`exists_time_of_descent`): the sum of these steps grows like a logarithm.

Both are elementary and chosen here.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

/-- The time after `step` steps: the sum of their rates. -/
def elapsed (rates : ℕ → ℝ) (step : ℕ) : ℝ := ∑ past ∈ Finset.range step, rates past

@[simp]
theorem elapsed_zero (rates : ℕ → ℝ) : elapsed rates 0 = 0 := by simp [elapsed]

theorem elapsed_succ (rates : ℕ → ℝ) (step : ℕ) :
    elapsed rates (step + 1) = elapsed rates step + rates step := Finset.sum_range_succ _ _

/-- At one rate the time is the number of steps times the rate. -/
@[simp]
theorem elapsed_const (rate : ℝ) (step : ℕ) : elapsed (fun _ => rate) step = step * rate := by
  simp [elapsed]

theorem elapsed_mono {rates : ℕ → ℝ} (rates_nonneg : ∀ step, 0 ≤ rates step) :
    Monotone (elapsed rates) := monotone_nat_of_le_succ fun step => by
  rw [elapsed_succ]
  exact le_add_of_nonneg_right (rates_nonneg step)

theorem elapsed_nonneg {rates : ℕ → ℝ} (rates_nonneg : ∀ step, 0 ≤ rates step) (step : ℕ) :
    0 ≤ elapsed rates step := Finset.sum_nonneg fun past _ => rates_nonneg past

/-- **A descent stays close to its start.** -/
theorem norm_sub_sq_le_of_descent {place : Type*} [SeminormedAddCommGroup place] {run : ℕ → place}
    {energy slope rates : ℕ → ℝ} (rates_nonneg : ∀ step, 0 ≤ rates step) {last : ℕ}
    (moves : ∀ step < last, ‖run (step + 1) - run step‖ ≤ rates step * slope step)
    (lowers : ∀ step < last,
      energy (step + 1) + rates step / 2 * slope step ^ 2 ≤ energy step) :
    ∀ step ≤ last, energy step ≤ energy 0 ∧
      ‖run step - run 0‖ ^ 2 ≤ 2 * elapsed rates step * (energy 0 - energy step) := by
  intro step
  induction step with
  | zero => simp
  | succ step previous =>
    intro before
    obtain ⟨lower, near⟩ := previous (Nat.le_of_succ_le before)
    have move := moves step before
    have fall := lowers step before
    have rate_nonneg := rates_nonneg step
    have time_nonneg := elapsed_nonneg rates_nonneg step
    rw [elapsed_succ]
    set time := elapsed rates step
    set rate := rates step
    set drop := energy 0 - energy step with drop_eq
    set gain := rate / 2 * slope step ^ 2 with gain_eq
    have drop_nonneg : 0 ≤ drop := sub_nonneg.2 lower
    have gain_nonneg : 0 ≤ gain := by positivity
    refine ⟨by linarith, ?_⟩
    have triangle : ‖run (step + 1) - run 0‖ ≤ ‖run (step + 1) - run step‖ + ‖run step - run 0‖ :=
      norm_sub_le_norm_sub_add_norm_sub _ _ _
    set far := ‖run step - run 0‖
    set jump := ‖run (step + 1) - run step‖
    have far_nonneg : 0 ≤ far := norm_nonneg _
    have jump_nonneg : 0 ≤ jump := norm_nonneg _
    have jump_sq : jump ^ 2 ≤ 2 * rate * gain := by
      refine (pow_le_pow_left₀ jump_nonneg move 2).trans_eq ?_
      rw [gain_eq]
      ring
    have cross : far * jump ≤ time * gain + rate * drop := by
      refine le_of_sq_le_sq ?_ (by positivity)
      calc (far * jump) ^ 2 = far ^ 2 * jump ^ 2 := by ring
        _ ≤ (2 * time * drop) * (2 * rate * gain) := by gcongr
        _ = 4 * (time * gain) * (rate * drop) := by ring
        _ ≤ (time * gain + rate * drop) ^ 2 := by
          nlinarith [sq_nonneg (time * gain - rate * drop)]
    calc ‖run (step + 1) - run 0‖ ^ 2 ≤ (jump + far) ^ 2 := by gcongr
      _ = jump ^ 2 + 2 * (far * jump) + far ^ 2 := by ring
      _ ≤ 2 * rate * gain + 2 * (time * gain + rate * drop) + 2 * time * drop := by gcongr
      _ = 2 * (time + rate) * (drop + gain) := by ring
      _ ≤ _ := by
        have : drop + gain ≤ energy 0 - energy (step + 1) := by linarith
        gcongr

theorem energy_le_of_descends {energy : ℕ → ℝ} {last : ℕ}
    (falls : ∀ step < last, energy (step + 1) ≤ energy step) {first second : ℕ}
    (after : first ≤ second) (before : second ≤ last) : energy second ≤ energy first := by
  induction second, after using Nat.le_induction with
  | base => exact le_rfl
  | succ step _ previous => exact (falls step before).trans (previous (Nat.le_of_succ_le before))

/-- **The time of a descent with slowly shrinking steps.** -/
theorem exists_time_of_descent {offset growth speed level : ℝ} (offset_pos : 0 < offset)
    (growth_pos : 0 < growth) (speed_pos : 0 < speed) :
    ∃ time > (0 : ℝ), ∀ sizes : ℕ → ℝ, (∀ step, 0 < sizes step) → ∀ energy : ℕ → ℝ,
      energy 0 ≤ level → ∀ last : ℕ, time ≤ elapsed sizes last → (∀ step < last,
        energy (step + 1) + sizes step * speed / (offset + growth * elapsed sizes step) ≤
          energy step) →
      energy last < 0 := by
  set ratio := speed / growth with ratio_eq
  have ratio_pos : 0 < ratio := by positivity
  refine ⟨offset / growth * Real.exp (level / ratio + 1), by positivity,
    fun sizes sizes_pos energy start last long lowers => ?_⟩
  have total : ∀ step ≤ last,
      energy step + ratio * Real.log (offset + growth * elapsed sizes step) ≤
        energy 0 + ratio * Real.log offset := by
    intro step
    induction step with
    | zero => simp
    | succ step previous =>
      intro before
      have earlier := previous (Nat.le_of_succ_le before)
      have fall := lowers step before
      have size_pos := sizes_pos step
      have time_nonneg := elapsed_nonneg (fun past => (sizes_pos past).le) step
      set size := sizes step
      set width := offset + growth * elapsed sizes step with width_eq
      have width_pos : 0 < width := by positivity
      have next_eq : offset + growth * elapsed sizes (step + 1) =
          width * (1 + growth * size / width) := by
        rw [elapsed_succ]
        field_simp
        rw [width_eq]
        ring
      have factor_pos : 0 < 1 + growth * size / width := by positivity
      have small := Real.log_le_sub_one_of_pos factor_pos
      rw [next_eq, Real.log_mul width_pos.ne' factor_pos.ne']
      have scaled := mul_le_mul_of_nonneg_left small ratio_pos.le
      have same : ratio * (1 + growth * size / width - 1) = size * speed / width := by
        rw [ratio_eq]
        field_simp
        ring
      rw [same] at scaled
      linarith
  have whole := total last le_rfl
  have grown : offset * Real.exp (level / ratio + 1) ≤ offset + growth * elapsed sizes last := by
    have := mul_le_mul_of_nonneg_left long growth_pos.le
    have same : growth * (offset / growth * Real.exp (level / ratio + 1)) =
        offset * Real.exp (level / ratio + 1) := by field_simp
    linarith
  have logs := Real.log_le_log (by positivity) grown
  rw [Real.log_mul offset_pos.ne' (Real.exp_pos _).ne', Real.log_exp] at logs
  have scaled := mul_le_mul_of_nonneg_left logs ratio_pos.le
  have same : ratio * (Real.log offset + (level / ratio + 1)) =
      ratio * Real.log offset + level + ratio := by
    field_simp
    ring
  linarith

/-! The witnesses: the numbers `1 / 2 ^ k`, which gradient descent on `x² / 2` at the rate `1 / 2`
makes from `1`, and an energy that falls by `1` at each step. -/

example := elapsed_mono (rates := fun _ => 1) (fun _ => zero_le_one)

example := elapsed_nonneg (rates := fun _ => 1) (fun _ => zero_le_one) 3

example := norm_sub_sq_le_of_descent (run := fun step => (1 / 2 : ℝ) ^ step)
  (energy := fun step => ((1 / 2 : ℝ) ^ step) ^ 2 / 2) (slope := fun step => (1 / 2 : ℝ) ^ step)
  (rates := fun _ => 1 / 2) (last := 7) (fun _ => by norm_num)
  (fun step _ => by
    rw [pow_succ, Real.norm_eq_abs, abs_le]
    constructor <;> nlinarith [pow_pos (by norm_num : (0 : ℝ) < 1 / 2) step])
  (fun step _ => by
    have half : (1 / 2 : ℝ) ^ (step + 1) = (1 / 2) ^ step * (1 / 2) := pow_succ _ _
    simp only [half]
    nlinarith [sq_nonneg ((1 / 2 : ℝ) ^ step)])

example := energy_le_of_descends (energy := fun step => -(step : ℝ)) (last := 4)
  (fun step _ => by push_cast; linarith) (first := 1) (second := 3) (by norm_num) (by norm_num)

example := exists_time_of_descent (offset := 1) (growth := 1) (speed := 1) (level := 3) one_pos
  one_pos one_pos

end Transformer.CapriMilli.Wide
