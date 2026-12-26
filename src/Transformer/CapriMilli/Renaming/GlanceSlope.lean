module

public import Mathlib.Analysis.Real.Pi.Bounds
public import Transformer.CapriMilli.Renaming.GlanceLogits

/-!
# Capri-Milli v3: what a larger gain does to the reading of the head

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the network, at any
shape. The theorems are not in the source.

`glance` is what the first head of `glanceWeights` reads at `c`. A larger gain brings more of the
mark when `c = 1` and exactly one of `a` and `b` is `1` (`exists_hasDerivAt_glance`). In all other
cases the scores are zero or all three marks are the same, and the gain does nothing
(`glance_quiet`, `glance_alike`). `GlanceTasks` has what follows for the tasks.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel HeadChannel Layer qkEps rowEps ssmaxRowLog)

variable {shape : Shape}

theorem squash_zero_value (epsilon width : ℝ) : squash epsilon width 0 = 0 := zero_div _

theorem squash_pos {epsilon width value : ℝ} (epsilon_pos : 0 < epsilon) (width_pos : 0 < width)
    (value_pos : 0 < value) : 0 < squash epsilon width value :=
  (squash_zero_value epsilon width).symm.trans_lt
    (squash_strictMono epsilon_pos width_pos value_pos)

/-- `squash` has a positive derivative everywhere. -/
theorem exists_hasDerivAt_squash {epsilon width : ℝ} (epsilon_pos : 0 < epsilon)
    (width_pos : 0 < width) (value : ℝ) :
    ∃ slope > 0, HasDerivAt (squash epsilon width) slope value := by
  have radicand_pos : 0 < epsilon + value ^ 2 / width := by positivity
  have root := ((((hasDerivAt_id value).fun_pow 2).div_const width).const_add epsilon).sqrt
    radicand_pos.ne'
  have root_pos := Real.sqrt_pos.2 radicand_pos
  set size := √(epsilon + value ^ 2 / width) with size_eq
  have square : size ^ 2 = epsilon + value ^ 2 / width := Real.sq_sqrt radicand_pos.le
  refine ⟨epsilon / size ^ 3, by positivity,
    ((hasDerivAt_id value).fun_div root root_pos.ne').congr_deriv ?_⟩
  simp only [id_eq, ← size_eq]
  rw [div_eq_div_iff (by positivity) (by positivity)]
  have rest : epsilon = size ^ 2 - value ^ 2 / width := by rw [square, add_sub_cancel_right]
  rw [rest]
  field_simp
  norm_num
  ring

theorem glanceSize_pos (shape : Shape) : 0 < glanceSize shape := by
  have width_pos : (0 : ℝ) < Fintype.card (Channel shape.toShape) :=
    Nat.cast_pos.2 (Fintype.card_pos_iff.2 ⟨markPlace shape⟩)
  exact squash_pos (by norm_num [rowEps]) width_pos one_pos

/-- The score of a key with the mark for a query with it is positive before the query. -/
theorem glanceScore_pos (shape : Shape) {earlier : ℕ} (before : earlier < 2) :
    0 < glanceScore shape (glanceSize shape) (glanceSize shape) 2 earlier := by
  have width_pos : (0 : ℝ) < Fintype.card (HeadChannel shape.toShape) :=
    Nat.cast_pos.2 (Fintype.card_pos_iff.2 ⟨(0, firstBand shape)⟩)
  have size_pos : 0 < squash qkEps (Fintype.card (HeadChannel shape.toShape)) (glanceSize shape) :=
    squash_pos (by norm_num [qkEps]) width_pos (glanceSize_pos shape)
  have log_pos : 0 < ssmaxRowLog 2 := one_pos.trans_le (Capri.one_le_ssmaxRowLog 2)
  have head_pos : (0 : ℝ) < shape.headWidth := by
    exact_mod_cast Nat.mul_pos two_pos shape.bands.pos
  have sine_pos : 0 < Real.sin ((2 : ℕ) - earlier) := by
    have below : (earlier : ℝ) < 2 := by exact_mod_cast before
    refine Real.sin_pos_of_pos_of_lt_pi (by push_cast; linarith) ?_
    have := Real.pi_gt_three
    have := Nat.cast_nonneg (α := ℝ) earlier
    push_cast
    linarith
  unfold glanceScore
  positivity

/-- When all scores are zero the gain does nothing. -/
theorem glance_quiet {marks : Fin 3 → ℝ}
    (quiet : ∀ key : Fin 3, glanceScore shape (marks 2) (marks key) 2 key = 0) (gain : ℝ) :
    glance shape gain marks = glance shape 1 marks := by
  change ∑ key, Real.exp (gain * glanceScore shape (marks 2) (marks key) 2 key) /
    (∑ other, Real.exp (gain * glanceScore shape (marks 2) (marks other) 2 other)) * marks key =
      ∑ key, Real.exp (1 * glanceScore shape (marks 2) (marks key) 2 key) /
        (∑ other, Real.exp (1 * glanceScore shape (marks 2) (marks other) 2 other)) * marks key
  simp only [quiet, mul_zero]

/-- When all marks are the same the gain does nothing. -/
theorem glance_alike {marks : Fin 3 → ℝ} (alike : ∀ key, marks key = marks 2) (gain : ℝ) :
    glance shape gain marks = marks 2 := by
  have total_pos : 0 < ∑ other, Real.exp (gain *
      glanceScore shape (marks 2) (marks other) 2 other.val) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨0, Finset.mem_univ _⟩
  unfold glance
  simp only [alike]
  rw [← Finset.sum_mul, ← Finset.sum_div]
  simp only [alike] at total_pos
  exact (congrArg (· * marks 2) (div_self total_pos.ne')).trans (one_mul _)

/-- A sum over three positions, two of which are named. -/
theorem sum_three {first second : Fin 3} (before : first < 2) (free : second < 2)
    (different : first ≠ second) (values : Fin 3 → ℝ) :
    ∑ key, values key = values first + values second + values 2 := by
  have cases : first = 0 ∧ second = 1 ∨ first = 1 ∧ second = 0 := by
    revert first second
    decide
  rw [Fin.sum_univ_three]
  rcases cases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · rfl
  · rw [add_comm (values 0)]

/-- **When `c` and one of `a` and `b` have the mark, a larger gain brings more of it.** -/
theorem exists_hasDerivAt_glance {marks : Fin 3 → ℝ} {marked other : Fin 3}
    (before : marked < 2) (free : other < 2) (different : marked ≠ other)
    (first : marks marked = glanceSize shape) (second : marks other = 0)
    (last : marks 2 = glanceSize shape) :
    ∃ slope > 0, HasDerivAt (fun gain => glance shape gain marks) slope 1 := by
  set power := glanceScore shape (glanceSize shape) (glanceSize shape) 2 marked
  have power_pos : 0 < power := glanceScore_pos shape before
  have size_pos := glanceSize_pos shape
  have formula (gain : ℝ) : glance shape gain marks =
      glanceSize shape * (1 - (Real.exp (gain * power) + 2)⁻¹) := by
    have own : glanceScore shape (glanceSize shape) (glanceSize shape) 2 2 = 0 := by
      simp [glanceScore]
    have silent : glanceScore shape (glanceSize shape) 0 2 other = 0 := by
      simp [glanceScore, squash_zero_value]
    have split := sum_three before free different
    change ∑ key, Real.exp (gain * glanceScore shape (marks 2) (marks key) 2 key) /
      (∑ other, Real.exp (gain * glanceScore shape (marks 2) (marks other) 2 other)) * marks key = _
    have total_pos : 0 < Real.exp (gain * power) + 2 := by positivity
    rw [split, split]
    simp only [first, second, last, silent, mul_zero, Real.exp_zero]
    rw [show ((2 : Fin 3) : ℕ) = 2 from rfl, own, mul_zero, Real.exp_zero]
    change Real.exp (gain * power) / (Real.exp (gain * power) + 1 + 1) * _ + 0 +
      1 / (Real.exp (gain * power) + 1 + 1) * _ = _
    rw [add_assoc (Real.exp (gain * power)), one_add_one_eq_two]
    field_simp
    ring
  rw [funext formula]
  have inner := ((((hasDerivAt_id (1 : ℝ)).mul_const power).exp.add_const 2).fun_inv
    (by positivity)).const_sub 1 |>.const_mul (glanceSize shape)
  refine ⟨_, ?_, inner⟩
  simp only [id_eq, one_mul]
  have := Real.exp_pos power
  have : 0 < Real.exp power * power := by positivity
  rw [neg_div, neg_neg]
  positivity

/-! The witnesses: the `ε` of the rows, `a` and `c` with the mark, all three with it, and none. -/

example := squash_pos (epsilon := rowEps) (width := 128) (by norm_num [rowEps]) (by norm_num)
  one_pos

example := glanceScore_pos trainedShape (earlier := 1) (by norm_num)

example := glance_alike (shape := trainedShape) (marks := fun _ => 5) (fun _ => rfl) 2

example := glance_quiet (shape := trainedShape) (marks := ![1, 1, 0])
  (fun key => by simp [glanceScore, squash_zero_value]) 2

example := sum_three (first := 1) (second := 0) (by decide) (by decide) (by decide) ![1, 2, 3]

example := exists_hasDerivAt_squash (epsilon := rowEps) (width := 128) (by norm_num [rowEps])
  (by norm_num) 1

example := exists_hasDerivAt_glance (shape := trainedShape) (marks := ![glanceSize _, 0,
  glanceSize _]) (marked := 0) (other := 1) (by decide) (by decide) (by decide) rfl rfl rfl

end Transformer.CapriMilli.Renaming
