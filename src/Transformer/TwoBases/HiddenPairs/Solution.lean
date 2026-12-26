module

public import Transformer.TwoBases.HiddenPairs.Potentials

/-!
# The numbers of the lines when fewer than a fifth of each line is hidden

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. Let every row, every
column and every answer have fewer than `|G| / 5` hidden pairs. The equations of `Potentials`, "the
seen pairs of a line get back what its hidden ones lose", then have a solution (`exists_solution`).
Its numbers are not negative, and with at most `h` hidden pairs on a line they are at most
`h / (|G| - 3 h)` (`solution_bounds`). They have the same mean in all three directions (`mean_eq`).
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}

/-- **The system has a solution** when fewer than a fifth of each line is hidden. -/
lemma exists_solution
    (few : ∀ direction line, 5 * #(hiddenOn seen direction line) < Fintype.card G) :
    ∃ potential, ∀ direction line, system seen potential direction line =
      #(hiddenOn seen direction line) := by
  have injective : Function.Injective (systemMap seen) := by
    refine (injective_iff_map_eq_zero _).mpr fun potential zero => ?_
    obtain ⟨⟨top, line⟩, largest⟩ :=
      Finite.exists_max fun index : Fin 3 × G => |potential index.1 index.2|
    set high := |potential top line| with high_eq
    have near := system_near seen (low := -high) (high := high)
      (fun i l => (abs_le.mp (largest (i, l))).1) (fun i l => (abs_le.mp (largest (i, l))).2) top line
    have value : system seen potential top line = 0 := congrFun (congrFun zero top) line
    have count : (5 : ℝ) * #(hiddenOn seen top line) < Fintype.card G := by
      exact_mod_cast few top line
    rw [value, zero_sub, abs_neg, abs_mul, ← high_eq,
      abs_of_nonneg (by linarith [Nat.cast_nonneg (α := ℝ) #(hiddenOn seen top line)])] at near
    have high_nonneg : 0 ≤ high := abs_nonneg _
    have none : high = 0 := by nlinarith
    funext direction l
    exact abs_nonpos_iff.mp ((largest (direction, l)).trans_eq none)
  obtain ⟨potential, solves⟩ := LinearMap.injective_iff_surjective.mp injective
    fun direction line => (#(hiddenOn seen direction line) : ℝ)
  exact ⟨potential, fun direction line => congrFun (congrFun solves direction) line⟩

/-- The arithmetic of the bounds: `first` hidden pairs on the line of the largest number, `second` on
that of the least, at most `most` on each. -/
lemma bounds_of_near {count most first second high low : ℝ} (first_nonneg : 0 ≤ first)
    (second_nonneg : 0 ≤ second) (first_le : first ≤ most) (second_le : second ≤ most)
    (small : 5 * most < count) (order : low ≤ high)
    (at_top : (count - first) * high ≤ first + 2 * first * (high - low))
    (at_bottom : second - 2 * second * (high - low) ≤ (count - second) * low) :
    0 ≤ low ∧ (count - 3 * most) * high ≤ most := by
  have apart : 2 * (high - low) ≤ 1 := by
    by_contra! far
    have top : (count - most) * high ≤ most * (1 + 2 * (high - low)) := by
      by_cases sign : 0 ≤ high
      · nlinarith
      · nlinarith
    have bottom : -(most * (2 * (high - low) - 1)) ≤ (count - most) * low := by
      by_cases sign : 0 ≤ low
      · nlinarith
      · nlinarith
    nlinarith
  have low_nonneg : 0 ≤ low := by
    refine nonneg_of_mul_nonneg_right ?_ (show 0 < count - second by linarith)
    nlinarith
  refine ⟨low_nonneg, ?_⟩
  have high_nonneg := low_nonneg.trans order
  nlinarith [mul_nonneg first_nonneg low_nonneg, mul_nonneg high_nonneg (sub_nonneg.mpr first_le)]

variable {potential : Fin 3 → G → ℝ}

/-- **The solution is not negative and at most `h / (|G| - 3 h)`**, with at most `h` hidden pairs on
each line. -/
lemma solution_bounds {most : ℕ} (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most)
    (small : 5 * most < Fintype.card G)
    (solves : ∀ direction line, system seen potential direction line =
      #(hiddenOn seen direction line)) (direction : Fin 3) (line : G) :
    0 ≤ potential direction line ∧
      (Fintype.card G - 3 * most) * potential direction line ≤ most := by
  have : Nonempty (Fin 3 × G) := ⟨(0, line)⟩
  obtain ⟨⟨top, top_line⟩, largest⟩ :=
    Finite.exists_max fun index : Fin 3 × G => potential index.1 index.2
  obtain ⟨⟨bottom, bottom_line⟩, least⟩ :=
    Finite.exists_min fun index : Fin 3 × G => potential index.1 index.2
  dsimp only at largest least
  have near := system_near seen (fun i l => least (i, l)) fun i l => largest (i, l)
  have at_top := (abs_le.mp (near top top_line)).1
  have at_bottom := (abs_le.mp (near bottom bottom_line)).2
  rw [solves] at at_top at_bottom
  have small_real : (5 : ℝ) * most < Fintype.card G := by exact_mod_cast small
  obtain ⟨low_nonneg, high_le⟩ := bounds_of_near (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    (Nat.cast_le.mpr (few top top_line)) (Nat.cast_le.mpr (few bottom bottom_line)) small_real
    (least (top, top_line)) (by linarith) (by linarith)
  refine ⟨low_nonneg.trans (least (direction, line)), le_trans ?_ high_le⟩
  refine mul_le_mul_of_nonneg_left (largest (direction, line)) ?_
  linarith [Nat.cast_nonneg (α := ℝ) most]

/-- What the three directions give a pair, less their means. -/
noncomputable def together (potential : Fin 3 → G → ℝ) (pair : G × G) : ℝ :=
  ∑ direction, (potential direction (place direction pair) - mean potential direction)

omit [DecidableEq G] in
lemma potential_add_others (potential : Fin 3 → G → ℝ) (direction : Fin 3) (pair : G × G) :
    potential direction (place direction pair) + others potential direction pair =
      together potential pair + mean potential direction := by
  rw [together, ← add_sum_erase univ _ (mem_univ direction), others]
  ring

/-- The three means agree when the right sides of the three directions have the same sum. -/
lemma mean_eq_of_total (nonempty : seen.Nonempty) {total : ℝ}
    (same : ∀ direction, ∑ line, system seen potential direction line = total)
    (first second : Fin 3) : mean potential first = mean potential second := by
  have sums (direction : Fin 3) : ∑ pair ∈ seen, together potential pair +
      #seen * mean potential direction = total := by
    calc _ = ∑ pair ∈ seen, (potential direction (place direction pair) +
            others potential direction pair) := by
          simp only [potential_add_others, sum_add_distrib, sum_const, nsmul_eq_mul]
      _ = ∑ line, system seen potential direction line := by
          rw [← sum_fiberwise seen (place direction)]
          refine sum_congr rfl fun line _ => ?_
          rw [system, onLine, filter_filter]
          refine sum_congr (by ext; simp [and_comm]) fun pair mem => ?_
          rw [(mem_filter.mp mem).2.1]
      _ = _ := same direction
  have count : (0 : ℝ) < #seen := Nat.cast_pos.mpr nonempty.card_pos
  exact mul_left_cancel₀ count.ne' (by linarith [sums first, sums second])

/-- **The three means agree.** -/
lemma mean_eq (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line))
    (first second : Fin 3) : mean potential first = mean potential second := by
  refine mean_eq_of_total nonempty (total := #seenᶜ) (fun direction => ?_) first second
  calc _ = ∑ line, ∑ _pair ∈ onLine direction line with _pair ∉ seen, (1 : ℝ) := by
        refine sum_congr rfl fun line _ => ?_
        rw [solves, hiddenOn, sum_const, nsmul_eq_mul, mul_one]
    _ = _ := by
        simp only [sum_filter, sum_lines]
        rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]
        congr 2
        ext
        simp

end Transformer.TwoBases.HiddenPairs
