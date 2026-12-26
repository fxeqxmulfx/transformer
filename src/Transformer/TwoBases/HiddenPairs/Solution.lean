module

public import Transformer.TwoBases.HiddenPairs.Potentials

/-!
# The numbers of the lines when at most a tenth of each line is hidden

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. Let at most a tenth of
the pairs of each row, each column and each answer be hidden. The equations of `Potentials`, "the
seen pairs of a line get back what its hidden ones lose", then have a solution (`exists_solution`).
Its numbers lie between `0` and `1/7` (`solution_bounds`) and have the same mean in all three
directions (`mean_eq`).
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}

/-- **The system has a solution** when at most a tenth of each line is hidden. -/
lemma exists_solution
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G) :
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
    have count : (10 : ℝ) * #(hiddenOn seen top line) ≤ Fintype.card G := by
      exact_mod_cast few top line
    have card_pos : (0 : ℝ) < Fintype.card G :=
      Nat.cast_pos.mpr (Fintype.card_pos_iff.mpr ⟨line⟩)
    rw [value, zero_sub, abs_neg, abs_mul, ← high_eq,
      abs_of_nonneg (by linarith [Nat.cast_nonneg (α := ℝ) #(hiddenOn seen top line)])] at near
    have high_nonneg : 0 ≤ high := abs_nonneg _
    have none : high = 0 := by nlinarith
    funext direction l
    exact abs_nonpos_iff.mp ((largest (direction, l)).trans_eq none)
  obtain ⟨potential, solves⟩ := LinearMap.injective_iff_surjective.mp injective
    fun direction line => (#(hiddenOn seen direction line) : ℝ)
  exact ⟨potential, fun direction line => congrFun (congrFun solves direction) line⟩

variable {potential : Fin 3 → G → ℝ}

/-- **The solution lies between `0` and `1/7`.** -/
lemma solution_bounds
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (solves : ∀ direction line, system seen potential direction line =
      #(hiddenOn seen direction line)) (direction : Fin 3) (line : G) :
    0 ≤ potential direction line ∧ potential direction line ≤ 1 / 7 := by
  have : Nonempty (Fin 3 × G) := ⟨(0, line)⟩
  obtain ⟨⟨top, top_line⟩, largest⟩ :=
    Finite.exists_max fun index : Fin 3 × G => potential index.1 index.2
  obtain ⟨⟨bottom, bottom_line⟩, least⟩ :=
    Finite.exists_min fun index : Fin 3 × G => potential index.1 index.2
  dsimp only at largest least
  set high := potential top top_line with high_eq
  set low := potential bottom bottom_line with low_eq
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr (Fintype.card_pos_iff.mpr ⟨line⟩)
  have near := system_near seen (fun i l => least (i, l)) fun i l => largest (i, l)
  have at_top := (abs_le.mp (near top top_line)).1
  have at_bottom := (abs_le.mp (near bottom bottom_line)).2
  rw [solves, ← high_eq] at at_top
  rw [solves, ← low_eq] at at_bottom
  have count_top : (10 : ℝ) * #(hiddenOn seen top top_line) ≤ Fintype.card G := by
    exact_mod_cast few top top_line
  have count_bottom : (10 : ℝ) * #(hiddenOn seen bottom bottom_line) ≤ Fintype.card G := by
    exact_mod_cast few bottom bottom_line
  have top_nonneg := Nat.cast_nonneg (α := ℝ) #(hiddenOn seen top top_line)
  have bottom_nonneg := Nat.cast_nonneg (α := ℝ) #(hiddenOn seen bottom bottom_line)
  generalize (#(hiddenOn seen top top_line) : ℝ) = first at *
  generalize (#(hiddenOn seen bottom bottom_line) : ℝ) = second at *
  have order : low ≤ high := least (top, top_line)
  have high_le : 9 * high ≤ 1 + 2 * (high - low) := by
    refine le_of_mul_le_mul_left ?_ (show 0 < Fintype.card G - first by linarith)
    nlinarith
  have apart : 2 * (high - low) ≤ 1 := by
    by_contra! far
    have low_ge : -(2 * (high - low) - 1) ≤ 9 * low := by
      refine le_of_mul_le_mul_left ?_ (show 0 < Fintype.card G - second by linarith)
      nlinarith
    linarith
  have low_nonneg : 0 ≤ low := by
    refine nonneg_of_mul_nonneg_right ?_ (show 0 < Fintype.card G - second by linarith)
    nlinarith
  exact ⟨low_nonneg.trans (least (direction, line)), (largest (direction, line)).trans (by linarith)⟩

/-- What the three directions give a pair, less their means. -/
noncomputable def together (potential : Fin 3 → G → ℝ) (pair : G × G) : ℝ :=
  ∑ direction, (potential direction (place direction pair) - mean potential direction)

omit [DecidableEq G] in
lemma potential_add_others (potential : Fin 3 → G → ℝ) (direction : Fin 3) (pair : G × G) :
    potential direction (place direction pair) + others potential direction pair =
      together potential pair + mean potential direction := by
  rw [together, ← add_sum_erase univ _ (mem_univ direction), others]
  ring

/-- **The three means agree.** -/
lemma mean_eq (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line))
    (first second : Fin 3) : mean potential first = mean potential second := by
  have total (direction : Fin 3) : ∑ pair ∈ seen, together potential pair +
      #seen * mean potential direction = (#seenᶜ : ℝ) := by
    calc _ = ∑ pair ∈ seen, (potential direction (place direction pair) +
            others potential direction pair) := by
          simp only [potential_add_others, sum_add_distrib, sum_const, nsmul_eq_mul]
      _ = ∑ line, system seen potential direction line := by
          rw [← sum_fiberwise seen (place direction)]
          refine sum_congr rfl fun line _ => ?_
          rw [system, onLine, filter_filter]
          refine sum_congr (by ext; simp [and_comm]) fun pair mem => ?_
          rw [(mem_filter.mp mem).2.1]
      _ = ∑ line, ∑ _pair ∈ onLine direction line with _pair ∉ seen, (1 : ℝ) := by
          refine sum_congr rfl fun line _ => ?_
          rw [solves, hiddenOn, sum_const, nsmul_eq_mul, mul_one]
      _ = _ := by
          simp only [sum_filter, sum_lines]
          rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]
          congr 2
          ext
          simp
  have count : (0 : ℝ) < #seen := Nat.cast_pos.mpr nonempty.card_pos
  exact mul_left_cancel₀ count.ne' (by linarith [total first, total second])

end Transformer.TwoBases.HiddenPairs
