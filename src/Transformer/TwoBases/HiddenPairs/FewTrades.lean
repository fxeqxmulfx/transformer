module

public import Transformer.TwoBases.HiddenPairs.Corrected
public import Transformer.TwoBases.HiddenPairs.Trade

/-!
# Trades for a hidden pair, when few pairs of each line are hidden

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units, carried from the least layer to layers near it.

A hidden pair is given the number `1`. The seen pairs of its three lines have to make up for it, and
the seen pairs of the other lines for these. That is the linear system of `Potentials` with another
right side: `-1` for the three lines of the pair and `0` for all others.

* `exists_solution_of`: with fewer than a fifth of each line hidden the system has a solution for every
  right side, and with right sides of at most `1` its numbers are at most `1 / (|G| - 5 h)`.
* `exists_trade`: so each hidden pair has a trade, and on every line its squares add up to at most
  `1 + 25 |G| / (|G| - 5 h)²`: hardly more than the `1` of the pair itself.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}

/-- **The system has a small solution for every small right side** when fewer than a fifth of each line
is hidden. -/
lemma exists_solution_of {most : ℕ} (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most)
    (small : 5 * most < Fintype.card G) {target : Fin 3 → G → ℝ}
    (target_le : ∀ direction line, |target direction line| ≤ 1) :
    ∃ potential, system seen potential = target ∧ ∀ direction line,
      |potential direction line| ≤ 1 / (Fintype.card G - 5 * most) := by
  have small_real : (5 : ℝ) * most < Fintype.card G := by exact_mod_cast small
  have bound {potential : Fin 3 → G → ℝ} {limit : ℝ}
      (sides : ∀ direction line, |system seen potential direction line| ≤ limit)
      (direction : Fin 3) (line : G) :
      (Fintype.card G - 5 * most) * |potential direction line| ≤ limit := by
    have : Nonempty (Fin 3 × G) := ⟨(0, line)⟩
    obtain ⟨⟨top, top_line⟩, largest⟩ :=
      Finite.exists_max fun index : Fin 3 × G => |potential index.1 index.2|
    dsimp only at largest
    set high := |potential top top_line| with high_eq
    have near := system_near seen (low := -high) (high := high)
      (fun i l => (abs_le.mp (largest (i, l))).1) (fun i l => (abs_le.mp (largest (i, l))).2) top
      top_line
    have count : (#(hiddenOn seen top top_line) : ℝ) ≤ most := Nat.cast_le.mpr (few top top_line)
    have count_nonneg := Nat.cast_nonneg (α := ℝ) #(hiddenOn seen top top_line)
    have high_nonneg : 0 ≤ high := abs_nonneg _
    have triangle := abs_sub_abs_le_abs_sub ((Fintype.card G - #(hiddenOn seen top top_line)) *
      potential top top_line) (system seen potential top top_line)
    rw [abs_sub_comm, abs_mul, abs_of_nonneg (by linarith), ← high_eq] at triangle
    have side := sides top top_line
    have at_top : (Fintype.card G - 5 * most) * high ≤ limit := by nlinarith
    exact (mul_le_mul_of_nonneg_left (largest (direction, line)) (by linarith)).trans at_top
  have injective : Function.Injective (systemMap seen) := by
    refine (injective_iff_map_eq_zero _).mpr fun potential zero => ?_
    funext direction line
    have none := bound (potential := potential) (limit := 0) (fun d l => by
      rw [show system seen potential d l = 0 from congrFun (congrFun zero d) l, abs_zero]) direction line
    exact abs_nonpos_iff.mp (nonpos_of_mul_nonpos_right none (by linarith))
  obtain ⟨potential, solves⟩ := LinearMap.injective_iff_surjective.mp injective target
  refine ⟨potential, solves, fun direction line => ?_⟩
  rw [le_div_iff₀' (by linarith)]
  refine bound (fun d l => ?_) direction line
  rw [show system seen potential d l = target d l from congrFun (congrFun solves d) l]
  exact target_le d l

/-- The right side for a pair: `-1` on its three lines. -/
def onItsLines (pair : G × G) (direction : Fin 3) (line : G) : ℝ :=
  if place direction pair = line then -1 else 0

/-- What the three directions give a seen pair, and `1` for the hidden one. -/
noncomputable def tradeOf (seen : Finset (G × G)) (potential : Fin 3 → G → ℝ) (pair index : G × G) :
    ℝ :=
  (if index = pair then 1 else 0) + if index ∈ seen then correction potential index else 0

/-- The mean is the same in the three directions, for the three lines of a pair are one in each. -/
lemma mean_eq_of_onItsLines (nonempty : seen.Nonempty) {potential : Fin 3 → G → ℝ} {pair : G × G}
    (solves : system seen potential = onItsLines pair) (first second : Fin 3) :
    mean potential first = mean potential second :=
  mean_eq_of_total nonempty (total := -1) (fun direction => by simp [solves, onItsLines]) first second

/-- The numbers add up to `0` on every line. -/
lemma sum_tradeOf (nonempty : seen.Nonempty) {potential : Fin 3 → G → ℝ} {pair : G × G}
    (solves : system seen potential = onItsLines pair) (direction : Fin 3) (line : G) :
    ∑ index ∈ onLine direction line, tradeOf seen potential pair index = 0 := by
  have side := congrFun (congrFun solves direction) line
  rw [system, ← sum_congr rfl fun index mem => correction_eq_of_means
    (mean_eq_of_onItsLines nonempty solves) (mem_filter.mp mem).1, sum_filter] at side
  simp only [tradeOf, sum_add_distrib, side, sum_ite_eq', mem_onLine, onItsLines]
  split_ifs <;> norm_num

/-- What a small solution gives a pair is small. -/
lemma abs_correction_le {potential : Fin 3 → G → ℝ} {limit : ℝ}
    (same : ∀ first second, mean potential first = mean potential second)
    (small : ∀ direction line, |potential direction line| ≤ limit) (index : G × G) :
    |correction potential index| ≤ 5 * limit := by
  rw [correction_eq_of_means same (mem_onLine.mpr (rfl : place 0 index = place 0 index))]
  have far (direction : Fin 3) (line : G) :=
    abs_sub_mean_le (low := -limit) (high := limit) (fun i l => (abs_le.mp (small i l)).1)
      (fun i l => (abs_le.mp (small i l)).2) direction line
  have two : |others potential 0 index| ≤ 4 * limit := by
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun other _ =>
      far other (place other index)).trans_eq ?_)
    rw [sum_const, card_erase_of_mem (mem_univ _), card_univ, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    ring
  linarith [abs_add_le (potential 0 (place 0 index)) (others potential 0 index),
    small 0 (place 0 index)]

/-- **Every hidden pair has a small trade** when fewer than a fifth of each line is hidden. -/
theorem exists_trade {most : ℕ} (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most)
    (small : 5 * most < Fintype.card G) {pair : G × G} (outside : pair ∉ seen) :
    ∃ trade : G → G → ℝ, Trade seen pair trade ∧ ∀ direction line,
      ∑ index ∈ onLine direction line, trade index.1 index.2 ^ 2 ≤
        1 + Fintype.card G * (5 * (1 / (Fintype.card G - 5 * most))) ^ 2 := by
  obtain ⟨potential, solves, bound⟩ := exists_solution_of few small (target := onItsLines pair)
    fun direction line => by rw [onItsLines]; split_ifs <;> norm_num
  have nonempty : seen.Nonempty := nonempty_of_few fun direction line =>
    (Nat.mul_le_mul_left 5 (few direction line)).trans_lt small
  have lines := sum_tradeOf nonempty solves
  have entry := abs_correction_le (mean_eq_of_onItsLines nonempty solves) bound
  refine ⟨fun x y => tradeOf seen potential pair (x, y), ⟨⟨fun x => ?_, fun y => ?_, fun z => ?_⟩,
    ?_, fun x y out_of other => ?_⟩, fun direction line => ?_⟩
  · rw [← sum_onLine_zero, lines]
  · rw [← sum_onLine_one (fun index => tradeOf seen potential pair index), lines]
  · rw [← sum_onLine_two (fun index => tradeOf seen potential pair index), lines]
  · simp [tradeOf, outside]
  · simp [tradeOf, out_of, other]
  · have term (index : G × G) : tradeOf seen potential pair index ^ 2 ≤
        (if index = pair then 1 else 0) + (5 * (1 / (Fintype.card G - 5 * most : ℝ))) ^ 2 := by
      have square := sq_le_sq' (abs_le.mp (entry index)).1 (abs_le.mp (entry index)).2
      rw [tradeOf]
      by_cases same : index = pair
      · subst same
        simp only [ite_true, outside, ite_false, add_zero, one_pow]
        linarith [sq_nonneg (5 * (1 / (Fintype.card G - 5 * most : ℝ)))]
      · simp only [same, ite_false, zero_add]
        split_ifs
        · exact square
        · rw [zero_pow two_ne_zero]
          positivity
    refine (sum_le_sum fun index _ => term index).trans ?_
    rw [sum_add_distrib, sum_const, card_onLine, nsmul_eq_mul, sum_ite_eq']
    gcongr
    split_ifs <;> norm_num

end Transformer.TwoBases.HiddenPairs
