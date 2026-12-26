module

public import Transformer.TwoBases.HiddenPairs.Lines
public import Mathlib.LinearAlgebra.FiniteDimensional.Basic

/-!
# Equal sums on the seen pairs, when few pairs of each line are hidden

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*: "the correction that
moves the hidden pairs' weight onto the seen ones". It is looked for in the form
`v₀(x) + v₁(c) + v₂(x + c)`, one number for each row, column and answer. That the seen pairs then
have equal sums on every line is a linear system with one equation for each line (`system`).

* `system_near`: an equation is nearly diagonal, for in the sum over a whole line the numbers of the
  other two directions cancel, and only the hidden pairs are left.
* `systemMap`: the system as a linear map. `FewHidden` solves it when at most a tenth of each line is
  hidden.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The mean of the numbers of one direction. -/
noncomputable def mean (potential : Fin 3 → G → ℝ) (direction : Fin 3) : ℝ :=
  (∑ l, potential direction l) / Fintype.card G

/-- What the other two directions give a pair, less their means. -/
noncomputable def others (potential : Fin 3 → G → ℝ) (direction : Fin 3) (pair : G × G) : ℝ :=
  ∑ other ∈ univ.erase direction, (potential other (place other pair) - mean potential other)

/-- The seen pairs of a line, each with what the three directions give it. -/
noncomputable def system (seen : Finset (G × G)) (potential : Fin 3 → G → ℝ) (direction : Fin 3)
    (line : G) : ℝ :=
  ∑ pair ∈ onLine direction line with pair ∈ seen,
    (potential direction line + others potential direction pair)

/-- The hidden pairs of a line. -/
def hiddenOn (seen : Finset (G × G)) (direction : Fin 3) (line : G) : Finset (G × G) :=
  {pair ∈ onLine direction line | pair ∉ seen}

theorem card_hiddenOn_le (seen : Finset (G × G)) (direction : Fin 3) (line : G) :
    #(hiddenOn seen direction line) ≤ #seenᶜ :=
  card_le_card fun _ mem => mem_compl.mpr (mem_filter.mp mem).2

omit [AddCommGroup G] [DecidableEq G] in
lemma abs_sub_mean_le {potential : Fin 3 → G → ℝ} {low high : ℝ}
    (above : ∀ i l, low ≤ potential i l) (below : ∀ i l, potential i l ≤ high) (direction : Fin 3)
    (line : G) : |potential direction line - mean potential direction| ≤ high - low := by
  have card_pos : (0 : ℝ) < Fintype.card G :=
    Nat.cast_pos.mpr (Fintype.card_pos_iff.mpr ⟨line⟩)
  have mean_ge : low ≤ mean potential direction := by
    rw [mean, le_div_iff₀ card_pos]
    simpa [mul_comm] using card_nsmul_le_sum univ _ low fun l _ => above direction l
  have mean_le : mean potential direction ≤ high := by
    rw [mean, div_le_iff₀ card_pos]
    simpa [mul_comm] using sum_le_card_nsmul univ _ high fun l _ => below direction l
  rw [abs_le]
  constructor <;> linarith [above direction line, below direction line]

/-- On a whole line the other two directions give `0` together. -/
theorem sum_others (potential : Fin 3 → G → ℝ) (direction : Fin 3) (line : G) :
    ∑ pair ∈ onLine direction line, others potential direction pair = 0 := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Fintype.card_pos_iff.mpr ⟨line⟩).ne'
  simp only [others]
  rw [sum_comm]
  refine sum_eq_zero fun other mem => ?_
  rw [sum_onLine_place (ne_of_mem_erase mem) line fun l => potential other l - mean potential other,
    sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mean, mul_div_cancel₀ _ card_ne, sub_self]

/-- **An equation of the system is nearly diagonal**: the number of the line itself counts once for
each seen pair, and the others only for the hidden pairs. -/
lemma system_near (seen : Finset (G × G)) {potential : Fin 3 → G → ℝ} {low high : ℝ}
    (above : ∀ i l, low ≤ potential i l) (below : ∀ i l, potential i l ≤ high) (direction : Fin 3)
    (line : G) : |system seen potential direction line -
      (Fintype.card G - #(hiddenOn seen direction line)) * potential direction line| ≤
        2 * #(hiddenOn seen direction line) * (high - low) := by
  have counts : (#{pair ∈ onLine direction line | pair ∈ seen} : ℝ) =
      Fintype.card G - #(hiddenOn seen direction line) := by
    have parts := card_filter_add_card_filter_not (s := onLine direction line) (· ∈ seen)
    rw [card_onLine] at parts
    rw [hiddenOn, ← parts]
    push_cast
    ring
  have split : system seen potential direction line -
      (Fintype.card G - #(hiddenOn seen direction line)) * potential direction line =
        -∑ pair ∈ hiddenOn seen direction line, others potential direction pair := by
    have whole := sum_others potential direction line
    rw [← sum_filter_add_sum_filter_not _ (· ∈ seen)] at whole
    rw [system, sum_add_distrib, sum_const, nsmul_eq_mul, counts, hiddenOn]
    linarith
  have term (pair : G × G) : |others potential direction pair| ≤ 2 * (high - low) := by
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun other _ =>
      abs_sub_mean_le above below other (place other pair)).trans_eq ?_)
    rw [sum_const, card_erase_of_mem (mem_univ _), card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  rw [split, abs_neg]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun pair _ => term pair).trans_eq ?_)
  rw [sum_const, nsmul_eq_mul]
  ring

/-- The system as a linear map. -/
noncomputable def systemMap (seen : Finset (G × G)) :
    (Fin 3 → G → ℝ) →ₗ[ℝ] Fin 3 → G → ℝ where
  toFun := system seen
  map_add' first second := by
    funext direction line
    simp only [system, others, mean, Pi.add_apply, ← sum_add_distrib]
    refine sum_congr rfl fun pair _ => ?_
    rw [add_add_add_comm, ← sum_add_distrib]
    congr 1
    exact sum_congr rfl fun other _ => by rw [sum_add_distrib]; ring
  map_smul' scale potential := by
    funext direction line
    simp only [system, others, mean, Pi.smul_apply, smul_eq_mul, RingHom.id_apply, mul_sum]
    refine sum_congr rfl fun pair _ => ?_
    rw [mul_add, mul_sum]
    congr 1
    exact sum_congr rfl fun other _ => by rw [← mul_sum]; ring

end Transformer.TwoBases.HiddenPairs
