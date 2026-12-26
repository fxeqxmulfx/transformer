module

public import Transformer.TwoBases.HiddenPairs.FewSeen
public import Transformer.TwoBases.HiddenPairs.Margin

/-!
# The cheaper layer still answers the hidden pairs

Source: the question that `FewSeen` leaves, for `experiments/hidden_pair_margin/README.md`, § *What it
found*. With `s < √|G|` seen pairs on a line the clock turned down on that line is cheaper than the
clock. Does it answer the hidden pairs of the line wrong?

* `lead_dimmed_pos`: no. At every pair, hidden or seen, it puts the right answer before every other
  candidate, as long as the clock is not turned off altogether.
* `exists_cheaper_right_of_few_seen`: **so with at least one and fewer than `√|G|` seen pairs on a line
  some layer is cheaper than the clock, does not reproduce the labels, and still answers every pair
  right.**

So the bound `√|G|` is one for the clock to be the least layer. Whether the *least* layer answers the
hidden pairs of such a line is open. With no seen pair on the line it does not (`SilentLine`).
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {direction : Fin 3} {line : G} {level : ℝ}

/-- At a hidden pair only the turned down clock is left of the layer. -/
lemma unitScores_dimmed_of_hidden {x y : G} (outside : (x, y) ∉ seen) (z : G) :
    unitScores (dimmedLeft direction line level) (dimmedRight direction line level)
        (dimmedOut seen direction line level) x y z =
      dimmed direction line level 0 x * dimmed direction line level 1 y *
        dimmed direction line level 2 z * if z = x + y then 1 else 0 := by
  have none : ∑ pair : G × G, dimmedLeft direction line level (.inr pair) x *
      dimmedRight direction line level (.inr pair) y *
      dimmedOut seen direction line level (.inr pair) z = 0 := by
    refine sum_eq_zero fun pair _ => ?_
    simp only [dimmedLeft, dimmedRight, dimmedOut, Sum.elim_inr, spot]
    by_cases first : x = pair.1
    · by_cases second : y = pair.2
      · have : pair ∉ seen := by rwa [first, second] at outside
        simp [this]
      · simp [second]
    · simp [first]
  rw [← fitsLabels_clock x y z, unitScores, Fintype.sum_sum_type, none, add_zero, unitScores, mul_sum]
  refine sum_congr rfl fun character _ => ?_
  simp only [dimmedLeft, dimmedRight, dimmedOut, Sum.elim_inl]
  ring

omit [AddCommGroup G] [Fintype G] in
lemma exists_dimmed_eq (level_pos : 0 < level) (role : Fin 3) (x : G) :
    ∃ value : ℝ, 0 < value ∧ dimmed direction line level role x = value := by
  rw [dimmed]
  split_ifs
  · exact ⟨level, level_pos, rfl⟩
  · exact ⟨1, one_pos, Complex.ofReal_one.symm⟩

/-- **The turned down clock puts the right answer of every pair first**, hidden or seen, at every
`level` above `0`. -/
theorem lead_dimmed_pos (level_pos : 0 < level) (x y : G) {candidate : G}
    (wrong : candidate ≠ x + y) : 0 < lead (dimmedLeft direction line level)
      (dimmedRight direction line level) (dimmedOut seen direction line level) x y candidate := by
  by_cases mem : (x, y) ∈ seen
  · have fits := fitsSeen_dimmed seen direction line level x y mem
    rw [lead, fits, fits]
    simp [wrong]
  · obtain ⟨first, first_pos, first_eq⟩ :=
      exists_dimmed_eq (direction := direction) (line := line) level_pos 0 x
    obtain ⟨second, second_pos, second_eq⟩ :=
      exists_dimmed_eq (direction := direction) (line := line) level_pos 1 y
    obtain ⟨third, third_pos, third_eq⟩ :=
      exists_dimmed_eq (direction := direction) (line := line) level_pos 2 (x + y)
    rw [lead, unitScores_dimmed_of_hidden mem, unitScores_dimmed_of_hidden mem,
      ite_eq_right wrong, ite_eq_left rfl, mul_zero, sub_zero, mul_one, first_eq, second_eq, third_eq,
      ← Complex.ofReal_mul, ← Complex.ofReal_mul, Complex.ofReal_re]
    positivity

/-- **Cheaper than the clock, no clock, and right at every pair**: this is so whenever a line has at
least one and fewer than `√|G|` seen pairs. So `exists_cheaper_of_few_seen` alone does not show that a
hidden pair is answered wrong. It does not say that this is the least layer. -/
theorem exists_cheaper_right_of_few_seen (some_seen : (seenOn seen direction line).Nonempty)
    (few : (#(seenOn seen direction line) : ℝ) < √(Fintype.card G)) :
    ∃ left right out : AddChar G ℂ ⊕ G × G → G → ℂ, FitsSeen seen left right out ∧
      cost left right out < (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) ∧ ¬ FitsLabels left right out ∧
      ∀ x y candidate, candidate ≠ x + y → 0 < lead left right out x y candidate := by
  have root_pos : 0 < √(Fintype.card G : ℝ) := (Nat.cast_nonneg _).trans_lt few
  have cheaper : cost _ _ _ < (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) :=
    (cost_dimmed_le few rfl).trans_lt (sub_lt_self _ (div_pos (pow_pos (sub_pos.mpr few) 2)
      (by positivity)))
  refine ⟨_, _, _, fitsSeen_dimmed seen direction line _, cheaper, fun fits =>
    cheaper.not_ge (least_size fits).1, fun x y candidate wrong => lead_dimmed_pos ?_ x y wrong⟩
  exact div_pos (Nat.cast_pos.mpr some_seen.card_pos) root_pos

/-! The witness: modulo 97 nine pairs of the row `0` are seen, and all pairs of the other rows. -/

example := exists_cheaper_right_of_few_seen (seen := rowWith (0 : ZMod 97)
  ((range 9).image fun n : ℕ => (n : ZMod 97))) ⟨(0, 0), by
    simp only [seenOn, rowWith, mem_filter, mem_onLine, mem_univ, true_and]
    exact ⟨rfl, fun _ => mem_image.mpr ⟨0, by simp, Nat.cast_zero⟩⟩⟩ few_seen_nine

end Transformer.TwoBases.HiddenPairs
