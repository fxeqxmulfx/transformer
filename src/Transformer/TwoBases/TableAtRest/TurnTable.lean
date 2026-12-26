module

public import Mathlib.Data.ZMod.Basic
public import Transformer.TwoBases.TableAtRest.Turn

/-!
# A table of one unit for each pair is no local minimum

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. The table alone was
guessed to be a local minimum of loss plus decay. Here it is a layer with a unit for each seen pair
`(x, c)`, whose three functions depend on `x` alone, on `c` alone and on the answer `x + c` alone
(`pairTable`). The plainest one reads the pair and writes its answer.

* `box_not_isLocalMin`: four units in a box. Two write the same, the third reads as the first does of
  `x` and as the second does of `c`, and the fourth the other way round. Unless what the third and the
  fourth write adds up to zero, the layer is no local minimum.
* `exists_box`: if fewer than a quarter of the pairs are hidden, some box of four pairs is seen.
* `pairTable_not_isLocalMin`: so such a table, writing a peak at the answer, is no local minimum, for
  any loss with a derivative and any decay but zero.

So the silent units beside a table are not its only way out (`Beside.lean`): it can turn its own.
How far down that way leads is not said here. Nor does it say whether the table is at rest. Under the
cross-entropy one whose units read one pair each is not (`NotAtRest.lean`), and then it is no local
minimum for a plainer reason. Under the squared error the plain table is at rest at the right height
(`SquaredTable.lean`), and there this is what decides.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset

section Box

variable {k G : Type*} [Fintype k] [DecidableEq k] [Fintype G] {loss : Scores G → ℝ} {decay : ℝ}
  {weights : Weights k G}

/-- **A box of four units is at no local minimum.** The units `first` and `second` write the same. The
unit `third` reads of `x` what `first` reads and of `c` what `second` reads, and `fourth` the other
way round. If what `third` and `fourth` write does not add up to zero, the layer is no local minimum
of loss plus decay. The loss only needs a derivative at the scores of the layer. -/
theorem box_not_isLocalMin (smooth : DifferentiableAt ℝ loss (layerScores weights))
    (decays : decay ≠ 0) {first second third fourth : k} (apart : first ≠ second)
    (same : weights.2.2 first = weights.2.2 second) (third_left : weights.1 third = weights.1 first)
    (third_right : weights.2.1 third = weights.2.1 second)
    (fourth_left : weights.1 fourth = weights.1 second)
    (fourth_right : weights.2.1 fourth = weights.2.1 first)
    (uneven : ∃ q, weights.2.2 third q + weights.2.2 fourth q ≠ 0) :
    ¬IsLocalMin (objective loss decay) weights := by
  intro rest
  obtain ⟨candidate, uneven⟩ := uneven
  set together : G → ℝ := fun q => weights.2.2 third q + weights.2.2 fourth q with together_def
  have crossed := slope_crossed_eq_zero smooth rest apart same together
  have one := slope_out_of_rest smooth rest third together
  have two := slope_out_of_rest smooth rest fourth together
  rw [third_left, third_right] at one
  rw [fourth_left, fourth_right] at two
  rw [map_add] at crossed
  have squares : decay * ∑ q, together q ^ 2 = 0 := by
    have split : ∑ q, together q ^ 2 = ∑ q, weights.2.2 third q * together q +
        ∑ q, weights.2.2 fourth q * together q := by
      rw [← sum_add_distrib]
      exact sum_congr rfl fun q _ => by rw [together_def]; ring
    rw [split]
    linarith
  have none := (sum_eq_zero_iff_of_nonneg fun q _ => sq_nonneg _).mp
    ((mul_eq_zero.mp squares).resolve_left decays) candidate (mem_univ _)
  exact uneven (pow_eq_zero_iff two_ne_zero |>.mp none)

end Box

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **A table with a unit for each seen pair.** The unit of `(x, c)` reads a function of the first
number that depends on `x`, a function of the second that depends on `c`, and writes a function that
depends on the answer `x + c`. -/
def pairTable (seen : Finset (G × G)) (reads others writes : G → G → ℝ) : Weights seen G :=
  (fun pair => reads pair.1.1, fun pair => others pair.1.2, fun pair => writes (pair.1.1 + pair.1.2))

/-- A function with one value at the answer and another elsewhere. -/
def peak (top bottom : ℝ) (answer : G) : G → ℝ := fun q => if q = answer then top else bottom

/-- **A box of seen pairs**: with fewer than a quarter of all pairs hidden, some two seen pairs with
one answer, and the two that cross them, are seen. -/
lemma exists_box {seen : Finset (G × G)} (few : 4 * #seenᶜ < Fintype.card (G × G)) (step : G) :
    ∃ x c, (x, c) ∈ seen ∧ (x + step, c - step) ∈ seen ∧ (x, c - step) ∈ seen ∧
      (x + step, c) ∈ seen := by
  by_contra! none
  let outside : (G × G → G × G) → Finset (G × G) := fun move => {pair | move pair ∉ seen}
  have part : ∀ move, Function.Injective move → #(outside move) ≤ #seenᶜ := fun move injective =>
    card_le_card_of_injOn move (fun pair member => by simpa [outside] using member)
      injective.injOn
  have first := part id Function.injective_id
  have second := part (fun pair => (pair.1 + step, pair.2 - step)) fun one two same => by
    simpa [Prod.ext_iff] using same
  have third := part (fun pair => (pair.1, pair.2 - step)) fun one two same => by
    simpa [Prod.ext_iff] using same
  have fourth := part (fun pair => (pair.1 + step, pair.2)) fun one two same => by
    simpa [Prod.ext_iff] using same
  have cover : univ ⊆ ((outside id ∪ outside fun pair => (pair.1 + step, pair.2 - step)) ∪
      outside fun pair => (pair.1, pair.2 - step)) ∪ outside fun pair => (pair.1 + step, pair.2) :=
    fun ⟨x, c⟩ _ => by
      simp only [outside, mem_union, mem_filter_univ, id]
      by_contra! all
      exact none x c all.1.1.1 all.1.1.2 all.1.2 all.2
  have total := card_le_card cover
  rw [card_univ] at total
  have joined := card_union_le ((outside id ∪ outside fun pair => (pair.1 + step, pair.2 - step)) ∪
    outside fun pair => (pair.1, pair.2 - step)) (outside fun pair => (pair.1 + step, pair.2))
  have inner := card_union_le (outside id ∪ outside fun pair => (pair.1 + step, pair.2 - step))
    (outside fun pair => (pair.1, pair.2 - step))
  have innermost := card_union_le (outside id)
    (outside fun pair => (pair.1 + step, pair.2 - step))
  omega

/-- In a group of odd order the two pairs that cross a box have different answers. -/
lemma box_answers_ne {G : Type*} [AddCommGroup G] [Fintype G] (odd : Odd (Fintype.card G)) {step : G}
    (moves : step ≠ 0) (x c : G) : x + (c - step) ≠ x + step + c := fun same => moves (by
  have twice : step + step = 0 := by
    have h : x + step + c - (x + (c - step)) = 0 := sub_eq_zero.mpr same.symm
    rwa [show x + step + c - (x + (c - step)) = step + step by abel] at h
  obtain ⟨half, half_eq⟩ := odd
  have all := card_nsmul_eq_zero (x := step)
  rwa [half_eq, add_nsmul, one_nsmul, mul_comm, mul_nsmul, two_nsmul, ← nsmul_add, twice,
    nsmul_zero, zero_add] at all)

/-- **A table of one unit for each seen pair is no local minimum of loss plus decay.** The group has
odd order, fewer than a quarter of the pairs are hidden, and the unit of a pair writes one value at
its answer and another elsewhere, not both zero. What the units read may be anything that depends on
`x` alone and on `c` alone. The loss may be any function of the scores with a derivative at the
table, and the decay any number but zero.

The way down turns two units with one answer into one another. Whether the table is at rest under the
loss is not said, so it need not be a saddle. A table at rest whose units write differently from pair
to pair is not covered, nor is it said where a descent from there ends. -/
theorem pairTable_not_isLocalMin [Nontrivial G] (odd : Odd (Fintype.card G))
    {seen : Finset (G × G)} (few : 4 * #seenᶜ < Fintype.card (G × G)) (reads others : G → G → ℝ)
    {top bottom : ℝ} (peaked : top ≠ 0 ∨ bottom ≠ 0) {loss : Scores G → ℝ} {decay : ℝ}
    (decays : decay ≠ 0)
    (smooth : DifferentiableAt ℝ loss (layerScores (pairTable seen reads others (peak top bottom)))) :
    ¬IsLocalMin (objective loss decay) (pairTable seen reads others (peak top bottom)) := by
  intro rest
  obtain ⟨step, moves⟩ := exists_ne (0 : G)
  obtain ⟨x, c, one, two, three, four⟩ := exists_box few step
  have zero := fun candidate => not_not.mp fun uneven => box_not_isLocalMin (first := ⟨_, one⟩)
    (second := ⟨_, two⟩) (third := ⟨_, three⟩) (fourth := ⟨_, four⟩) smooth decays
    (fun same => moves (by simpa using congrArg (fun pair : seen => pair.1.1) same))
    (by simp only [pairTable]; rw [show x + step + (c - step) = x + c by abel]) rfl rfl rfl rfl
    ⟨candidate, uneven⟩ rest
  simp only [pairTable, peak] at zero
  have differ := box_answers_ne odd moves x c
  have at_answer := zero (x + (c - step))
  rw [ite_eq_left rfl, ite_eq_right differ] at at_answer
  -- A third candidate, which is the answer of neither.
  have elsewhere := zero (x + c)
  rw [ite_eq_right fun same => moves (by
    have h := add_left_cancel same
    rw [← sub_sub_cancel c step, ← h, sub_self]), ite_eq_right fun same => moves (by
    have h : x + step + c - (x + c) = 0 := sub_eq_zero.mpr same.symm
    rwa [show x + step + c - (x + c) = step by abel] at h)] at elsewhere
  rcases peaked with h | h <;> exact h (by linarith)

/-- The table of three numbers with every pair seen, for a loss that asks for one score to be `1`. -/
example : ¬IsLocalMin (objective (fun scores => (scores 0 0 0 - 1) ^ 2) 1)
    (pairTable (univ : Finset (ZMod 3 × ZMod 3)) (peak 1 0) (peak 1 0) (peak 1 0)) := by
  have : Fact (1 < 3) := ⟨by norm_num⟩
  exact pairTable_not_isLocalMin (by rw [ZMod.card]; decide) (by simp) _ _ (.inl one_ne_zero)
    one_ne_zero (by fun_prop)

/-- A box of four units by themselves, for two numbers: the third reads as the first of `x` and as the
second of `c`, and it alone writes at the candidate `1`. -/
example : ¬IsLocalMin (objective (fun scores => (scores 0 0 0 - 1) ^ 2) 1)
    ((![![1, 0], ![0, 1], ![1, 0], ![0, 1]], ![![1, 0], ![0, 1], ![0, 1], ![1, 0]],
      ![![1, 0], ![1, 0], ![0, 1], ![0, 0]]) : Weights (Fin 4) (Fin 2)) :=
  box_not_isLocalMin (first := 0) (second := 1) (third := 2) (fourth := 3) (by fun_prop) one_ne_zero
    (by decide) rfl rfl rfl rfl rfl ⟨1, by simp⟩

end Transformer.TwoBases.TableAtRest
