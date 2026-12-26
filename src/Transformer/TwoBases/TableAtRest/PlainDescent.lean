module

public import Transformer.TwoBases.TableAtRest.TableDescent

/-!
# The descent from the plain table ends at a strict saddle

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3, for the mean
cross-entropy on the seen pairs with the weight decay as a term of the loss. `TableDescent.lean`
leaves open whether the descent from a table ends at no weights. It does not if the table is better
than no weights at the start, for loss plus decay never rises.

* `objective_plainTable`: loss plus decay of the plain table by a formula.
* `plainTable_descent_ends`: from a plain table that is better than no weights the descent ends at a
  layer that is at rest and at a strict saddle.
* `full_table_descent_97`: so it is modulo 97 with every pair seen, from the plain table of the
  height `1.6`, for every positive decay up to `9.9 · 10⁻⁵`.

At the recorded coefficient `0.01` no layer is better than no weights (`RecordedDecay.lean`).
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

omit [AddCommGroup G] in
/-- The cross-entropy of a peak at the answer. -/
lemma crossEntropy_peak (answer : G) (lead : ℝ) :
    DirichletClocks.crossEntropy (fun q => lead * peak 1 0 answer q) answer =
      Real.log (1 + (Fintype.card G - 1) * Real.exp (-lead)) := by
  have positive := Real.exp_pos lead
  have others : (0 : ℝ) ≤ Fintype.card G - 1 := by
    rw [sub_nonneg]
    exact_mod_cast Fintype.card_pos_iff.mpr ⟨answer⟩
  have total : ∑ q, Real.exp (lead * peak 1 0 answer q) =
      Real.exp lead * (1 + (Fintype.card G - 1) * Real.exp (-lead)) := by
    have each : ∀ q, Real.exp (lead * peak 1 0 answer q) =
        1 + if q = answer then Real.exp lead - 1 else 0 := fun q => by
      by_cases same : q = answer <;> simp [peak, same]
    rw [sum_congr rfl fun q _ => each q, sum_add_distrib, Fintype.sum_ite_eq', sum_const, card_univ,
      nsmul_eq_mul, mul_one, Real.exp_neg]
    field_simp
    ring
  rw [DirichletClocks.crossEntropy, total, Real.log_mul positive.ne' (by positivity), Real.log_exp]
  simp [peak]

/-- **Loss plus decay of the plain table.** -/
lemma objective_plainTable {seen : Finset (G × G)} (some : seen.Nonempty) (height decay : ℝ) :
    objective (seenLoss seen) decay (plainTable seen height) =
      Real.log (1 + (Fintype.card G - 1) * Real.exp (-height ^ 3)) +
        decay / 2 * (3 * height ^ 2 * #seen) := by
  have loss : seenLoss seen (layerScores (plainTable seen height)) =
      Real.log (1 + (Fintype.card G - 1) * Real.exp (-height ^ 3)) := by
    have each : ∀ pair ∈ seen, DirichletClocks.crossEntropy (layerScores (plainTable seen height)
        pair.1 pair.2) (pair.1 + pair.2) =
          Real.log (1 + (Fintype.card G - 1) * Real.exp (-height ^ 3)) := fun pair member => by
      rw [funext fun q => scores_plainTable height ⟨pair, member⟩ q, crossEntropy_peak]
    rw [seenLoss, sum_congr rfl each, sum_const, nsmul_eq_mul]
    exact mul_div_cancel_left₀ _ (by exact_mod_cast some.card_pos.ne')
  have squares : layerSquares (plainTable seen height) = 3 * height ^ 2 * #seen := by
    have unit : ∀ pair : seen, unitSquares ((plainTable seen height).1 pair)
        ((plainTable seen height).2.1 pair) ((plainTable seen height).2.2 pair) =
          3 * height ^ 2 := fun pair => by
      simp only [unitSquares, plainTable, pairTable, peak, ite_pow, sum_add_distrib]
      simp
      ring
    rw [layerSquares, sum_congr rfl fun pair _ => unit pair, sum_const, card_univ,
      Fintype.card_coe, nsmul_eq_mul, mul_comm]
  rw [objective, loss, squares]

omit [DecidableEq G] in
/-- Loss plus decay without weights. -/
lemma objective_none {k : Type*} [Fintype k] {seen : Finset (G × G)} (some : seen.Nonempty)
    (decay : ℝ) : objective (seenLoss seen) decay (0 : Weights k G) =
      Real.log (Fintype.card G) := by
  have squares : layerSquares (0 : Weights k G) = 0 := by simp [layerSquares, unitSquares]
  rw [objective, squares, mul_zero, add_zero, layerScores_zero, seenLoss]
  simp only [DirichletClocks.crossEntropy, Pi.zero_apply, Real.exp_zero, sum_const, card_univ,
    nsmul_eq_mul, mul_one, sub_zero]
  exact mul_div_cancel_left₀ _ (by exact_mod_cast some.card_pos.ne')

/-- **The descent from the plain table ends at a strict saddle**, if the plain table is better than no
weights. The loss is the mean cross-entropy on the seen pairs, the seen pairs do not change when
either number is moved by `step`, and the group has odd order. There is a descent from the table. Its
weights converge to a layer that is at rest and not worse than the table, and from which loss plus
decay falls with the square of the parameter of some way.

So under gradient flow this table comes to rest, and not at a local minimum. A start next to it may
go elsewhere (`ae_not_tendsto_box`). The descent is not that of AdamW, and the pairs hidden in the
recorded runs do not have the symmetry. -/
theorem plainTable_descent_ends (odd : Odd (Fintype.card G)) {step : G} (moves : step ≠ 0)
    {seen : Finset (G × G)} (keeps_first : ∀ x c, (x + step, c + 0) ∈ seen ↔ (x, c) ∈ seen)
    (keeps_second : ∀ x c, (x + 0, c + step) ∈ seen ↔ (x, c) ∈ seen) {height decay : ℝ}
    (decays : 0 < decay) (better : objective (seenLoss seen) decay (plainTable seen height) <
      objective (seenLoss seen) decay (0 : Weights seen G)) :
    ∃ (flow : ℝ → Weights seen G) (limit : Weights seen G),
      IsDescent (seenLoss seen) decay flow ∧ flow 0 = plainTable seen height ∧
      Tendsto flow atTop (𝓝 limit) ∧ IsRestPoint (seenLoss seen) decay limit ∧
      objective (seenLoss seen) decay limit ≤ objective (seenLoss seen) decay (plainTable seen height) ∧
      HasBox limit ∧ ∃ way : ℝ → Weights seen G, Differentiable ℝ way ∧ way 0 = limit ∧
        ∃ fall > 0, ∀ᶠ place in 𝓝 (0 : ℝ), objective (seenLoss seen) decay (way place) ≤
          objective (seenLoss seen) decay limit - fall * place ^ 2 := by
  have smooth : ContDiff ℝ 2 (seenLoss seen) := (analyticOnNhd_seenLoss seen).contDiff
  obtain ⟨flow, descent, start⟩ :=
    exists_descent smooth (seenLoss_nonneg seen) decays (plainTable seen height)
  obtain ⟨limit, tends, rest, lower, ends⟩ :=
    table_descent_ends odd moves keeps_first keeps_second decays descent start
  rw [start] at lower
  have box : HasBox limit := ends.resolve_left fun none => by
    rw [none] at lower
    exact absurd better lower.not_gt
  refine ⟨flow, limit, descent, start, tends, rest, lower, box, ?_⟩
  obtain ⟨first, second, third, fourth, apart, same, one, two, three, four, uneven⟩ := box
  exact falls_from_box smooth.contDiffAt decays rest apart same one two three four uneven

/-- **Modulo 97 with every pair seen the descent from the plain table ends at a strict saddle**, for
the table of 9,409 units of the height `1.6` and every positive decay up to `9.9 · 10⁻⁵`. There the
score of the answer starts at `4.096` and all others at zero.

With every pair seen the scores of the table are a clock's already, so what is a saddle here is the
way the units write them, and it is no word on a switch from a table to a clock. -/
theorem full_table_descent_97 {decay : ℝ} (decays : 0 < decay) (small : decay ≤ 99 / 1000000) :
    ∃ (flow : ℝ → Weights (univ : Finset (ZMod 97 × ZMod 97)) (ZMod 97))
      (limit : Weights (univ : Finset (ZMod 97 × ZMod 97)) (ZMod 97)),
      IsDescent (seenLoss univ) decay flow ∧ flow 0 = plainTable univ (8 / 5) ∧
      Tendsto flow atTop (𝓝 limit) ∧ IsRestPoint (seenLoss univ) decay limit ∧ limit ≠ 0 ∧
      ∃ way : ℝ → Weights (univ : Finset (ZMod 97 × ZMod 97)) (ZMod 97),
        Differentiable ℝ way ∧ way 0 = limit ∧ ∃ fall > 0, ∀ᶠ place in 𝓝 (0 : ℝ),
          objective (seenLoss univ) decay (way place) ≤
            objective (seenLoss univ) decay limit - fall * place ^ 2 := by
  have : Fact (1 < 97) := ⟨by norm_num⟩
  have card : (Fintype.card (ZMod 97) : ℝ) = 97 := by rw [ZMod.card]; norm_num
  have better : objective (seenLoss univ) decay (plainTable (G := ZMod 97) univ (8 / 5)) <
      objective (seenLoss univ) decay (0 : Weights (univ : Finset (ZMod 97 × ZMod 97))
        (ZMod 97)) := by
    rw [objective_plainTable univ_nonempty, objective_none univ_nonempty, card, card_univ,
      Fintype.card_prod, ZMod.card]
    have low := leadLoss_low
    rw [leadLoss] at low
    norm_num at low ⊢
    linarith
  obtain ⟨flow, limit, descent, start, tends, rest, lower, -, falls⟩ :=
    plainTable_descent_ends TablePrice.odd_card (step := (1 : ZMod 97)) one_ne_zero
      (seen := univ) (by simp) (by simp) decays better
  refine ⟨flow, limit, descent, start, tends, rest, fun none => ?_, falls⟩
  rw [none] at lower
  exact absurd better lower.not_gt

example := full_table_descent_97 (decay := 1 / 20000) (by norm_num) (by norm_num)

/-- The pairs modulo 15 without the nine whose two numbers are multiples of five. -/
def sparedPairs : Finset (ZMod 15 × ZMod 15) :=
  {pair | ¬(5 ∣ pair.1.val ∧ 5 ∣ pair.2.val)}

/-- **With hidden pairs**: modulo 15, with nine of the 225 pairs hidden, for the plain table of the
height `1.6` and the decay `1 / 1000`. -/
example : ∃ (flow : ℝ → Weights sparedPairs (ZMod 15)) (limit : Weights sparedPairs (ZMod 15)),
    IsDescent (seenLoss sparedPairs) (1 / 1000) flow ∧ flow 0 = plainTable sparedPairs (8 / 5) ∧
      Tendsto flow atTop (𝓝 limit) ∧ HasBox limit := by
  have count : #sparedPairs = 216 := by decide +kernel
  have some : sparedPairs.Nonempty := card_pos.mp (by rw [count]; norm_num)
  obtain ⟨flow, limit, descent, start, tends, -, -, box, -⟩ :=
    plainTable_descent_ends (G := ZMod 15) (by rw [ZMod.card]; decide) (step := 5) (by decide)
      (seen := sparedPairs) (by decide +kernel) (by decide +kernel) (height := 8 / 5)
      (decay := 1 / 1000) (by norm_num) (by
        rw [objective_plainTable some, objective_none some, count,
          show Fintype.card (ZMod 15) = 15 from ZMod.card 15]
        have wrong : Real.exp (-(8 / 5 : ℝ) ^ 3) ≤ 1 / 14 := by
          rw [Real.exp_neg, inv_eq_one_div]
          refine one_div_le_one_div_of_le (by norm_num) ?_
          have two : Real.exp ((8 / 5 : ℝ) ^ 3) = Real.exp ((8 / 5) ^ 3 / 2) ^ 2 := by
            rw [← Real.exp_natCast_mul,
              show ((2 : ℕ) : ℝ) * ((8 / 5) ^ 3 / 2) = (8 / 5) ^ 3 by norm_num]
          rw [two]
          have h := Real.quadratic_le_exp_of_nonneg (show (0 : ℝ) ≤ (8 / 5) ^ 3 / 2 by norm_num)
          exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) h 2)
        have logs : Real.log (1 + ((15 : ℕ) - 1) * Real.exp (-(8 / 5) ^ 3)) ≤ 1 := by
          refine (Real.log_le_sub_one_of_pos (by positivity)).trans ?_
          push_cast
          linarith
        have many : 2 < Real.log ((15 : ℕ) : ℝ) := by
          rw [Real.lt_log_iff_exp_lt (by norm_num)]
          have h := pow_lt_pow_left₀ Real.exp_one_lt_d9 (Real.exp_pos 1).le two_ne_zero
          rw [← Real.exp_natCast_mul] at h
          push_cast at h
          rw [mul_one] at h
          exact h.trans (by norm_num)
        push_cast at logs many ⊢
        linarith)
  exact ⟨flow, limit, descent, start, tends, box⟩

end Transformer.TwoBases.TableAtRest
