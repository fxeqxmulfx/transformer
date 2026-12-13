module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# What eats the clock's lead: the five parts of the scores

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *What eats the clock's lead?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`).

Index the cells and candidates with `a, b, q ≠ 0` by their logarithms `i = log a`, `j = log b`,
`l = log q` in a finite abelian group `G` (`ℤ/96` in the note), so that the label of cell `(i, j)`
is `l = i − j`. The scores `z i j l` have mean `0` over the candidates of each cell (the note
subtracts each cell's mean). They split into five parts (`split`), each found by averaging:
the clock `f d`, the average over the cells at offset `d = i − j − l` (`clock`); the bias `h l`,
the average for one candidate (`bias`); the `a` part, the average along a row less the bias
(`rowPart`); the `b` part, down a column less the bias (`colPart`); and the rest.

* The lift of the label by the bias, the `a` part, the `b` part and the rest sums to `0` over the
  whole table (`sum_lift_bias`, `sum_lift_rowPart`, `sum_lift_colPart`, `sum_lift_rest`), so the
  training cells' lift is the held-out cells' loss, for any split of the cells (`lift_balance`).
* For every `d ≠ 0` the clock's lead `f 0 − f d` is at least the mean cell margin
  (`mean_margin_le_clock`); if every cell is right, the clock is right (`clock_lt_of_forall`).
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The clock: `f d = (1/n²) Σ_{i,j} z i j (i − j − d)`, `n = |G|`. -/
noncomputable def clock (z : G → G → G → ℝ) (d : G) : ℝ :=
  (∑ i, ∑ j, z i j (i - j - d)) / (Fintype.card G : ℝ) ^ 2

/-- The bias: `h l = (1/n²) Σ_{i,j} z i j l`. -/
noncomputable def bias (z : G → G → G → ℝ) (l : G) : ℝ :=
  (∑ i, ∑ j, z i j l) / (Fintype.card G : ℝ) ^ 2

/-- The `a` part: the average along row `i` less the bias. -/
noncomputable def rowPart (z : G → G → G → ℝ) (i l : G) : ℝ :=
  (∑ j, z i j l) / (Fintype.card G : ℝ) - bias z l

/-- The `b` part: the average down column `j` less the bias. -/
noncomputable def colPart (z : G → G → G → ℝ) (j l : G) : ℝ :=
  (∑ i, z i j l) / (Fintype.card G : ℝ) - bias z l

/-- The rest: what the other four parts leave. -/
noncomputable def rest (z : G → G → G → ℝ) (i j l : G) : ℝ :=
  z i j l - clock z (i - j - l) - bias z l - rowPart z i l - colPart z j l

/-- The scores are the sum of the five parts. -/
theorem split (z : G → G → G → ℝ) (i j l : G) :
    z i j l = clock z (i - j - l) + bias z l + rowPart z i l + colPart z j l + rest z i j l := by
  rw [rest]
  ring

lemma card_ne_zero : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero

lemma card_sq_pos : 0 < (Fintype.card G : ℝ) ^ 2 := by
  have : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  positivity

omit [AddCommGroup G] in
/-- Summing the scores of every cell over the candidates gives 0. -/
lemma sum_cells {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) :
    ∑ l, ∑ i, ∑ j, z i j l = 0 := by
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_eq_zero fun j _ => hz i j

omit [AddCommGroup G] in
lemma sum_bias {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) : ∑ l, bias z l = 0 := by
  simp only [bias, ← Finset.sum_div, sum_cells hz, zero_div]

omit [AddCommGroup G] in
lemma sum_rowPart {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) (i : G) :
    ∑ l, rowPart z i l = 0 := by
  simp only [rowPart, Finset.sum_sub_distrib, sum_bias hz, ← Finset.sum_div, sub_zero]
  rw [Finset.sum_comm]
  simp only [hz, Finset.sum_const_zero, zero_div]

omit [AddCommGroup G] in
lemma sum_colPart {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) (j : G) :
    ∑ l, colPart z j l = 0 := by
  simp only [colPart, Finset.sum_sub_distrib, sum_bias hz, ← Finset.sum_div, sub_zero]
  rw [Finset.sum_comm]
  simp only [hz, Finset.sum_const_zero, zero_div]

/-- Summing a function of the label `i − j` along a row is summing it over all candidates. -/
lemma sum_sub_left (F : G → ℝ) (i : G) : ∑ j, F (i - j) = ∑ l, F l :=
  (Equiv.subLeft i).sum_comp F

/-- **The bias lifts the labels by 0 in total.** -/
theorem sum_lift_bias {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) :
    ∑ i, ∑ j, bias z (i - j) = 0 := by
  simp [sum_sub_left (bias z), sum_bias hz]

/-- **The `a` part lifts the labels by 0 in total**: along row `i` the label `i − j` runs over
every candidate once. -/
theorem sum_lift_rowPart {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) :
    ∑ i, ∑ j, rowPart z i (i - j) = 0 := by
  simp [sum_sub_left (rowPart z _), sum_rowPart hz]

/-- **The `b` part lifts the labels by 0 in total**: down column `j` the label `i − j` runs over
every candidate once. -/
theorem sum_lift_colPart {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) :
    ∑ i, ∑ j, colPart z j (i - j) = 0 := by
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun j _ => ?_
  rw [Fintype.sum_equiv (Equiv.subRight j) (fun i => colPart z j (i - j)) (colPart z j)
    (fun _ => rfl)]
  exact sum_colPart hz j

/-- **The rest lifts the labels by 0 in total**: its average over the cells at `d = 0` went into
the clock. -/
theorem sum_lift_rest {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) :
    ∑ i, ∑ j, rest z i j (i - j) = 0 := by
  have hclock : ∑ _i : G, ∑ _j : G, clock z 0 = ∑ i, ∑ j, z i j (i - j) := by
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, clock, sub_zero]
    field_simp [card_ne_zero (G := G)]
  have h := congrArg₂ (· - ·) (congrArg₂ (· - ·) (congrArg₂ (· - ·) hclock.symm
    (sum_lift_bias hz)) (sum_lift_rowPart hz)) (sum_lift_colPart hz)
  simp only [sub_zero] at h
  simp only [rest, sub_self, Finset.sum_sub_distrib]
  linarith

/-- **The training lift is the held-out loss**: for any set `T` of training cells, the total lift
of the labels by each of the `a` part, the `b` part and the rest over `T` and over the other
cells add up to 0. -/
theorem lift_balance [DecidableEq G] {z : G → G → G → ℝ} (hz : ∀ i j, ∑ l, z i j l = 0) (T : Finset (G × G)) :
    (∑ c ∈ T, rowPart z c.1 (c.1 - c.2)) + ∑ c ∈ Tᶜ, rowPart z c.1 (c.1 - c.2) = 0 ∧
    (∑ c ∈ T, colPart z c.2 (c.1 - c.2)) + ∑ c ∈ Tᶜ, colPart z c.2 (c.1 - c.2) = 0 ∧
    (∑ c ∈ T, rest z c.1 c.2 (c.1 - c.2)) + ∑ c ∈ Tᶜ, rest z c.1 c.2 (c.1 - c.2) = 0 := by
  simp only [Finset.sum_add_sum_compl, ← Finset.univ_product_univ, Finset.sum_product]
  exact ⟨sum_lift_rowPart hz, sum_lift_colPart hz, sum_lift_rest hz⟩

/-- **The clock's lead bounds the mean margin**: if `m i j` is at most the label's lead over every
other candidate of cell `(i, j)`, then for every `d ≠ 0` the mean of `m` is at most
`f 0 − f d`. -/
theorem mean_margin_le_clock {z : G → G → G → ℝ} {m : G → G → ℝ}
    (hm : ∀ i j l, l ≠ i - j → m i j ≤ z i j (i - j) - z i j l) {d : G} (hd : d ≠ 0) :
    (∑ i, ∑ j, m i j) / (Fintype.card G : ℝ) ^ 2 ≤ clock z 0 - clock z d := by
  rw [clock, clock, ← sub_div]
  refine div_le_div_of_nonneg_right ?_ card_sq_pos.le
  simp only [sub_zero, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hm i j _ ?_
  intro h
  exact hd (by simpa using congrArg (i - j - ·) h)

/-- **If every cell is right, the clock is right**: every label strictly ahead on every cell
makes `f d < f 0` for every `d ≠ 0`. -/
theorem clock_lt_of_forall {z : G → G → G → ℝ} (h : ∀ i j l, l ≠ i - j → z i j l < z i j (i - j))
    {d : G} (hd : d ≠ 0) : clock z d < clock z 0 := by
  rw [clock, clock]
  refine div_lt_div_of_pos_right ?_ card_sq_pos
  simp only [sub_zero]
  refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ =>
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun j _ => h i j _ ?_
  intro hij
  exact hd (by simpa using congrArg (i - j - ·) hij)

/-- A two-candidate table on `Fin 2`: `+1` at the label, `−1` elsewhere. -/
def signTable (i j l : Fin 2) : ℝ := if l = i - j then 1 else -1

lemma signTable_mean (i j : Fin 2) : ∑ l, signTable i j l = 0 := by
  fin_cases i <;> fin_cases j <;> simp [signTable, Fin.sum_univ_two, show (-1 : Fin 2) = 1 from rfl]

example := lift_balance signTable_mean {(0, 0)}

example := mean_margin_le_clock (z := signTable) (m := fun _ _ => 2)
  (fun i j l hl => by simp [signTable, hl]; norm_num) (d := 1) (by decide)

example := clock_lt_of_forall (z := signTable)
  (fun i j l hl => by simp [signTable, hl]) (d := 1) (by decide)

end Transformer.DirichletClocks
