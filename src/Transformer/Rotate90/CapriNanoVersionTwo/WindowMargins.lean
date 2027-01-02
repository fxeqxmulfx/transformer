module

public import Transformer.Rotate90.CapriNanoVersionTwo.ScoreVariation
public import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# A whole set of solutions under temporal averaging

Source `experiments/capri_nano/solution_set.md`, §4, equations (9)–(11).
A different epoch may witness each comparison inside each window.
The theorem never chooses a single target weight or a limiting table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {Comparison : Type*}

/-- Solution set note, (9). All strict comparisons share a positive
reserve at every sufficiently late state. -/
def sustainedMargin (gap : ℕ → Comparison → ℝ) : Prop :=
  ∃ reserve : ℝ, 0 < reserve ∧ ∀ᶠ epoch in atTop, ∀ comparison, reserve ≤ gap epoch comparison

/-- Solution set note, (9). The score differences of a temporal mean
equal the means of the individual differences. A span counts steps,
so the window has one more state than its span. -/
noncomputable def windowMargin (span : ℕ) (gap : ℕ → Comparison → ℝ)
    (epoch : ℕ) (comparison : Comparison) : ℝ :=
  (∑ lag : Fin (span + 1), gap (epoch + lag.val) comparison) / ((span + 1 : ℕ) : ℝ)

/-- Solution set note, (10). A uniform reserve at every state is
preserved by every fixed temporal mean. -/
theorem sustainedWindowMargin {gap : ℕ → Comparison → ℝ}
    (held : sustainedMargin gap) (span : ℕ) :
    sustainedMargin (windowMargin span gap) := by
  obtain ⟨reserve, positive, late⟩ := held
  obtain ⟨start, onward⟩ := eventually_atTop.mp late
  refine ⟨reserve, positive, eventually_atTop.mpr ⟨start, ?_⟩⟩
  intro epoch later comparison
  have bound := Finset.sum_le_sum (s := Finset.univ) (f := fun _ : Fin (span + 1) => reserve)
    (g := fun lag => gap (epoch + lag.val) comparison)
    (fun lag _ => onward (epoch + lag.val) (by omega) comparison)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm] at bound
  exact (le_div_iff₀ (Nat.cast_pos.mpr (Nat.succ_pos span))).mpr bound

example : sustainedMargin (windowMargin 3 (fun _ (_ : ℕ) => (2 : ℝ))) :=
  sustainedWindowMargin ⟨1, by norm_num, Eventually.of_forall fun _ _ => by norm_num⟩ 3

/-- Solution set note, (10). An average above a threshold supplies
a witness time for this comparison only. -/
theorem windowMarginWitness {span epoch : ℕ} {gap : ℕ → Comparison → ℝ}
    {comparison : Comparison} {reserve : ℝ}
    (bound : reserve ≤ windowMargin span gap epoch comparison) :
    ∃ lag : Fin (span + 1), reserve ≤ gap (epoch + lag.val) comparison := by
  have total : ∑ _ : Fin (span + 1), reserve ≤
      ∑ lag : Fin (span + 1), gap (epoch + lag.val) comparison := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
    exact (le_div_iff₀ (Nat.cast_pos.mpr (Nat.succ_pos span))).mp bound
  obtain ⟨lag, _, witness⟩ := Finset.exists_le_of_sum_le Finset.univ_nonempty total
  exact ⟨lag, witness⟩

example : ∃ lag : Fin 2, (1 : ℝ) ≤ ((0 + lag.val : ℕ) : ℝ) * 2 :=
  windowMarginWitness (gap := fun epoch _ => (epoch : ℝ) * 2) (comparison := ())
    (span := 1) (epoch := 0) (by
      change 1 ≤ (∑ lag : Fin 2, (((0 + lag.val : ℕ) : ℝ) * 2)) / ((2 : ℕ) : ℝ)
      rw [Fin.sum_univ_two]
      norm_num)

variable [Finite Comparison]

/-- Solution set note, (10). With vanishing variation on every fixed
lag, even one favorable time per comparison in each late window
suffices. All comparisons then hold simultaneously at each late epoch. -/
theorem sustainedMarginFromVisits {gap : ℕ → Comparison → ℝ}
    (slow : ∀ comparison lag, Tendsto (fun epoch =>
      gap (epoch + lag) comparison - gap epoch comparison) atTop (𝓝 0))
    {span : ℕ} {reserve : ℝ} (positive : 0 < reserve)
    (visits : ∀ᶠ epoch in atTop, ∀ comparison,
      ∃ lag : Fin (span + 1), reserve ≤ gap (epoch + lag.val) comparison) :
    sustainedMargin gap := by
  have close : ∀ᶠ epoch in atTop, ∀ comparison, ∀ lag : Fin (span + 1),
      gap (epoch + lag.val) comparison - gap epoch comparison < reserve / 2 := by
    refine eventually_all.mpr fun comparison => eventually_all.mpr fun lag => ?_
    exact (slow comparison lag.val).eventually_lt_const (half_pos positive)
  refine ⟨reserve / 2, half_pos positive, (visits.and close).mono ?_⟩
  intro epoch estimates comparison
  obtain ⟨lag, witness⟩ := estimates.1 comparison
  linarith only [witness, estimates.2 comparison lag]

example : sustainedMargin (fun _ (_ : Bool) => (2 : ℝ)) :=
  sustainedMarginFromVisits (span := 3) (reserve := 1)
    (fun _ _ => by simp only [sub_self]; exact tendsto_const_nhds)
    (by norm_num) (Eventually.of_forall fun _ _ => ⟨2, by norm_num⟩)

/-- Solution set note, (11). Averaging any fixed number of states
preserves the existence of a sustained margin under slow variation. -/
theorem sustainedWindowEquivalence {gap : ℕ → Comparison → ℝ}
    (slow : ∀ comparison lag, Tendsto (fun epoch =>
      gap (epoch + lag) comparison - gap epoch comparison) atTop (𝓝 0))
    (span : ℕ) : sustainedMargin (windowMargin span gap) ↔ sustainedMargin gap := by
  refine ⟨?_, fun held => sustainedWindowMargin held span⟩
  rintro ⟨reserve, enough, successful⟩
  exact sustainedMarginFromVisits (span := span) slow enough
    (successful.mono fun _ state comparison => windowMarginWitness (state comparison))

example (span : ℕ) :
    sustainedMargin (windowMargin span (fun _ (choice : Bool) => if choice then 1 else 2)) ↔
      sustainedMargin (fun _ (choice : Bool) => if choice then 1 else 2) := by
  apply sustainedWindowEquivalence
  intro comparison lag
  simp only [sub_self]
  exact tendsto_const_nhds

/-- Solution set note, (11). For the unchanged full-gradient addition
model, a positive uniform late margin on any fixed moving mean is
equivalent to a positive uniform late margin on the original network.
The existence of either such margin is the remaining premise to prove. -/
theorem additionSmallRateWindowEquivalence :
    ∃ threshold : ℝ, 0 < threshold ∧ ∀ rate : ℝ, 0 < rate → rate ≤ threshold →
      ∀ training initial,
        let trajectory := additionFixedIterate rate training initial
        let gap := fun epoch comparison => additionComparisonMargin comparison (trajectory epoch)
        Tendsto (additionFixedGradient rate training initial) atTop (𝓝 0) ∧
        ∀ span, sustainedMargin (windowMargin span gap) ↔ sustainedMargin gap := by
  obtain ⟨threshold, positive, variation⟩ := additionSmallRateVariation
  refine ⟨threshold, positive, ?_⟩
  intro rate step small training initial trajectory gap
  obtain ⟨stationary, slow⟩ := variation rate step small training initial
  exact ⟨stationary, sustainedWindowEquivalence slow⟩

end Transformer.Rotate90.CapriNanoVersionTwo
