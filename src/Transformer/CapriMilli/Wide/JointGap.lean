module

public import Transformer.CapriMilli.Wide.JointStage
public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
public import Mathlib.LinearAlgebra.LinearIndependent.Lemmas

/-!
# A much wider Capri-Milli, all weights trained together: how independent the features are

`HasGap gap features` says that every linear combination of the features in which some question has
the coefficient `1` has length at least `gap`: the features of each question lie at the distance
`gap` or more from the span of the features of the others. A positive gap exists exactly when the
features are linearly independent over the questions (`linearIndependent_iff_exists_hasGap`), and
the features of a question can then be read off by a row of length at most `1 / gap`
(`HasGap.exists_readsOff`): the part of its features that is orthogonal to the others, divided by
its squared length.

When all weights train together the gap is a number of the point where the training is, not one of
its start. Two questions with the same row of the stream before the last feed-forward layer have the
same features, and then there is no gap (`not_hasGap_of_eq`).

The definition is chosen here, for the resting points of `CapriMilli.V3` in the real arithmetic of
`CapriMilli.V3.Defs`.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

variable {question unit : Type*} [Fintype question] [Fintype unit]
  {features : question → unit → ℝ} {gap : ℝ} {item : question}

/-- Every combination of the features with the coefficient `1` at some question is at least `gap`
long. -/
def HasGap (gap : ℝ) (features : question → unit → ℝ) : Prop :=
  ∀ item, ∀ coefficients : question → ℝ, coefficients item = 1 →
    gap ≤ ‖∑ other, coefficients other • (WithLp.toLp 2 (features other) : EuclideanSpace ℝ unit)‖

/-- Without a gap the features of some question are within `gap` of a combination of the features of
the others. -/
theorem not_hasGap_iff : ¬ HasGap gap features ↔ ∃ item, ∃ coefficients : question → ℝ,
    coefficients item = 1 ∧ ‖∑ other, coefficients other •
      (WithLp.toLp 2 (features other) : EuclideanSpace ℝ unit)‖ < gap := by
  simp only [HasGap, not_forall, not_le, exists_prop]

omit [Fintype question] in
theorem inner_features (left right : unit → ℝ) :
    inner ℝ (WithLp.toLp 2 left : EuclideanSpace ℝ unit) (WithLp.toLp 2 right) = left ⬝ᵥ right := by
  simp [PiLp.inner_apply, dotProduct, mul_comm]

/-- The features of a question minus their projection on the span of the others, as a combination of
the features with the coefficient `1` at the question. -/
theorem exists_orthogonal_part (features : question → unit → ℝ) (item : question) :
    ∃ coefficients : question → ℝ, coefficients item = 1 ∧ ∀ other ≠ item,
      inner ℝ (∑ each, coefficients each •
        (WithLp.toLp 2 (features each) : EuclideanSpace ℝ unit)) (WithLp.toLp 2 (features other)) =
          (0 : ℝ) := by
  classical
  let points : question → EuclideanSpace ℝ unit := fun each => WithLp.toLp 2 (features each)
  let others : Submodule ℝ (EuclideanSpace ℝ unit) :=
    Submodule.span ℝ (Set.range fun other : {other // other ≠ item} => points other)
  obtain ⟨weights, total⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1
    (others.starProjection_apply_mem (points item))
  refine ⟨fun each => if different : each ≠ item then -weights ⟨each, different⟩ else 1, by simp,
    fun other different => ?_⟩
  have whole : ∑ each, (if different : each ≠ item then -weights ⟨each, different⟩ else 1) •
      points each = points item - others.starProjection (points item) := by
    rw [← total, ← Finset.add_sum_erase _ _ (Finset.mem_univ item), sub_eq_add_neg,
      ← Finset.sum_neg_distrib]
    congr 1
    · simp
    · rw [Finset.sum_subtype (Finset.univ.erase item) (p := fun each => each ≠ item) (by simp)]
      exact Finset.sum_congr rfl fun each _ => by
        rw [dite_eq_left_of_eq_true (eq_true each.2), neg_smul]
  change inner ℝ (∑ each, _ • points each) (points other) = _
  rw [whole]
  exact others.starProjection_inner_eq_zero _ _ (Submodule.subset_span ⟨⟨other, different⟩, rfl⟩)

/-- **The features of a question can be read off** by a row of length at most `1 / gap`. -/
theorem HasGap.exists_readsOff (has : HasGap gap features) (gap_pos : 0 < gap) (item : question) :
    ∃ dual : unit → ℝ, ReadsOff features item dual ∧ dual ⬝ᵥ dual ≤ (1 / gap) ^ 2 := by
  obtain ⟨coefficients, unit_coefficient, orthogonal⟩ := exists_orthogonal_part features item
  set part : EuclideanSpace ℝ unit :=
    ∑ each, coefficients each • WithLp.toLp 2 (features each) with part_eq
  have long : gap ≤ ‖part‖ := has item coefficients unit_coefficient
  have part_pos : 0 < ‖part‖ := gap_pos.trans_le long
  have own : inner ℝ part (WithLp.toLp 2 (features item)) = ‖part‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq]
    nth_rw 3 [part_eq]
    rw [inner_sum, Finset.sum_eq_single item (fun other _ different => by
      rw [inner_smul_right, orthogonal other different, mul_zero])
        fun absent => absurd (Finset.mem_univ _) absent, unit_coefficient, one_smul]
  have pairing (row : unit → ℝ) : ((‖part‖ ^ 2)⁻¹ • WithLp.ofLp part) ⬝ᵥ row =
      (‖part‖ ^ 2)⁻¹ * inner ℝ part (WithLp.toLp 2 row) := by
    rw [smul_dotProduct, smul_eq_mul, ← inner_features]
  refine ⟨(‖part‖ ^ 2)⁻¹ • WithLp.ofLp part, ⟨?_, fun other different => ?_⟩, ?_⟩
  · rw [pairing, own, inv_mul_cancel₀ (by positivity)]
  · rw [pairing, orthogonal other different, mul_zero]
  · have self : inner ℝ part (WithLp.toLp 2 ((‖part‖ ^ 2)⁻¹ • WithLp.ofLp part)) = 1 := by
      rw [WithLp.toLp_smul, inner_smul_right]
      change (‖part‖ ^ 2)⁻¹ * inner ℝ part part = 1
      rw [real_inner_self_eq_norm_sq, inv_mul_cancel₀ (by positivity)]
    rw [pairing, self, mul_one, one_div, inv_pow]
    gcongr

/-- Two questions with the same features leave no gap. -/
theorem not_hasGap_of_eq (gap_pos : 0 < gap) {other : question} (different : other ≠ item)
    (same : features other = features item) : ¬ HasGap gap features := by
  intro has
  obtain ⟨dual, ⟨own, others⟩, -⟩ := has.exists_readsOff gap_pos item
  exact one_ne_zero (own.symm.trans ((congrArg (dual ⬝ᵥ ·) same.symm).trans
    (others other different)))

/-- **A positive gap is linear independence** of the features over the questions. -/
theorem linearIndependent_iff_exists_hasGap [Nonempty question] :
    LinearIndependent ℝ features ↔ ∃ gap > 0, HasGap gap features := by
  constructor
  · intro independent
    choose coefficients unit_coefficient orthogonal using exists_orthogonal_part features
    let part (item : question) : EuclideanSpace ℝ unit :=
      ∑ each, coefficients item each • WithLp.toLp 2 (features each)
    have part_pos (item : question) : 0 < ‖part item‖ := by
      refine norm_pos_iff.2 fun zero => ?_
      have vanish : ∑ each, coefficients item each • features each = 0 := by
        have := congrArg WithLp.ofLp zero
        simpa only [part, WithLp.ofLp_sum, WithLp.ofLp_smul, WithLp.ofLp_zero] using this
      exact one_ne_zero ((unit_coefficient item).symm.trans
        (Fintype.linearIndependent_iff.1 independent _ vanish item))
    obtain ⟨least, smallest⟩ := Finite.exists_min fun item => ‖part item‖
    refine ⟨‖part least‖, part_pos least, fun item others unit_other => (smallest item).trans ?_⟩
    have split : ∑ each, others each • (WithLp.toLp 2 (features each) : EuclideanSpace ℝ unit) =
        part item + ∑ each, (others each - coefficients item each) •
          WithLp.toLp 2 (features each) := by
      simp only [part, ← Finset.sum_add_distrib, ← add_smul, add_sub_cancel]
    have across : inner ℝ (part item) (∑ each, (others each - coefficients item each) •
        (WithLp.toLp 2 (features each) : EuclideanSpace ℝ unit)) = 0 := by
      rw [inner_sum]
      refine Finset.sum_eq_zero fun each _ => ?_
      by_cases own : each = item
      · rw [own, unit_other, unit_coefficient, sub_self, zero_smul, inner_zero_right]
      · rw [inner_smul_right, orthogonal item each own, mul_zero]
    refine le_of_sq_le_sq ?_ (norm_nonneg _)
    rw [split, norm_add_sq_real, across]
    nlinarith [sq_nonneg ‖∑ each, (others each - coefficients item each) •
      (WithLp.toLp 2 (features each) : EuclideanSpace ℝ unit)‖]
  · rintro ⟨gap, gap_pos, has⟩
    refine Fintype.linearIndependent_iff.2 fun weights vanish item => ?_
    obtain ⟨dual, ⟨own, others⟩, -⟩ := has.exists_readsOff gap_pos item
    have total := congrArg (dual ⬝ᵥ ·) vanish
    simp only [dotProduct_sum, dotProduct_smul, dotProduct_zero, smul_eq_mul] at total
    rwa [Finset.sum_eq_single item (fun other _ different => by
      rw [others other different, mul_zero]) fun absent => absurd (Finset.mem_univ _) absent, own,
      mul_one] at total

/-! The witnesses: two questions whose features are the unit rows of two units. -/

theorem hasGap_one : HasGap 1 (fun item unit : Fin 2 => if item = unit then (1 : ℝ) else 0) := by
  intro item coefficients unit_coefficient
  have entry : (∑ other, coefficients other • (WithLp.toLp 2
      (fun unit : Fin 2 => if other = unit then (1 : ℝ) else 0) : EuclideanSpace ℝ (Fin 2))) item =
        1 := by
    fin_cases item <;> simpa using unit_coefficient
  have bound := PiLp.norm_apply_le (∑ other, coefficients other • (WithLp.toLp 2
    (fun unit : Fin 2 => if other = unit then (1 : ℝ) else 0) : EuclideanSpace ℝ (Fin 2))) item
  rwa [entry, norm_one] at bound

example := hasGap_one.exists_readsOff one_pos 0

example := linearIndependent_iff_exists_hasGap.2 ⟨1, one_pos, hasGap_one⟩

example := not_hasGap_of_eq (features := fun _ : Fin 2 => ![(1 : ℝ)]) one_pos (item := 0)
  (other := 1) (by decide) rfl
end Transformer.CapriMilli.Wide
