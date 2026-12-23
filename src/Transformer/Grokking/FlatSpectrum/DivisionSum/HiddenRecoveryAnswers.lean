module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenRecovery
public import Transformer.Grokking.FlatSpectrum.ReadoutChoice

/-!
# Pairs that were never seen: what the recovery of the table gives

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, held-out pairs, and
`review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Theorem G and *Scope*.

Let the seen questions be `PairLearnable`. By `forall_isMinOn_quotientKernel_iff`, among the
matrices equal to the table of the quotients on the seen pairs:

* the matrix of least nuclear norm exists and is the table (`isMinOn_quotientFits_iff`,
  `existsUnique_isMinOn_quotientFits`). Its nuclear norm is `96 = √96 · √96`, the product of the
  lengths of its two factors (`nuclearNorm_quotientKernel`), and every other matrix has a larger
  one (`nuclearNorm_quotientKernel_lt`);
* for an injective character that matrix answers every question, on the hidden pairs too: its
  entry of `(a, b)` is nearer to `χ (q - c)` for the right answer `q` than for any other
  (`isMinOn_quotientFits_answers`).

Pair-learnable questions show at least `191 = 96 + 96 - 1` pairs, the edges of a connected graph
on `96 + 96` vertices (`le_ncard_seenPairs`), and `191` of the `9312` pairs are enough: `(1, b)`
for every `b` and `(a, a)` for every `a`, each with the summand `0` (`pairLearnable_star`,
`ncard_seenPairs_star`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix

local instance fact97HiddenRecoveryAnswers : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The questions `1 / b + 0` for every `b` and `a / a + 0` for every `a ≠ 0`. -/
def starQuestions : Set Question :=
  {question | question.2 = 0 ∧ (question.1.1 = 1 ∨ question.1.1 = (question.1.2 : ZMod 97))}

/-- The questions `1 / b` and `a / a` are pair-learnable: numerator `1` meets every denominator,
numerator `a` meets the denominator `a`, and `a ↦ a` is the permutation. -/
theorem pairLearnable_star : PairLearnable starQuestions := by
  refine ⟨connected_of_rigid (G := ℂ) fun row column vanishes numerator denominator => ?_, 1,
    fun numerator => ⟨0, rfl, .inr rfl⟩⟩
  have first := vanishes (1, denominator) ⟨0, rfl, .inl Units.val_one⟩
  have second := vanishes (1, numerator) ⟨0, rfl, .inl Units.val_one⟩
  have third := vanishes (numerator, numerator) ⟨0, rfl, .inr rfl⟩
  linear_combination first - second + third

/-- **Pair-learnable questions show at least `191` pairs** (`review/flat_spectrum.md`, Scope: "A
rigid pattern is connected, so it has at least `2p − 1` cells"): a connected graph on the `96`
nonzero numerators and the `96` denominators has at least `191` edges. -/
theorem le_ncard_seenPairs {Ω : Set Question} (seen : PairLearnable Ω) :
    191 ≤ (seenPairs Ω).ncard := by
  have edges := card_add_card_le_ncard_add_one_of_connected seen.1
  have units : Nat.card (ZMod 97)ˣ = 96 := by
    rw [Nat.card_eq_fintype_card, ZMod.card_units]
  have cells := Set.ncard_le_ncard_of_injOn (t := seenPairs Ω)
    (s := {cell : (ZMod 97)ˣ × (ZMod 97)ˣ |
      ∃ summand, ((((cell.1 : ZMod 97), cell.2), summand) : Question) ∈ Ω})
    (fun cell : (ZMod 97)ˣ × (ZMod 97)ˣ => (((cell.1 : ZMod 97), cell.2) : Pair))
    (fun _ shown => shown)
    ((Units.val_injective.prodMap Function.injective_id).injOn) (Set.toFinite _)
  rw [units] at edges
  exact Nat.le_of_succ_le_succ (edges.trans (Nat.add_le_add_right cells 1))

example := le_ncard_seenPairs pairLearnable_star

/-- The star shows exactly `191` of the `9312` pairs, so the bound `191` is attained. -/
theorem ncard_seenPairs_star : (seenPairs starQuestions).ncard = 191 := by
  refine le_antisymm ?_ (le_ncard_seenPairs pairLearnable_star)
  have cover : seenPairs starQuestions ⊆
      Set.range (fun denominator : (ZMod 97)ˣ => ((1, denominator) : Pair)) ∪
        (fun denominator : (ZMod 97)ˣ => (((denominator : ZMod 97), denominator) : Pair)) ''
          {1}ᶜ := by
    rintro ⟨numerator, denominator⟩ ⟨summand, -, one | same⟩
    · exact .inl ⟨denominator, Prod.ext one.symm rfl⟩
    · by_cases principal : denominator = 1
      · exact .inl ⟨denominator, Prod.ext (by
          rw [show numerator = (denominator : ZMod 97) from same, principal, Units.val_one]) rfl⟩
      · exact .inr ⟨denominator, principal, Prod.ext same.symm rfl⟩
  have units : Nat.card (ZMod 97)ˣ = 96 := by
    rw [Nat.card_eq_fintype_card, ZMod.card_units]
  have line : (Set.range fun denominator : (ZMod 97)ˣ => ((1, denominator) : Pair)).ncard ≤ 96 := by
    rw [← Set.image_univ, ← units, ← Set.ncard_univ]
    exact Set.ncard_image_le
  have diagonal : ((fun denominator : (ZMod 97)ˣ =>
      (((denominator : ZMod 97), denominator) : Pair)) '' {1}ᶜ).ncard ≤ 95 := by
    refine (Set.ncard_image_le (Set.toFinite _)).trans ?_
    rw [Set.ncard_compl, units, Set.ncard_singleton]
  exact (Set.ncard_le_ncard cover).trans ((Set.ncard_union_le _ _).trans (add_le_add line diagonal))

/-- The table of the quotients has nuclear norm `96 = √96 · √96`. -/
theorem nuclearNorm_quotientKernel (χ : MulChar (ZMod 97) ℂ) :
    nuclearNorm (quotientKernel χ) = 96 := by
  have units : Fintype.card (ZMod 97)ˣ = 96 := ZMod.card_units 97
  have columns : ∑ denominator : (ZMod 97)ˣ, ‖star (χ (denominator : ZMod 97))‖ ^ 2 = 96 := by
    simp [units]
  have rows : ∑ numerator : ZMod 97, ‖χ numerator‖ ^ 2 = 96 := by
    rw [Fintype.sum_eq_add_sum_compl 0, MulChar.map_zero, norm_zero]
    rw [Finset.sum_congr rfl fun numerator nonzero => by
      rw [norm_mulChar_eq_one χ (by simpa using nonzero), one_pow]]
    simp [Finset.card_compl, ZMod.card]
  rw [quotientKernel_eq_vecMulVec, nuclearNorm_vecMulVec, rows, columns]
  exact Real.mul_self_sqrt (by norm_num)

variable {Ω : Set Question}

/-- The table of the quotients fits the seen pairs. -/
lemma quotientKernel_mem_quotientFits (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question) :
    quotientKernel χ ∈ quotientFits χ Ω := fun _ _ => rfl

/-- **On pair-learnable questions a matrix that fits the seen pairs has the least nuclear norm
exactly when it is the table of the quotients** (`review/flat_spectrum.md`, Theorem G). -/
theorem isMinOn_quotientFits_iff (seen : PairLearnable Ω) (χ : MulChar (ZMod 97) ℂ)
    {X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ} (fits : X ∈ quotientFits χ Ω) :
    IsMinOn nuclearNorm (quotientFits χ Ω) X ↔ X = quotientKernel χ :=
  (forall_isMinOn_quotientKernel_iff χ Ω).mpr seen X fits

example (χ : MulChar (ZMod 97) ℂ) : IsMinOn nuclearNorm (quotientFits χ starQuestions)
    (quotientKernel χ) :=
  (isMinOn_quotientFits_iff pairLearnable_star χ (quotientKernel_mem_quotientFits χ _)).mpr rfl

/-- The matrix of least nuclear norm among those that fit the seen pairs exists and is unique. -/
theorem existsUnique_isMinOn_quotientFits (seen : PairLearnable Ω) (χ : MulChar (ZMod 97) ℂ) :
    ∃! X, X ∈ quotientFits χ Ω ∧ IsMinOn nuclearNorm (quotientFits χ Ω) X :=
  ⟨quotientKernel χ, ⟨quotientKernel_mem_quotientFits χ Ω,
    (isMinOn_quotientFits_iff seen χ (quotientKernel_mem_quotientFits χ Ω)).mpr rfl⟩,
    fun _ least => (isMinOn_quotientFits_iff seen χ least.1).mp least.2⟩

example := existsUnique_isMinOn_quotientFits pairLearnable_star 1

/-- Every other matrix that fits the seen pairs has a nuclear norm above `96`. -/
theorem nuclearNorm_quotientKernel_lt (seen : PairLearnable Ω) (χ : MulChar (ZMod 97) ℂ)
    {X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ} (fits : X ∈ quotientFits χ Ω)
    (different : X ≠ quotientKernel χ) : 96 < nuclearNorm X := by
  have table := (isMinOn_quotientFits_iff seen χ (quotientKernel_mem_quotientFits χ Ω)).mpr rfl
  rw [← nuclearNorm_quotientKernel χ]
  refine lt_of_le_of_ne (table fits) fun same => different
    ((isMinOn_quotientFits_iff seen χ fits).mp fun other otherFits => ?_)
  exact same.symm.le.trans (table otherFits)

/-- A nonzero entry at the hidden pair `(0, 1)` alone costs nuclear norm. -/
example (χ : MulChar (ZMod 97) ℂ) :
    96 < nuclearNorm (quotientKernel χ + Matrix.single 0 1 1) := by
  refine nuclearNorm_quotientKernel_lt pairLearnable_star χ ?_ (by
    rw [Ne, add_eq_left]
    exact fun zero => one_ne_zero (α := ℂ) (by simpa using congrFun (congrFun zero 0) 1))
  rintro ⟨numerator, denominator⟩ ⟨summand, -, shown⟩
  have nonzero : numerator ≠ 0 := by
    rcases shown with one | same
    · exact one.trans_ne one_ne_zero
    · exact same.trans_ne denominator.ne_zero
  rw [Matrix.add_apply, Matrix.single_apply_of_row_ne nonzero.symm, add_zero]

/-- **The matrix of least nuclear norm answers every question, on hidden pairs too**: for an
injective character its entry of the pair is nearer to `χ (q - c)` for the right answer `q` than
for any other candidate. -/
theorem isMinOn_quotientFits_answers (seen : PairLearnable Ω) {χ : MulChar (ZMod 97) ℂ}
    (faithful : Function.Injective χ) {X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ}
    (fits : X ∈ quotientFits χ Ω) (least : IsMinOn nuclearNorm (quotientFits χ Ω) X)
    (question : Question) {q : ZMod 97} (wrong : q ≠ answer question) :
    ‖X question.1.1 question.1.2 - χ (answer question - question.2)‖ <
      ‖X question.1.1 question.1.2 - χ (q - question.2)‖ := by
  rw [(isMinOn_quotientFits_iff seen χ fits).mp least, quotientKernel_eq_target, sub_self,
    norm_zero, norm_pos_iff, sub_ne_zero]
  exact fun same => wrong (sub_left_injective (faithful same)).symm

/-- `2 / 5 + 3` is answered although only the pairs `(1, b)` and `(a, a)` were seen. -/
example : ∃ χ : MulChar (ZMod 97) ℂ,
    ‖quotientKernel χ 2 (ZMod.unitOfCoprime 5 (by decide)) -
        χ (answer ((2, ZMod.unitOfCoprime 5 (by decide)), 3) - 3)‖ <
      ‖quotientKernel χ 2 (ZMod.unitOfCoprime 5 (by decide)) - χ (3 - 3)‖ := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  have fits := quotientKernel_mem_quotientFits χ starQuestions
  exact ⟨χ, isMinOn_quotientFits_answers pairLearnable_star faithful fits
    ((isMinOn_quotientFits_iff pairLearnable_star χ fits).mpr rfl)
    ((2, ZMod.unitOfCoprime 5 (by decide)), 3) (by
      rw [Ne, eq_comm, answer, add_eq_right]
      exact div_ne_zero (by decide) (Units.ne_zero _))⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
