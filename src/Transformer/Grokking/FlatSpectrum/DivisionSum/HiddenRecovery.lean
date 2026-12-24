module

public import Transformer.Grokking.FlatSpectrum.ConnectedRecovery
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenDefs

/-!
# Pairs that were never seen: the table is the only matrix of least nuclear norm

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, held-out pairs, and
`review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Theorem G and its corollary for
vectors of modulus one on their supports.

For a multiplicative character `χ` of `ZMod 97` the quotients form the table
`quotientKernel χ`, with entry `χ (a / b)` for the numerator `a` and the denominator `b ≠ 0`. It
is the product `χ(a) conj χ(b)` (`quotientKernel_eq_vecMulVec`): zero on the row `a = 0`, of
modulus one elsewhere. A seen question `((a, b), c)` with answer `q` gives the entry of `(a, b)`,
since `χ (q - c) = χ (a / b)` (`answer_sub_summand`).

The table is the only matrix of least nuclear norm among those equal to it on the seen pairs
exactly when the seen questions are `PairLearnable` (`forall_isMinOn_quotientKernel_iff`). The
criterion is Theorem G. Its two conditions concern the support of the table alone, the `96`
nonzero numerators against the `96` denominators, and the row `a = 0` needs no seen pair:

* the seen pairs inside the support determine the phases of a rank-one matrix. This is rigidity,
  the same as connectivity of the bipartite graph of the pairs;
* every set of numerators meets at least as many denominators. With entries of modulus one the
  two sides of Theorem G's inequality are numbers of rows and columns, and Hall's theorem turns
  the inequality into the graph of a permutation.

`HiddenRecoveryAnswers` draws the consequences: the table beats every other matrix that fits the
seen pairs, a matrix of least nuclear norm answers the hidden pairs too, and `191` of the `9312`
pairs are enough.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix

local instance fact97HiddenRecovery : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The table of the quotients, `χ (a / b)` for a numerator `a` and a denominator `b ≠ 0`. -/
noncomputable def quotientKernel (χ : MulChar (ZMod 97) ℂ) : Matrix (ZMod 97) (ZMod 97)ˣ ℂ :=
  Matrix.of fun numerator denominator => χ (numerator / (denominator : ZMod 97))

/-- The pairs that were seen with some summand. -/
def seenPairs (Ω : Set Question) : Set Pair := {pair | ∃ summand, (pair, summand) ∈ Ω}

/-- The matrices equal to the table of the quotients on the seen pairs. -/
def quotientFits (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question) :
    Set (Matrix (ZMod 97) (ZMod 97)ˣ ℂ) :=
  {X | ∀ pair ∈ seenPairs Ω, X pair.1 pair.2 = quotientKernel χ pair.1 pair.2}

/-- The answer without the summand is the quotient. -/
lemma answer_sub_summand (question : Question) :
    answer question - question.2 = question.1.1 / (question.1.2 : ZMod 97) :=
  add_sub_cancel_right _ _

/-- The target of a seen question, `χ (q - c)`, is the entry of its pair in the table. -/
lemma quotientKernel_eq_target (χ : MulChar (ZMod 97) ℂ) (question : Question) :
    quotientKernel χ question.1.1 question.1.2 = χ (answer question - question.2) := by
  rw [answer_sub_summand, quotientKernel, of_apply]

/-- A character of `ZMod 97` has modulus one on the denominators. -/
lemma norm_mulChar_unit (χ : MulChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ) :
    ‖χ (denominator : ZMod 97)‖ = 1 :=
  norm_mulChar_eq_one χ denominator.ne_zero

/-- **The table is a product** `χ(a) conj χ(b)`: zero on the row `a = 0`, of modulus one
elsewhere. -/
theorem quotientKernel_eq_vecMulVec (χ : MulChar (ZMod 97) ℂ) : quotientKernel χ =
    vecMulVec (fun numerator => χ numerator)
      (fun denominator : (ZMod 97)ˣ => star (χ (denominator : ZMod 97))) := by
  ext numerator denominator
  have cancel : χ (denominator : ZMod 97) * star (χ (denominator : ZMod 97)) = 1 := by
    rw [Complex.star_def, Complex.mul_conj', norm_mulChar_unit, Complex.ofReal_one, one_pow]
  rw [quotientKernel, of_apply, vecMulVec_apply,
    ← mul_one (χ (numerator / (denominator : ZMod 97))), ← cancel, ← mul_assoc, ← map_mul,
    div_mul_cancel₀ _ denominator.ne_zero]

/-- The nonzero numerators are the support of the first factor. -/
noncomputable def numeratorSupport (χ : MulChar (ZMod 97) ℂ) :
    (ZMod 97)ˣ ≃ {numerator : ZMod 97 // χ numerator ≠ 0} :=
  unitsEquivNeZero.trans
    (Equiv.subtypeEquivRight fun numerator => (mulChar_ne_zero_iff χ numerator).symm)

/-- The denominators are the support of the second factor. -/
noncomputable def denominatorSupport (χ : MulChar (ZMod 97) ℂ) :
    (ZMod 97)ˣ ≃ {denominator : (ZMod 97)ˣ // star (χ (denominator : ZMod 97)) ≠ 0} :=
  (Equiv.subtypeUnivEquiv fun denominator => star_ne_zero.mpr
    ((mulChar_ne_zero_iff χ _).mpr denominator.ne_zero)).symm

/-- **The table is recovered exactly from pair-learnable questions** (`review/flat_spectrum.md`,
Theorem G, corollary for vectors of modulus one on their supports): among the matrices equal to
the table of the quotients on the seen pairs, the matrices of least nuclear norm are the table
alone exactly when the seen pairs connect the nonzero numerators with the denominators and
contain the graph of a permutation. -/
theorem forall_isMinOn_quotientKernel_iff (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question) :
    (∀ X ∈ quotientFits χ Ω,
      (IsMinOn nuclearNorm (quotientFits χ Ω) X ↔ X = quotientKernel χ)) ↔ PairLearnable Ω := by
  have criterion := forall_isMinOn_vecMulVec_iff_equiv_support
    (a := fun numerator => χ numerator)
    (b := fun denominator : (ZMod 97)ˣ => star (χ (denominator : ZMod 97)))
    (fun numerator nonzero =>
      norm_mulChar_eq_one χ ((mulChar_ne_zero_iff χ numerator).mp nonzero))
    (fun denominator _ => (norm_star _).trans (norm_mulChar_unit χ denominator))
    (Nat.card_congr ((numeratorSupport χ).symm.trans (denominatorSupport χ))) (seenPairs Ω)
  rw [← quotientKernel_eq_vecMulVec] at criterion
  refine criterion.trans (and_congr ?_ ?_)
  · refine Iff.trans ?_ (rigid_iff_connected' fun numerator denominator : (ZMod 97)ˣ =>
      ∃ summand, ((((numerator : ZMod 97), denominator), summand) : Question) ∈ Ω)
    refine ⟨fun rigid row column vanishes numerator denominator => ?_,
      fun rigid row column vanishes numerator denominator => ?_⟩
    · have spread := rigid (row ∘ (numeratorSupport χ).symm)
        (column ∘ (denominatorSupport χ).symm) (fun first second seen => by
          obtain ⟨first, rfl⟩ := (numeratorSupport χ).surjective first
          obtain ⟨second, rfl⟩ := (denominatorSupport χ).surjective second
          simpa using vanishes first second seen)
        (numeratorSupport χ numerator) (denominatorSupport χ denominator)
      simpa using spread
    · obtain ⟨numerator, rfl⟩ := (numeratorSupport χ).surjective numerator
      obtain ⟨denominator, rfl⟩ := (denominatorSupport χ).surjective denominator
      exact rigid (row ∘ numeratorSupport χ) (column ∘ denominatorSupport χ)
        (fun first second seen => vanishes _ _ seen) numerator denominator
  · refine ⟨fun ⟨matching, seen⟩ => ⟨(numeratorSupport χ).trans
      (matching.trans (denominatorSupport χ).symm), fun numerator =>
        seen (numeratorSupport χ numerator)⟩, fun ⟨matching, seen⟩ =>
      ⟨(numeratorSupport χ).symm.trans (matching.trans (denominatorSupport χ)), fun first => ?_⟩⟩
    obtain ⟨numerator, rfl⟩ := (numeratorSupport χ).surjective first
    rw [Equiv.trans_apply, Equiv.symm_apply_apply]
    exact seen numerator

end Transformer.Grokking.FlatSpectrum.DivisionSum
