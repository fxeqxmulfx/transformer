module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropyAnswers
public import Transformer.Grokking.FlatSpectrum.Training.UnitBall
public import Transformer.Grokking.FlatSpectrum.WeightedPhases

/-!
# The table of the answers and its margin

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`, read with the code
`ψ` of the additive characters (`review/flat_spectrum.md`, *Training with cross-entropy*, item XE8).

The table `K((a, b), c) = ψ(a / b + c)` has the rank one, so its nuclear norm is its Euclidean norm
`√903264` (`nuclearNorm_answerKernel`, `frobeniusSq_answerKernel`). Whatever questions `seen` are
sampled, `K` shows their labels and has the margin `1 − cos (2π/97)`
(`margin_seen_answerKernel`), so the largest margin of the unit ball is positive
(`maxMargin_seen_pos`).

When every question is seen, closeness of the margin to the largest one is closeness to the
normalized table, with a constant: a product of the unit ball with the margin at least
`(1 − cos (2π/97)) / √903264 − slack` is at squared Euclidean distance at most
`2 · slack · √903264 / (1 − cos (2π/97))` from `K / √903264`
(`frobeniusSq_sub_le_of_margin_seen`). The proof sums the margins over all cells against `K` and
expands a square. With `slack = 0`, the normalized table is the only product of largest margin
(`eq_inv_smul_answerKernel_of_margin_eq`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Transformer.Grokking.FlatSpectrum.Training

/-- The gap `1 − cos (2π/97)` of the code `ψ`: half the squared distance of two neighbours. -/
noncomputable def codeGap : ℝ := 1 - Real.cos (2 * Real.pi / (97 : ℕ))

lemma codeGap_pos : 0 < codeGap := one_sub_cos_two_pi_div_pos (by norm_num)

lemma isMirroredCode_codeGap : IsMirroredCode (ZMod.stdAddChar : ZMod 97 → ℂ) codeGap :=
  isMirroredCode_stdAddChar (by norm_num)

lemma norm_answerKernel_apply (pair : Pair) (summand : ZMod 97) :
    ‖answerKernel pair summand‖ = 1 :=
  AddChar.norm_apply (ZMod.stdAddChar : AddChar (ZMod 97) ℂ) (answer (pair, summand))

/-- **The nuclear norm of the table of the answers** is `√903264`, one unit for each question. -/
theorem nuclearNorm_answerKernel : nuclearNorm answerKernel = √903264 := by
  rw [answerKernel_eq_vecMulVec, nuclearNorm_vecMulVec, ← Real.sqrt_mul (by positivity)]
  simp only [AddChar.norm_apply, one_pow, Finset.sum_const, Finset.card_univ, card_pair,
    ZMod.card, nsmul_eq_mul, mul_one]
  norm_num

lemma frobeniusSq_answerKernel : frobeniusSq answerKernel = 903264 := by
  simp only [frobeniusSq, norm_answerKernel_apply, one_pow, Finset.sum_const, Finset.card_univ,
    card_pair, ZMod.card, nsmul_eq_mul, mul_one]
  norm_num

variable {Sample : Type*} [Fintype Sample] [Nonempty Sample] (seen : Sample → Question)

/-- **The table of the answers has the margin `1 − cos (2π/97)`**, whatever questions are seen. -/
theorem margin_seen_answerKernel :
    margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen) (fun sample => answer (seen sample))
      answerKernel = codeGap := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  exact margin_codeProbe_eq isMirroredCode_codeGap fun sample => rfl

/-- The largest margin of the unit ball is at least that of the normalized table. -/
lemma codeGap_div_le_maxMargin :
    codeGap / √903264 ≤ maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
      fun sample => answer (seen sample) := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  have largest := margin_div_le_maxMargin (A := codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
    (y := fun sample => answer (seen sample)) answerKernel
  rwa [margin_seen_answerKernel, nuclearNorm_answerKernel] at largest

lemma maxMargin_seen_pos :
    0 < maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
      fun sample => answer (seen sample) :=
  (div_pos codeGap_pos (by positivity)).trans_le (codeGap_div_le_maxMargin seen)

/-- The normalized table of the answers has the margin `(1 − cos (2π/97)) / √903264`. -/
lemma margin_inv_smul_answerKernel :
    margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen) (fun sample => answer (seen sample))
      ((nuclearNorm answerKernel)⁻¹ • answerKernel) = codeGap / √903264 := by
  rw [margin_inv_smul, margin_seen_answerKernel, nuclearNorm_answerKernel]

variable {seen} {slack : ℝ} {Z : Matrix Pair (ZMod 97) ℂ}

omit [Nonempty Sample] in
/-- **With every question seen a margin close to the largest is closeness to the table**, with the
constant `2 √903264 / (1 − cos (2π/97))` on the squared Euclidean distance. -/
theorem frobeniusSq_sub_le_of_margin_seen (all_seen : Function.Surjective seen)
    (ball : nuclearNorm Z ≤ 1)
    (margin_ge : codeGap / √903264 - slack ≤
      margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen) (fun sample => answer (seen sample))
        Z) :
    frobeniusSq (Z - (nuclearNorm answerKernel)⁻¹ • answerKernel) ≤
      2 * (slack * √903264 / codeGap) := by
  have gap_pos := codeGap_pos
  have cells := card_mul_margin_codeProbe_le (cell := seen) (K := answerKernel)
    (y := fun sample => answer (seen sample)) isMirroredCode_codeGap (fun sample => rfl) all_seen Z
  rw [card_pair, ZMod.card] at cells
  have total_sq : √903264 * √903264 = 903264 := Real.mul_self_sqrt (by norm_num)
  have total_pos : 0 < √903264 := by positivity
  have euclidean_le : frobeniusSq Z ≤ 1 := (frobeniusSq_le_nuclearNorm_sq Z).trans
    (pow_le_one₀ (nuclearNorm_nonneg Z) ball)
  rw [nuclearNorm_answerKernel, frobeniusSq_sub, frobeniusSq_smul, frobeniusSq_answerKernel,
    pairing_smul_right, pairing_comm]
  generalize √903264 = total at *
  have unit : total⁻¹ ^ 2 * 903264 = 1 := by
    rw [← total_sq]
    field_simp
  have reading : 1 - slack * total / codeGap ≤ total⁻¹ * pairing answerKernel Z := by
    have scaled := (mul_le_mul_of_nonneg_left margin_ge (by norm_num : (0 : ℝ) ≤ 903264)).trans
      (by exact_mod_cast cells)
    rw [inv_mul_eq_div, le_div_iff₀ total_pos]
    refine le_of_mul_le_mul_left (le_of_eq_of_le ?_ scaled) gap_pos
    rw [← total_sq]
    field_simp
  rw [unit]
  linarith

/-- **With every question seen the normalized table is the only product of largest margin**: a
product with `‖Z‖_S1 ≤ 1` and the largest margin is `K / ‖K‖_S1`. -/
theorem eq_inv_smul_answerKernel_of_margin_eq (all_seen : Function.Surjective seen)
    (ball : nuclearNorm Z ≤ 1)
    (largest : margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
      (fun sample => answer (seen sample)) Z =
        maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
          fun sample => answer (seen sample)) :
    Z = (nuclearNorm answerKernel)⁻¹ • answerKernel := by
  have distance_le := frobeniusSq_sub_le_of_margin_seen (slack := 0) all_seen ball (by
    rw [sub_zero, largest]
    exact codeGap_div_le_maxMargin seen)
  rw [zero_mul, zero_div, mul_zero] at distance_le
  exact sub_eq_zero.mp (eq_zero_of_frobeniusSq_eq_zero
    (le_antisymm distance_le (frobeniusSq_nonneg _)))

/-! The witness: every question is seen once, and the product is the normalized table itself. -/

example := margin_seen_answerKernel (id : Question → Question)

example := codeGap_div_le_maxMargin (id : Question → Question)

example := maxMargin_seen_pos (id : Question → Question)

example := margin_inv_smul_answerKernel (id : Question → Question)

example := frobeniusSq_sub_le_of_margin_seen (slack := 0) Function.surjective_id
  (nuclearNorm_inv_smul_le answerKernel) (by
    rw [sub_zero]
    exact (margin_inv_smul_answerKernel (id : Question → Question)).ge)

/-- The largest margin with every question seen is attained at the normalized table alone, so its
value is `(1 − cos (2π/97)) / √903264`. -/
example : maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (id : Question → Question))
    (fun question => answer (id question)) = codeGap / √903264 := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  obtain ⟨Z, ball, largest⟩ := exists_margin_eq_maxMargin
    (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (id : Question → Question))
    fun question => answer (id question)
  rw [← largest, eq_inv_smul_answerKernel_of_margin_eq Function.surjective_id ball largest,
    margin_inv_smul_answerKernel]

end Transformer.Grokking.FlatSpectrum.DivisionSum
