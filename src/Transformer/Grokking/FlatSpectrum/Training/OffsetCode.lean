module

public import Transformer.Grokking.FlatSpectrum.Training.JointAnswerCode
public import Transformer.Grokking.FlatSpectrum.Training.Logits
public import Transformer.Grokking.FlatSpectrum.Training.CrossEntropyBounds

/-!
# A coded product read beside fixed scores

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 3. A product
`X` written into one adjacent pair before the tied readout adds `Re(conj(code q) X a b)` to
the score of class `q` at the cell `(a, b)`. The rest of the network supplies a fixed score
`offset (a, b) q`. With the code and the offset held fixed, the mean cross-entropy on the
observed cells is convex in `X` (`offsetLoss_first_order`), its gradient is continuous in the
code, the offset and `X` together (`continuous_offsetGradient`), and it is bounded by twice
the largest code (`frobeniusSq_offsetGradient_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix
open Landscape.Neural (crossEntropy sum_exp_pos)
open Geometry (probability probability_pos sum_probability)

variable {m n C : Type*} [Fintype m] [Fintype n] [Fintype C] [DecidableEq m] [DecidableEq n]
  [DecidableEq C]

/-- The score of class `q` at a cell: the fixed score plus the coded read of the product. -/
noncomputable def offsetLogits (code : C → ℂ) (offset : m × n → C → ℝ) (X : Matrix m n ℂ)
    (cell : m × n) (q : C) : ℝ :=
  offset cell q + (star (code q) * X cell.1 cell.2).re

/-- The mean cross-entropy of these scores on the observed cells. -/
noncomputable def offsetLoss (observed : Finset (m × n)) (label : m × n → C) (code : C → ℂ)
    (offset : m × n → C → ℝ) (X : Matrix m n ℂ) : ℝ :=
  (∑ cell ∈ observed, crossEntropy (offsetLogits code offset X cell) (label cell)) /
    observed.card

/-- The derivative of `offsetLoss` in the product: softmax minus label, read by the code. -/
noncomputable def offsetGradient (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (offset : m × n → C → ℝ) (X : Matrix m n ℂ) : Matrix m n ℂ :=
  (observed.card : ℝ)⁻¹ • ∑ cell ∈ observed, ∑ q : C,
    (probability (offsetLogits code offset X cell) q - if q = label cell then 1 else 0) •
      codedProbe code cell q

omit [Fintype C] [DecidableEq C] in
lemma pairing_codedProbe (code : C → ℂ) (cell : m × n) (q : C) (H : Matrix m n ℂ) :
    pairing (codedProbe code cell q) H = (star (code q) * H cell.1 cell.2).re := by
  rw [codedProbe, pairing_single]
  rfl

/-- `⟨G X, H⟩` is the mean over cells of the softmax mean of the coded reads of `H` minus the
read for the label. -/
lemma pairing_offsetGradient (observed : Finset (m × n)) (label : m × n → C) (code : C → ℂ)
    (offset : m × n → C → ℝ) (X H : Matrix m n ℂ) :
    pairing (offsetGradient observed label code offset X) H =
      (∑ cell ∈ observed, (∑ q, probability (offsetLogits code offset X cell) q *
        (star (code q) * H cell.1 cell.2).re - (star (code (label cell)) *
          H cell.1 cell.2).re)) / observed.card := by
  rw [offsetGradient, pairing_smul_left, pairing_sum_left, div_eq_inv_mul]
  congr 1
  refine Finset.sum_congr rfl fun cell _ => ?_
  rw [pairing_sum_left]
  simp only [pairing_smul_left, pairing_codedProbe, sub_mul, Finset.sum_sub_distrib, ite_mul,
    one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- **The offset cross-entropy is convex in the product**: it satisfies the first-order
inequality with `offsetGradient`, for every code and offset. -/
theorem offsetLoss_first_order (observed : Finset (m × n)) (label : m × n → C) (code : C → ℂ)
    (offset : m × n → C → ℝ) (X Y : Matrix m n ℂ) :
    offsetLoss observed label code offset X +
        pairing (offsetGradient observed label code offset X) (Y - X) ≤
      offsetLoss observed label code offset Y := by
  rw [pairing_offsetGradient, offsetLoss, offsetLoss, ← add_div, ← Finset.sum_add_distrib]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun cell _ => ?_) (Nat.cast_nonneg _)
  have h := crossEntropy_first_order (offsetLogits code offset X cell)
    (offsetLogits code offset Y cell) (label cell)
  have hd (q : C) : offsetLogits code offset Y cell q - offsetLogits code offset X cell q =
      (star (code q) * (Y - X) cell.1 cell.2).re := by
    simp only [offsetLogits, Matrix.sub_apply, mul_sub, Complex.sub_re]
    ring
  simpa only [hd] using h

omit [DecidableEq C] in
/-- A softmax probability is continuous in the logits. -/
lemma continuous_probability (q : C) : Continuous fun z : C → ℝ => probability z q :=
  (Real.continuous_exp.comp (continuous_apply q)).div
    (continuous_finsetSum _ fun j _ => Real.continuous_exp.comp (continuous_apply j))
    fun z => (sum_exp_pos z q).ne'

omit [Fintype m] [Fintype n] in
/-- **The gradient is continuous in the code, the offset and the product together.** -/
theorem continuous_offsetGradient (observed : Finset (m × n)) (label : m × n → C) :
    Continuous fun x : (C → ℂ) × (m × n → C → ℝ) × Matrix m n ℂ =>
      offsetGradient observed label x.1 x.2.1 x.2.2 := by
  have hlog (cell : m × n) : Continuous fun x : (C → ℂ) × (m × n → C → ℝ) × Matrix m n ℂ =>
      offsetLogits x.1 x.2.1 x.2.2 cell := by
    refine continuous_pi fun q => ?_
    simp only [offsetLogits]
    fun_prop
  have hterm (cell : m × n) (q : C) : Continuous fun x : (C → ℂ) × (m × n → C → ℝ) ×
      Matrix m n ℂ => (probability (offsetLogits x.1 x.2.1 x.2.2 cell) q -
        if q = label cell then 1 else 0) • codedProbe x.1 cell q := by
    refine (((continuous_probability q).comp (hlog cell)).sub continuous_const).smul ?_
    refine continuous_matrix fun i j => ?_
    simp only [codedProbe, Matrix.single_apply]
    split_ifs
    · exact (continuous_apply q).comp continuous_fst
    · exact continuous_const
  simp only [offsetGradient]
  exact (continuous_const (y := ((observed.card : ℝ)⁻¹))).smul
    (continuous_finsetSum _ fun cell _ =>
      continuous_finsetSum _ fun q _ => hterm cell q)

/-- The gradient pairs with `H` to at most `2 a ‖H‖` when every code has modulus at most `a`:
for each cell, a softmax mean of coded reads minus one read. -/
lemma abs_pairing_offsetGradient_le (observed : Finset (m × n)) (label : m × n → C)
    {code : C → ℂ} {a : ℝ} (ha : 0 ≤ a) (hcode : ∀ q, ‖code q‖ ≤ a) (offset : m × n → C → ℝ)
    (X H : Matrix m n ℂ) :
    |pairing (offsetGradient observed label code offset X) H| ≤ 2 * a * √(frobeniusSq H) := by
  have hr (q : C) (cell : m × n) :
      |(star (code q) * H cell.1 cell.2).re| ≤ a * √(frobeniusSq H) :=
    calc |(star (code q) * H cell.1 cell.2).re| ≤ ‖star (code q) * H cell.1 cell.2‖ :=
          Complex.abs_re_le_norm _
      _ = ‖code q‖ * ‖H cell.1 cell.2‖ := by rw [norm_mul, norm_star]
      _ ≤ a * √(frobeniusSq H) :=
          mul_le_mul (hcode q) (norm_apply_le_sqrt_frobeniusSq H _ _) (norm_nonneg _) ha
  have hcell : ∀ cell ∈ observed, |∑ q, probability (offsetLogits code offset X cell) q *
      (star (code q) * H cell.1 cell.2).re - (star (code (label cell)) *
        H cell.1 cell.2).re| ≤ 2 * a * √(frobeniusSq H) := by
    intro cell _
    have h1 : |∑ q, probability (offsetLogits code offset X cell) q *
        (star (code q) * H cell.1 cell.2).re| ≤ a * √(frobeniusSq H) :=
      calc _ ≤ ∑ q, |probability (offsetLogits code offset X cell) q *
            (star (code q) * H cell.1 cell.2).re| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ q, probability (offsetLogits code offset X cell) q * (a * √(frobeniusSq H)) :=
            Finset.sum_le_sum fun q _ => by
              rw [abs_mul, abs_of_pos (probability_pos _ q)]
              exact mul_le_mul_of_nonneg_left (hr q cell) (probability_pos _ q).le
        _ = a * √(frobeniusSq H) := by
            rw [← Finset.sum_mul, sum_probability _ (label cell), one_mul]
    have h2 := hr (label cell) cell
    calc _ ≤ _ + _ := abs_sub _ _
      _ ≤ 2 * a * √(frobeniusSq H) := by linarith
  rw [pairing_offsetGradient, abs_div, Nat.abs_cast]
  rcases Nat.eq_zero_or_pos observed.card with h0 | hpos
  · rw [h0, Nat.cast_zero, div_zero]
    positivity
  · rw [div_le_iff₀ (by exact_mod_cast hpos)]
    calc _ ≤ _ := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _cell ∈ observed, 2 * a * √(frobeniusSq H) := Finset.sum_le_sum hcell
      _ = 2 * a * √(frobeniusSq H) * observed.card := by
          rw [Finset.sum_const, nsmul_eq_mul]
          ring

/-- **The gradient is bounded by twice the largest code**: `‖G X‖ ≤ 2 a` at every product and
offset when every code has modulus at most `a`. -/
theorem frobeniusSq_offsetGradient_le (observed : Finset (m × n)) (label : m × n → C)
    {code : C → ℂ} {a : ℝ} (ha : 0 ≤ a) (hcode : ∀ q, ‖code q‖ ≤ a) (offset : m × n → C → ℝ)
    (X : Matrix m n ℂ) :
    frobeniusSq (offsetGradient observed label code offset X) ≤ (2 * a) ^ 2 :=
  frobeniusSq_le_sq_of_le_mul_sqrt ((pairing_self _).ge.trans
    (le_of_abs_le (abs_pairing_offsetGradient_le observed label ha hcode offset X _)))

/-- Unit codes on one observed cell of a `1 × 1` table give a gradient of norm at most `2`. -/
example (offset : Fin 1 × Fin 1 → Fin 2 → ℝ) (X : Matrix (Fin 1) (Fin 1) ℂ) :
    frobeniusSq (offsetGradient {(0, 0)} (fun _ => 0) (fun _ => 1) offset X) ≤ (2 * 1) ^ 2 :=
  frobeniusSq_offsetGradient_le _ _ zero_le_one (fun _ => by simp) offset X

end Transformer.Grokking.FlatSpectrum.Training
