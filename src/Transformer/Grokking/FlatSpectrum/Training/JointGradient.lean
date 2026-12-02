module

public import Mathlib.Analysis.Calculus.Deriv.Star
public import Transformer.Grokking.FlatSpectrum.Training.JointLoss
public import Transformer.Grokking.FlatSpectrum.Training.Gradient
public import Transformer.Landscape.SaddleAvoidance.Defs

/-!
# The joint step is a gradient step

Source: `review/flat_spectrum.md`, *Joint full-gradient training of an answer code*.
Along a line `(U + tA, V + tB, code + t h)` each coded read
`Re(conj(code q + t h q) ((U + tA)(V + tB)ᴴ)_{ab})` has derivative
`Re(conj(h q) X_{ab}) + Re(conj(code q) (A Vᴴ + U Bᴴ)_{ab})` at `t = 0`, and the
cross-entropy passes it through its softmax. Collecting terms gives the gradient of
`jointLoss` (`hasGradientAt_jointLoss`): the pair `(G V + λ U, Gᴴ U + λ V)` with
`G = |S|⁻¹ ceGrad` on the factors, and `answerCodeGradient + μ code` on the code. These are
the directions that `jointCodeStep` subtracts, so its run is gradient descent on the joint
space (`jointCodeRun_eq_iterate`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology
open Landscape.Neural (crossEntropy sum_exp_pos)
open Geometry (probability)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

variable {m n k C : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype C]
  [DecidableEq m] [DecidableEq n] [DecidableEq C]

omit [Fintype C] [DecidableEq C] in
/-- The chain rule for the cross-entropy: logits moving at the rates `z'` change it at the
rate `Σ_q p_q z'_q − z'_y`. -/
lemma hasDerivAt_crossEntropy_of [Fintype C] {z : ℝ → C → ℝ} {z' : C → ℝ} {t : ℝ}
    (hz : ∀ q, HasDerivAt (fun s => z s q) (z' q) t) (y : C) :
    HasDerivAt (fun s => crossEntropy (z s) y) (∑ q, probability (z t) q * z' q - z' y) t := by
  have hsum : HasDerivAt (fun s => ∑ q, Real.exp (z s q)) (∑ q, Real.exp (z t q) * z' q) t :=
    HasDerivAt.fun_sum fun q _ => (hz q).exp
  refine ((hsum.log (sum_exp_pos (z t) y).ne').fun_sub (hz y)).congr_deriv ?_
  simp only [probability, Finset.sum_div, div_mul_eq_mul_div]

/-- `t ↦ Re(conj(c + t h) (x + t (d + t e)))` has derivative `Re(conj h x) + Re(conj c d)`
at `0`. -/
lemma hasDerivAt_re_star_mul (c h x d e : ℂ) :
    HasDerivAt (fun t : ℝ => (star (c + t • h) * (x + t • (d + t • e))).re)
      ((star h * x).re + (star c * d).re) 0 := by
  have h1 : HasDerivAt (fun t : ℝ => star (c + t • h)) (star h) 0 := by
    simpa using (((hasDerivAt_id (0 : ℝ)).smul_const h).const_add c).star
  have h2 : HasDerivAt (fun t : ℝ => x + t • (d + t • e)) d 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul
      (((hasDerivAt_id (0 : ℝ)).smul_const e).const_add d)).const_add x
  have h3 := Complex.reCLM.hasFDerivAt.comp_hasDerivAt (0 : ℝ) (h1.fun_mul h2)
  simp only [Function.comp_def, Complex.reCLM_apply] at h3
  refine h3.congr_deriv ?_
  simp only [zero_smul, add_zero, Complex.add_re]

omit [Fintype C] [DecidableEq C] in
/-- `Re(conj a b) = Re(conj b a)`. -/
lemma re_star_mul_comm (a b : ℂ) : (star a * b).re = (star b * a).re := by
  simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

/-- The answer-code gradient with the softmax written through `offsetLogits`. -/
lemma answerCodeGradient_eq (observed : Finset (m × n)) (label : m × n → C) (code : C → ℂ)
    (X : Matrix m n ℂ) (q : C) :
    answerCodeGradient observed label code X q = (observed.card : ℝ)⁻¹ • ∑ cell ∈ observed,
      (probability (offsetLogits code 0 X cell) q - if label cell = q then 1 else 0) •
        X cell.1 cell.2 := by
  simp only [answerCodeGradient, offsetLogits_zero]

/-- The pairing of the answer-code gradient with a code direction `h`. -/
lemma sum_re_star_answerCodeGradient (observed : Finset (m × n)) (label : m × n → C)
    (code h : C → ℂ) (X : Matrix m n ℂ) :
    ∑ q, (star (answerCodeGradient observed label code X q) * h q).re =
      (∑ cell ∈ observed, (∑ q, probability (offsetLogits code 0 X cell) q *
        (star (h q) * X cell.1 cell.2).re - (star (h (label cell)) * X cell.1 cell.2).re)) /
          observed.card := by
  simp only [answerCodeGradient_eq, star_smul, star_trivial, star_sum, smul_mul_assoc,
    Finset.sum_mul, Complex.smul_re, Complex.re_sum, smul_eq_mul, ← Finset.mul_sum]
  rw [Finset.sum_comm, div_eq_inv_mul]
  congr 1
  refine Finset.sum_congr rfl fun cell _ => ?_
  simp only [sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true, re_star_mul_comm (X cell.1 cell.2)]

/-- **The coded cross-entropy along a line of factors and codes.** -/
theorem hasDerivAt_codedCrossEntropy_line (observed : Finset (m × n)) (label : m × n → C)
    (code h : C → ℂ) (U A : Matrix m k ℂ) (V B : Matrix n k ℂ) :
    HasDerivAt (fun t : ℝ => codedCrossEntropy observed label (code + t • h)
        ((U + t • A) * (V + t • B)ᴴ))
      (pairing ((observed.card : ℝ)⁻¹ • ceGrad (fun cell : observed => codedProbe code cell.val)
          (fun cell => label cell.val) (U * Vᴴ)) (A * Vᴴ + U * Bᴴ) +
        ∑ q, (star (answerCodeGradient observed label code (U * Vᴴ) q) * h q).re) 0 := by
  have hread (cell : m × n) (q : C) : HasDerivAt (fun t : ℝ =>
      offsetLogits (code + t • h) 0 ((U + t • A) * (V + t • B)ᴴ) cell q)
      ((star (h q) * (U * Vᴴ) cell.1 cell.2).re +
        (star (code q) * (A * Vᴴ + U * Bᴴ) cell.1 cell.2).re) 0 := by
    simp only [offsetLogits, add_smul_mul_conjTranspose, Pi.zero_apply, zero_add, Pi.add_apply,
      Pi.smul_apply, Matrix.add_apply, Matrix.smul_apply]
    exact hasDerivAt_re_star_mul _ _ _ _ _
  simp only [codedCrossEntropy_eq_offsetLoss, offsetLoss]
  refine ((HasDerivAt.fun_sum fun cell (_ : cell ∈ observed) =>
    hasDerivAt_crossEntropy_of (hread cell) (label cell)).div_const _).congr_deriv ?_
  rw [ceGrad_eq_offsetGradient, pairing_offsetGradient, sum_re_star_answerCodeGradient,
    ← add_div, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun cell _ => ?_
  simp only [zero_smul, add_zero, mul_add, Finset.sum_add_distrib]
  ring

end Transformer.Grokking.FlatSpectrum.Training
