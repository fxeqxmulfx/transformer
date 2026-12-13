module

public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Transformer.Grokking.FlatSpectrum.Training.Defs

/-!
# The penalty of AdamW with `ε > 0`

Source: `review/flat_spectrum.md`, items WD13 and WD17. With weight decay `λ > 0` and `ε > 0`,
a limit `θ` of AdamW satisfies `λ θ = − g / (|g| + ε)` in every coordinate
(`decay_mul_eq_of_tendsto_adamRun`). Inside the box `λ |θ| < 1` this is `g + ε h'(θ) = 0` for
the penalty

    h(t) = −|t| − log(1 − λ|t|) / λ = λ t²/2 + λ² |t|³/3 + λ³ t⁴/4 + …   (`adamPenalty`),

so a limit is a critical point of `L + ε Σ h`; WD17 checks this rewriting on paper, and it is
not formalized here. Near `0` the penalty is the weight decay `λ t²/2`, and it blows up at the
wall `λ |t| = 1` of the box of Xie and Li.

This file bounds `h` on both sides of `λ t²/2` (`adamPenalty_lower`, `adamPenalty_le`): the
excess is at least `λ² |t|³/3` and at most `λ² |t|³/(1 − λ|t|)`. For a complex matrix the penalty
is summed over the real and imaginary parts of the entries (`matrixPenalty`), the real
coordinates on which AdamW acts, and is at least `λ ½ ‖A‖²`, strictly unless `A = 0`.

Since the excess is cubic, it vanishes when a factor is spread thin (`AdamSpread`), and the
nuclear norm returns as an infimum that is never attained (`AdamNuclear`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {lam t : ℝ}

/-- The penalty `h(t) = −|t| − log(1 − λ|t|)/λ` of one real coordinate,
`review/flat_spectrum.md`, item WD17: a limit of AdamW with weight decay `λ`
and `ε > 0` is a critical point of `L + ε Σ h`. -/
noncomputable def adamPenalty (lam t : ℝ) : ℝ := -|t| - Real.log (1 - lam * |t|) / lam

/-- **The penalty exceeds the weight decay by at least a cubic**: `λ t²/2 + λ² |t|³/3 ≤ h(t)`
inside the box `λ |t| < 1`. -/
theorem adamPenalty_lower (hlam : 0 < lam) (ht : lam * |t| < 1) :
    lam * t ^ 2 / 2 + lam ^ 2 * |t| ^ 3 / 3 ≤ adamPenalty lam t := by
  set x := lam * |t| with hx
  have hx0 : 0 ≤ x := mul_nonneg hlam.le (abs_nonneg t)
  have hsum := Real.hasSum_pow_div_log_of_abs_lt_one (x := x) (by rwa [abs_of_nonneg hx0])
  have key := sum_le_hasSum (Finset.range 3) (fun i _ => by positivity) hsum
  simp only [Finset.sum_range_succ, Finset.sum_range_zero] at key
  norm_num at key
  rw [adamPenalty, ← sq_abs t]
  have : -|t| - Real.log (1 - x) / lam = (-Real.log (1 - x) - x) / lam := by
    rw [hx]; field_simp; ring
  rw [this, le_div_iff₀ hlam]
  nlinarith [key]

/-- **The penalty exceeds the weight decay by at most** `λ² |t|³/(1 − λ|t|)` inside the box. -/
theorem adamPenalty_le (hlam : 0 < lam) (ht : lam * |t| < 1) :
    adamPenalty lam t ≤ lam * t ^ 2 / 2 + lam ^ 2 * |t| ^ 3 / (1 - lam * |t|) := by
  set x := lam * |t| with hx
  have hx0 : 0 ≤ x := mul_nonneg hlam.le (abs_nonneg t)
  have hax : |x| = x := abs_of_nonneg hx0
  have key := Real.abs_log_sub_add_sum_range_le (x := x) (by rwa [hax]) 2
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, hax] at key
  norm_num at key
  have key' := (abs_le.mp key).1
  have h1x : 0 < 1 - x := by linarith
  rw [adamPenalty, ← sq_abs t]
  have : -|t| - Real.log (1 - x) / lam = (-Real.log (1 - x) - x) / lam := by
    rw [hx]; field_simp; ring
  rw [this, div_le_iff₀ hlam]
  have e : lam ^ 2 * |t| ^ 3 / (1 - x) * lam = x ^ 3 / (1 - x) := by rw [hx]; ring
  nlinarith [key', e]

/-- At `λ = 1` and `t = ½`: the penalty `log 2 − ½` lies between `1/8 + 1/24` and `3/8`. -/
example := adamPenalty_lower (lam := 1) (t := 1 / 2) one_pos (by norm_num)

example := adamPenalty_le (lam := 1) (t := 1 / 2) one_pos (by norm_num)

/-- **The penalty of an entry**: `λ ‖z‖²/2 ≤ h(Re z) + h(Im z)`, strictly unless `z = 0`. -/
theorem mul_norm_sq_div_two_le (hlam : 0 < lam) {z : ℂ} (hre : lam * |z.re| < 1)
    (him : lam * |z.im| < 1) :
    lam * ‖z‖ ^ 2 / 2 ≤ adamPenalty lam z.re + adamPenalty lam z.im ∧
      (z ≠ 0 → lam * ‖z‖ ^ 2 / 2 < adamPenalty lam z.re + adamPenalty lam z.im) := by
  have h1 := adamPenalty_lower hlam hre
  have h2 := adamPenalty_lower hlam him
  have hn : ‖z‖ ^ 2 = z.re ^ 2 + z.im ^ 2 := by rw [Complex.sq_norm, Complex.normSq_apply]; ring
  have c1 : 0 ≤ lam ^ 2 * |z.re| ^ 3 / 3 := by positivity
  have c2 : 0 ≤ lam ^ 2 * |z.im| ^ 3 / 3 := by positivity
  refine ⟨by rw [hn]; linarith, fun hz => ?_⟩
  have hpos : 0 < lam ^ 2 * |z.re| ^ 3 / 3 + lam ^ 2 * |z.im| ^ 3 / 3 := by
    by_cases h : z.re = 0
    · have : z.im ≠ 0 := fun h' => hz (Complex.ext h h')
      have : 0 < |z.im| := abs_pos.mpr this
      positivity
    · have : 0 < |z.re| := abs_pos.mpr h
      positivity
  rw [hn]; linarith

example := mul_norm_sq_div_two_le (lam := 1) (z := 1 / 2) one_pos (by norm_num) (by norm_num)

/-- Every real coordinate of `A`, the real and the imaginary part of each entry, lies in the
open box `λ |·| < 1`, where every limit of AdamW with weight decay `λ` lies
(`abs_decay_mul_lt_one_of_tendsto_adamRun`). -/
def InBox (lam : ℝ) (A : Matrix m k ℂ) : Prop :=
  ∀ i j, lam * |(A i j).re| < 1 ∧ lam * |(A i j).im| < 1

/-- The penalty `Σ h` of a complex matrix, over the real and imaginary parts of its entries. -/
noncomputable def matrixPenalty (lam : ℝ) (A : Matrix m k ℂ) : ℝ :=
  ∑ i, ∑ j, (adamPenalty lam (A i j).re + adamPenalty lam (A i j).im)

/-- **The penalty of a matrix is at least its weight decay** `λ ½ ‖A‖²` inside the box. -/
theorem mul_frobeniusSq_div_two_le (hlam : 0 < lam) {A : Matrix m k ℂ} (hA : InBox lam A) :
    lam * frobeniusSq A / 2 ≤ matrixPenalty lam A := by
  rw [frobeniusSq, Finset.mul_sum, Finset.sum_div, matrixPenalty]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum, Finset.sum_div]
  exact Finset.sum_le_sum fun j _ => (mul_norm_sq_div_two_le hlam (hA i j).1 (hA i j).2).1

/-- **Strictly, unless `A = 0`.** -/
theorem mul_frobeniusSq_div_two_lt (hlam : 0 < lam) {A : Matrix m k ℂ} (hA : InBox lam A)
    (h0 : A ≠ 0) : lam * frobeniusSq A / 2 < matrixPenalty lam A := by
  obtain ⟨i, j, hij⟩ : ∃ i j, A i j ≠ 0 := by
    by_contra! h
    exact h0 (Matrix.ext h)
  rw [frobeniusSq, Finset.mul_sum, Finset.sum_div, matrixPenalty]
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i, Finset.mem_univ _, ?_⟩
  · rw [Finset.mul_sum, Finset.sum_div]
    exact Finset.sum_le_sum fun j _ => (mul_norm_sq_div_two_le hlam (hA i j).1 (hA i j).2).1
  · rw [Finset.mul_sum, Finset.sum_div]
    refine Finset.sum_lt_sum (fun j _ => ?_) ⟨j, Finset.mem_univ _, ?_⟩
    · exact (mul_norm_sq_div_two_le hlam (hA i j).1 (hA i j).2).1
    · exact (mul_norm_sq_div_two_le hlam (hA i j).1 (hA i j).2).2 hij

example := mul_frobeniusSq_div_two_lt (lam := 1)
  (A := Matrix.of fun (_ : Fin 1) (_ : Fin 1) => (1 / 2 : ℂ)) one_pos
  (fun _ _ => by norm_num) fun h => by
    have := congrFun (congrFun h 0) 0
    norm_num at this

end Transformer.Grokking.FlatSpectrum.Training
