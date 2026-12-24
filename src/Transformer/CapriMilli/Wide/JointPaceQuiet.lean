module

public import Transformer.CapriMilli.Wide.JointPaceTable
public import Transformer.CapriMilli.V3.Division
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs

/-!
# A much wider Capri-Milli, all weights trained together: small starts

Two statements about starts with small variances.

* RMSNorm divides by at least `√eps`, so if the matrices `Out` and those of the values are small,
  the write of the attention is short: its mean square is at most the product of the sums of the
  squares of the two matrices, divided by `eps` (`meanSquare_attentionWrite_le`). This holds for
  all queries, keys, offsets and gains.
* Under the law of the start the squares of any set of the decayed weights add up to `bound` or
  more with a probability of at most the sum of their variances divided by `bound`
  (`initialLaw_sum_sq_le`), by Markov's inequality.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`; `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the law of
the start. The variances are free here.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory
open Transformer.Capri (Channel Head HeadChannel Layer Row rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw)
open Transformer.Landscape.Neural (dense meanSquare meanSquare_nonneg rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The sum of the squares of the matrix of the values of a block. -/
def valueSquares (weights : Weights shape) (block : Layer shape.toShape) : ℝ :=
  ∑ output, ∑ input, weights (.projection block 2 input output) ^ 2

/-- The sum of the squares of the matrix `Out` of a block. -/
def outSquares (weights : Weights shape) (block : Layer shape.toShape) : ℝ :=
  ∑ output, ∑ input, weights (.out block input output) ^ 2

theorem dense_sq_le {input output : Type*} [Fintype input] (matrix : input → output → ℝ)
    (row : input → ℝ) (place : output) :
    dense matrix row place ^ 2 ≤ (row ⬝ᵥ row) * ∑ index, matrix index place ^ 2 := by
  simpa only [dense, dotProduct, ← sq] using
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ row fun index => matrix index place

/-- The attention mixes the values with weights that add up to `1`, so a mixed value is at most as
large as the values may be. -/
theorem mixedValues_sq_le (weights : Weights shape) (block : Layer shape.toShape) (position : ℕ)
    {visible : Fin (position + 1) → Row shape.toShape ℝ}
    (short : ∀ key, visible key ⬝ᵥ visible key ≤ Fintype.card (Channel shape.toShape))
    (place : Channel shape.toShape) :
    mixedValues weights block position visible place ^ 2 ≤
      Fintype.card (Channel shape.toShape) *
        ∑ input, weights (.projection block 2 input place) ^ 2 := by
  obtain ⟨head, channel⟩ := place
  have value (key : Fin (position + 1)) :
      projected weights block 2 (visible key) (head, channel) ^ 2 ≤
        Fintype.card (Channel shape.toShape) *
          ∑ input, weights (.projection block 2 input (head, channel)) ^ 2 :=
    (dense_sq_le _ _ _).trans (mul_le_mul_of_nonneg_right (short key)
      (Finset.sum_nonneg fun _ _ => sq_nonneg _))
  have total : 0 < ∑ other, Real.exp (score weights block head position visible other) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have convex := (even_two.convexOn_pow (𝕜 := ℝ)).map_sum_le (t := Finset.univ)
    (w := attentionWeight weights block head position visible)
    (p := fun key => projected weights block 2 (visible key) (head, channel))
    (fun key _ => (div_pos (Real.exp_pos _) total).le)
    (by simp only [attentionWeight, ← Finset.sum_div, div_self total.ne'])
    (fun _ _ => Set.mem_univ _)
  refine convex.trans ?_
  simp only [smul_eq_mul]
  calc _ ≤ ∑ key, attentionWeight weights block head position visible key *
        (Fintype.card (Channel shape.toShape) *
          ∑ input, weights (.projection block 2 input (head, channel)) ^ 2) :=
        Finset.sum_le_sum fun key _ => mul_le_mul_of_nonneg_left (value key)
          (div_pos (Real.exp_pos _) total).le
    _ = _ := by
        rw [← Finset.sum_mul]
        simp only [attentionWeight, ← Finset.sum_div, div_self total.ne', one_mul]

/-- **Small `Out` and values make a short write of the attention.** -/
theorem meanSquare_attentionWrite_le (weights : Weights shape) (block : Layer shape.toShape)
    (position : ℕ) {visible : Fin (position + 1) → Row shape.toShape ℝ}
    (short : ∀ key, visible key ⬝ᵥ visible key ≤ Fintype.card (Channel shape.toShape)) :
    meanSquare (attentionWrite weights block position visible) ≤
      valueSquares weights block * outSquares weights block / rowEps := by
  have eps_pos := rowEps_pos
  set product := dense (fun input output => weights (.out block input output))
    (mixedValues weights block position visible) with product_eq
  have normalized : meanSquare (rmsNorm rowEps product) ≤ meanSquare product / rowEps := by
    have radicand : 0 < rowEps + meanSquare product := by linarith [meanSquare_nonneg product]
    have value : meanSquare (rmsNorm rowEps product) =
        meanSquare product / (rowEps + meanSquare product) := by
      simp only [meanSquare, rmsNorm, div_pow, ← Finset.sum_div]
      rw [← meanSquare, Real.sq_sqrt radicand.le, div_right_comm]
      rfl
    rw [value]
    exact div_le_div_of_nonneg_left (meanSquare_nonneg _) eps_pos
      (le_add_of_nonneg_right (meanSquare_nonneg _))
  refine normalized.trans (div_le_div_of_nonneg_right ?_ eps_pos.le)
  have mixed : mixedValues weights block position visible ⬝ᵥ
      mixedValues weights block position visible ≤
        Fintype.card (Channel shape.toShape) * valueSquares weights block := by
    rw [valueSquares, Finset.mul_sum, dotProduct]
    exact Finset.sum_le_sum fun place _ => (sq _).symm.trans_le
      (mixedValues_sq_le weights block position short place)
  have out_nonneg : 0 ≤ outSquares weights block :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [meanSquare]
  refine div_le_of_le_mul₀ (Nat.cast_nonneg _) (mul_nonneg (Finset.sum_nonneg fun _ _ =>
    Finset.sum_nonneg fun _ _ => sq_nonneg _) out_nonneg) ?_
  calc ∑ place, product place ^ 2 ≤ ∑ place, (mixedValues weights block position visible ⬝ᵥ
        mixedValues weights block position visible) *
          ∑ input, weights (.out block input place) ^ 2 :=
        Finset.sum_le_sum fun place _ => dense_sq_le _ _ place
    _ ≤ Fintype.card (Channel shape.toShape) * valueSquares weights block *
          outSquares weights block := by
        rw [← Finset.mul_sum, ← outSquares]
        exact mul_le_mul_of_nonneg_right mixed out_nonneg
    _ = _ := by ring

/-- **The squares of decayed weights at the start seldom add up to much.** -/
theorem initialLaw_sum_sq_le {coordinate : Type*} [Fintype coordinate] {decayed : coordinate → Bool}
    (variance : coordinate → NNReal) (fixed : coordinate → ℝ) {places : Finset coordinate}
    (inside : ∀ place ∈ places, decayed place) {bound : ℝ} (bound_pos : 0 < bound) :
    initialLaw decayed variance fixed {start | bound ≤ ∑ place ∈ places, start place ^ 2} ≤
      ENNReal.ofReal ((∑ place ∈ places, (variance place : ℝ)) / bound) := by
  have each (place : coordinate) (member : place ∈ places) :
      ∫⁻ start, ENNReal.ofReal (start place ^ 2) ∂initialLaw decayed variance fixed =
        ENNReal.ofReal (variance place) := by
    have law (index : coordinate) : IsProbabilityMeasure (if decayed index then
        gaussianReal 0 (variance index) else Measure.dirac (fixed index)) := by
      split_ifs <;> infer_instance
    have single := (measurePreserving_eval (fun index => if decayed index then
      gaussianReal 0 (variance index) else Measure.dirac (fixed index)) place).lintegral_comp
        (f := fun number => ENNReal.ofReal (number ^ 2)) (by fun_prop)
    refine single.trans ?_
    rw [ite_eq_left (inside place member)]
    have square := (memLp_id_gaussianReal (μ := 0) (v := variance place) 2).integrable_sq
    have second := variance_of_integral_eq_zero (X := id) (μ := gaussianReal 0 (variance place))
      aemeasurable_id (by simp)
    rw [variance_id_gaussianReal] at second
    rw [second, ofReal_integral_eq_lintegral_ofReal square (.of_forall fun _ => sq_nonneg _)]
    rfl
  have markov := meas_ge_le_lintegral_div (μ := initialLaw decayed variance fixed)
    (f := fun start => ENNReal.ofReal (∑ place ∈ places, start place ^ 2))
    (Measurable.aemeasurable (by fun_prop)) (ε := ENNReal.ofReal bound) (by simpa using bound_pos)
    ENNReal.ofReal_ne_top
  have total : ∫⁻ start, ENNReal.ofReal (∑ place ∈ places, start place ^ 2)
      ∂initialLaw decayed variance fixed =
        ENNReal.ofReal (∑ place ∈ places, (variance place : ℝ)) := by
    simp only [ENNReal.ofReal_sum_of_nonneg fun _ _ => sq_nonneg _]
    rw [lintegral_finsetSum _ fun _ _ => by fun_prop, Finset.sum_congr rfl each,
      ENNReal.ofReal_sum_of_nonneg fun _ _ => NNReal.coe_nonneg _]
  rw [total, ← ENNReal.ofReal_div_of_pos bound_pos] at markov
  exact (measure_mono fun start large => ENNReal.ofReal_le_ofReal large).trans markov

/-! The witnesses: the zero rows and any weights of the trained shape, and two weights. -/

example (weights : Weights trainedShape) := meanSquare_attentionWrite_le weights 0 2
  (visible := fun _ => 0) (by simp)

example := initialLaw_sum_sq_le (decayed := fun _ : Fin 2 => true) 1 0 (places := {0})
  (fun _ _ => rfl) (bound := 3) (by norm_num)

end Transformer.CapriMilli.Wide
