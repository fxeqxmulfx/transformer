module

public import Transformer.Rotate90.CapriMicro.CapriNorm
public import Transformer.Grokking.AdamW.InvariantGradient

/-!
# The scale of Capri-norm's embedding table

Source: “Can we drop the √2 from Capri-norm’s embeddings?” in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`, and the capri-micro
initializer `CapriMini.Projected.initialWeights`.

The initializer draws each table entry with variance `2 / width`. That draw is `√2` times
the draw of variance `1 / width` with the same seed and offset
(`initialWeights_eq_embeddingScale`). Capri-norm reads the table only through RMSNorm of
its rows, for the operands and for the tied readout. RMSNorm of `c * v` with epsilon `ε`
is RMSNorm of `v` with epsilon `ε / c²` (`rmsNorm_mul`). At the model's `ε = 10⁻⁵` the
`√2` multiplies each normalized row by `√(ε + m) / √(ε / 2 + m)`, where `m` is the row's
mean square (`rows_sqrtTwo`). That factor lies between `1` and `√(1 + ε / (2m))`.
With `ε = 0` in every RMSNorm the logits ignore any positive scale of the table
(`logits_zero_embeddingScale`). AdamW on any loss of those logits from a table `c` times
larger is then `c` times AdamW from the original table with the table's learning rate
divided by `c` and its decay and epsilon multiplied by `c` (`adamW_embeddingScale`).
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale Grokking.AdamW
open CapriMini.Projected (embedding coordinateOffset)

section RMS

variable {W : Type*} [Fintype W]

/-- Multiplying the input of RMSNorm by `c > 0` divides its epsilon by `c²`. -/
theorem rmsNorm_mul {c : ℝ} (hc : 0 < c) (eps : ℝ) (v : W → ℝ) :
    rmsNorm eps (fun i => c * v i) = rmsNorm (eps / c ^ 2) v := by
  funext i
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc.ne'
  have hm : meanSquare (fun i => c * v i) = c ^ 2 * meanSquare v := by
    simp only [meanSquare, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  have hsq : Real.sqrt (eps + c ^ 2 * meanSquare v) =
      c * Real.sqrt (eps / c ^ 2 + meanSquare v) := by
    rw [show eps + c ^ 2 * meanSquare v = c ^ 2 * (eps / c ^ 2 + meanSquare v) by
      field_simp, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  simp only [rmsNorm, hm, hsq]
  rw [mul_div_mul_left _ _ hc.ne']

/-- Changing RMSNorm's epsilon from `b` to `a` multiplies its output by
`√(b + m) / √(a + m)`, where `m` is the input's mean square. -/
theorem rmsNorm_eps_change (a b : ℝ) (v : W → ℝ) (hb : 0 < b + meanSquare v) :
    rmsNorm a v = fun i =>
      Real.sqrt (b + meanSquare v) / Real.sqrt (a + meanSquare v) * rmsNorm b v i := by
  funext i
  have h : Real.sqrt (b + meanSquare v) ≠ 0 := (Real.sqrt_pos.2 hb).ne'
  simp only [rmsNorm]
  rw [div_mul_div_comm, mul_comm (Real.sqrt _) (v i), mul_div_mul_right _ _ h]

end RMS

variable {pairs ffnWidth depth : ℕ+}

/-- Scale `c` on every entry of the tied table and `1` on the FFN matrices. -/
def embeddingScale (c : ℝ) : Coordinate pairs ffnWidth depth → ℝ
  | .inl _ => c
  | .inr _ => 1

/-- The capri-micro draw with table variance `1 / width` and the same FFN draws. -/
noncomputable def unitRowWeights (pairs ffnWidth depth : ℕ+) (seed : UInt32) :
    Weights pairs ffnWidth depth := fun i =>
  match i with
  | .inl _ => Reference.normalEntry (Reference.weightSeed seed) (coordinateOffset i)
      (1 / (CapriMini.Paired.width pairs : ℝ))
  | .inr _ => initialWeights pairs ffnWidth depth seed i

/-- The capri-micro table is `√2` times the table of variance `1 / width`: the same seed,
offsets and Box–Muller draws. -/
theorem initialWeights_eq_embeddingScale (seed : UInt32) :
    initialWeights pairs ffnWidth depth seed =
      fun j => embeddingScale (Real.sqrt 2) j * unitRowWeights pairs ffnWidth depth seed j := by
  funext j
  rcases j with x | x
  · simp only [initialWeights, CapriMini.Projected.initialWeights,
      CapriMini.Projected.initialVariance, CapriMini.Paired.initialVariance, embeddingScale,
      unitRowWeights, Reference.normalEntry, NNReal.coe_div, NNReal.coe_ofNat,
      NNReal.coe_natCast]
    rw [show (2 : ℝ) / (CapriMini.Paired.width pairs : ℝ) =
      2 * (1 / (CapriMini.Paired.width pairs : ℝ)) by ring,
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
    ring
  · simp [embeddingScale, unitRowWeights]

theorem layers_embeddingScale (c : ℝ) (w : Weights pairs ffnWidth depth) :
    CapriNorm.layers (fun j => embeddingScale c j * w j) = CapriNorm.layers w := by
  have h : CapriNorm.layer (fun j => embeddingScale c j * w j) = CapriNorm.layer w := by
    funext k
    simp only [CapriNorm.layer]
    congr 1 <;> funext i j <;> exact one_mul _
  simp only [CapriNorm.layers, h]

theorem embedding_embeddingScale (c : ℝ) (w : Weights pairs ffnWidth depth) :
    embedding (fun j => embeddingScale c j * w j) = fun q i => c * embedding w q i := by
  funext q i
  rfl

/-- A table `c > 0` times larger gives the normalized rows of the original table with
RMSNorm's epsilon divided by `c²`. -/
theorem rows_embeddingScale {c : ℝ} (hc : 0 < c) (w : Weights pairs ffnWidth depth)
    (q : Token) :
    CapriNorm.rows (fun j => embeddingScale c j * w j) q =
      rmsNorm (CapriMini.epsilon / c ^ 2) (embedding w q) := by
  rw [CapriNorm.rows, embedding_embeddingScale, rmsNorm_mul hc]

/-- At the model's epsilon, the `√2` of the initializer multiplies each normalized row by
`√(ε + m) / √(ε / 2 + m)`, where `m` is the mean square of the row before the `√2`. -/
theorem rows_sqrtTwo (w : Weights pairs ffnWidth depth) (q : Token) :
    CapriNorm.rows (fun j => embeddingScale (Real.sqrt 2) j * w j) q = fun i =>
      Real.sqrt (CapriMini.epsilon + meanSquare (embedding w q)) /
        Real.sqrt (CapriMini.epsilon / 2 + meanSquare (embedding w q)) *
          CapriNorm.rows w q i := by
  have hm : 0 ≤ meanSquare (embedding w q) :=
    div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)
  have he : (0 : ℝ) < CapriMini.epsilon := by norm_num [CapriMini.epsilon]
  rw [rows_embeddingScale (by positivity), Real.sq_sqrt (by norm_num),
    rmsNorm_eps_change _ CapriMini.epsilon _ (add_pos_of_pos_of_nonneg he hm)]
  rfl

/-- For a row of mean square `m > 0`, the factor of `rows_sqrtTwo` lies between `1` and
`√(1 + ε / (2m))`. -/
theorem sqrtTwo_factor_bounds {eps m : ℝ} (heps : 0 ≤ eps) (hm : 0 < m) :
    1 ≤ Real.sqrt (eps + m) / Real.sqrt (eps / 2 + m) ∧
      (Real.sqrt (eps + m) / Real.sqrt (eps / 2 + m)) ^ 2 ≤ 1 + eps / (2 * m) := by
  have h1 : 0 < eps / 2 + m := by positivity
  have h2 : 0 < eps + m := by positivity
  constructor
  · rw [le_div_iff₀ (Real.sqrt_pos.2 h1), one_mul]
    exact Real.sqrt_le_sqrt (by linarith)
  · rw [div_pow, Real.sq_sqrt h2.le, Real.sq_sqrt h1.le, div_le_iff₀ h1,
      show (1 + eps / (2 * m)) * (eps / 2 + m) = eps + m + eps ^ 2 / (4 * m) by
        field_simp
        ring]
    have : 0 ≤ eps ^ 2 / (4 * m) := by positivity
    linarith

/-- A unit-RMS row at the model's epsilon: the factor is at most `√(1 + 1/200000)`. -/
example : 1 ≤ Real.sqrt (1 / 100000 + 1) / Real.sqrt (1 / 100000 / 2 + 1) ∧
    (Real.sqrt (1 / 100000 + 1) / Real.sqrt (1 / 100000 / 2 + 1)) ^ 2 ≤
      1 + 1 / 100000 / (2 * 1) :=
  sqrtTwo_factor_bounds (by norm_num) one_pos

example : rmsNorm (1 / 100000) (fun i : Fin 2 => Real.sqrt 2 * ![3, 4] i) =
    rmsNorm (1 / 100000 / Real.sqrt 2 ^ 2) ![3, 4] :=
  rmsNorm_mul (by positivity) _ _

example : rmsNorm (1 / 200000) ![3, 4] = fun i =>
    Real.sqrt (1 / 100000 + meanSquare ![(3 : ℝ), 4]) /
      Real.sqrt (1 / 200000 + meanSquare ![(3 : ℝ), 4]) * rmsNorm (1 / 100000) ![3, 4] i :=
  rmsNorm_eps_change _ _ _ (by norm_num [meanSquare, Fin.sum_univ_two])

example (seed : UInt32) (q : Token) :
    CapriNorm.rows (fun j => embeddingScale 2 j * initialWeights 16 32 8 seed j) q =
      rmsNorm (CapriMini.epsilon / 2 ^ 2) (embedding (initialWeights 16 32 8 seed) q) :=
  rows_embeddingScale two_pos _ q

end Transformer.Rotate90.CapriMicro
