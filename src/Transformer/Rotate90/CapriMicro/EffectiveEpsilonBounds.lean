module

public import Transformer.Rotate90.CapriMicro.ForwardBounds
public import Transformer.Rotate90.CapriMicro.FiniteEpsilonScale
public import Mathlib.Data.Finset.Lattice.Fold

/-!
# Logit magnitudes at variable RMS epsilon

Source: `review/flat_spectrum.md`, *An upper cutoff on the effective RMS
epsilon*. The tied readout and the state in mask 675 each contribute
one factor of the inverse square root of the chosen RMS epsilon.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale Finset CapriNorm
open CapriMini (residualGain)
open CapriMini.Projected (embedding)

private theorem l2_dense_le {C H : Type*} [Fintype C] [Fintype H]
    (A : H → C → ℝ) (x : H → ℝ) : l2 (dense A x) ≤ frobenius A * l2 x := by
  have hshape : dense A x = CapriMini.Paired.denseAdjoint (fun i j => A j i) x := by
    funext i
    unfold dense CapriMini.Paired.denseAdjoint
    exact sum_congr rfl fun j _ => mul_comm _ _
  have htranspose : frobenius (fun i j => A j i) = frobenius A := by
    simp only [frobenius_eq]
    rw [sum_comm]
  rw [hshape, ← htranspose]
  exact l2_denseAdjoint_le _ _

private theorem projectedBlock_l2_le_div_sqrt {C H : Type*}
    [Fintype C] [Fintype H] [Nonempty H] {eps : ℝ} (heps : 0 < eps)
    (gain : ℝ) (block : ProjectedLayer C H) (x : C → ℝ) :
    l2 (projectedBlock eps gain firstTwelveSites block x) ≤
      l2 x + |gain| * Real.sqrt (Fintype.card H : ℝ) * frobenius block.down / Real.sqrt eps := by
  let y := rmsNorm eps (rectified block x)
  rw [projectedBlock_firstTwelve_eq]
  change l2 (fun i => x i + gain * rmsNorm eps (dense block.down y) i) ≤ _
  refine (l2_add_le _ _).trans (add_le_add le_rfl ?_)
  rw [l2_scale]
  calc
    _ ≤ |gain| * (l2 (dense block.down y) / Real.sqrt eps) :=
      mul_le_mul_of_nonneg_left (l2_rmsNorm_le_div_sqrt heps _) (abs_nonneg _)
    _ ≤ |gain| * (frobenius block.down * Real.sqrt (Fintype.card H : ℝ) / Real.sqrt eps) :=
      mul_le_mul_of_nonneg_left
        (div_le_div_of_nonneg_right ((l2_dense_le _ _).trans
          (mul_le_mul_of_nonneg_left (normalized_l2_lt_of_epsilon heps _).le (frobenius_nonneg _)))
          (Real.sqrt_nonneg _)) (abs_nonneg _)
    _ = _ := by ring

private theorem foldl_l2_le_div_sqrt {C H : Type*} [Fintype C] [Fintype H] [Nonempty H]
    {eps : ℝ} (heps : 0 < eps) (gain : ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    l2 (blocks.foldl (fun v b => projectedBlock eps gain firstTwelveSites b v) x) ≤
      l2 x + |gain| * Real.sqrt (Fintype.card H : ℝ) *
        (blocks.map (fun b => frobenius b.down)).sum / Real.sqrt eps := by
  induction blocks generalizing x with
  | nil => simp
  | cons b blocks ih =>
    rw [List.foldl_cons, List.map_cons, List.sum_cons, mul_add, add_div, ← add_assoc]
    exact (ih _).trans (add_le_add (projectedBlock_l2_le_div_sqrt heps gain b x) le_rfl)

variable {pairs ffnWidth depth : ℕ+}

/-- The maximum Euclidean norm of a raw tied embedding row. -/
noncomputable def capriEmbeddingMaxNorm (w : Weights pairs ffnWidth depth) : ℝ :=
  (univ : Finset Token).sup' univ_nonempty (fun q => l2 (embedding w q))

theorem l2_embedding_le_capriEmbeddingMaxNorm (w : Weights pairs ffnWidth depth) (q : Token) :
    l2 (embedding w q) ≤ capriEmbeddingMaxNorm w :=
  le_sup' (fun q => l2 (embedding w q)) (mem_univ q)

/-- The coefficient of the inverse-epsilon bound on the absolute logits. -/
noncomputable def capriLogitBoundCoefficient (w : Weights pairs ffnWidth depth) : ℝ :=
  let E := capriEmbeddingMaxNorm w
  let D := ((layers w).map (fun b => frobenius b.down)).sum
  E * (2 * E + residualGain depth * Real.sqrt (Fintype.card (Inner ffnWidth) : ℝ) * D)

/-- At positive RMS epsilon, the absolute logits of the entire score
table are at most the same weight-dependent coefficient divided by epsilon. -/
theorem abs_capriLogits_le_div_epsilon {eps : ℝ} (heps : 0 < eps)
    (w : Weights pairs ffnWidth depth) (a b q : Token) :
    |capriLogits eps w a b q| ≤ capriLogitBoundCoefficient w / eps := by
  let E := capriEmbeddingMaxNorm w
  let W := ((layers w).map (fun b => frobenius b.down)).sum
  let G := residualGain depth * Real.sqrt (Fintype.card (Inner ffnWidth) : ℝ)
  let rows (t : Token) := rmsNorm eps (embedding w t)
  let input := tiedInput rows a b
  let last := (layers w).foldl
    (fun v block => projectedBlock eps (residualGain depth) firstTwelveSites block v) input
  have hε : 0 < Real.sqrt eps := Real.sqrt_pos.2 heps
  have hrow (t : Token) : l2 (rows t) ≤ E / Real.sqrt eps :=
    (l2_rmsNorm_le_div_sqrt heps _).trans
      (div_le_div_of_nonneg_right (l2_embedding_le_capriEmbeddingMaxNorm w t) hε.le)
  have hin : l2 input ≤ 2 * E / Real.sqrt eps := by
    have h := l2_add_le (rows a) (rotate90 (rows b))
    rw [l2_rotate90] at h
    change l2 input ≤ _ at h
    linarith only [h, hrow a, hrow b, show 2 * E / Real.sqrt eps =
      E / Real.sqrt eps + E / Real.sqrt eps by ring]
  have hout : l2 last ≤ (2 * E + G * W) / Real.sqrt eps := by
    have h := foldl_l2_le_div_sqrt heps (residualGain depth) (layers w) input
    rw [abs_of_nonneg (gain_nonneg depth)] at h
    change l2 last ≤ l2 input + G * W / Real.sqrt eps at h
    rw [add_div]
    exact h.trans (add_le_add hin le_rfl)
  change |∑ i, last i * rows q i| ≤ E * (2 * E + G * W) / eps
  have hbound : 0 ≤ (2 * E + G * W) / Real.sqrt eps := (l2_nonneg _).trans hout
  calc
    _ ≤ l2 last * l2 (rows q) := abs_dot_le _ _
    _ ≤ ((2 * E + G * W) / Real.sqrt eps) * (E / Real.sqrt eps) :=
      mul_le_mul hout (hrow q) (l2_nonneg _) hbound
    _ = _ := by rw [div_mul_div_comm, ← sq, Real.sq_sqrt heps.le, mul_comm (2 * E + G * W)]

example (w : Weights 8 16 4) : |capriLogits 2 w 0 1 0| ≤ capriLogitBoundCoefficient w / 2 :=
  abs_capriLogits_le_div_epsilon two_pos w 0 1 0

private theorem l2_le_sqrt_card_mul {I : Type*} [Fintype I] (x : I → ℝ)
    {B : ℝ} (hB : 0 ≤ B) (h : ∀ i, |x i| ≤ B) :
    l2 x ≤ Real.sqrt (Fintype.card I) * B := by
  rw [l2_eq, ← Real.sqrt_sq hB, ← Real.sqrt_mul (Nat.cast_nonneg _)]
  apply Real.sqrt_le_sqrt
  simpa only [card_univ, nsmul_eq_mul] using
    (sum_le_card_nsmul univ (fun i => x i ^ 2) (B ^ 2)
      fun i _ => by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg (x i)) (h i) 2)

/-- The W16/D4/FFN16 inverse-epsilon logit coefficient is bounded by a
quadratic in the packed sup norm. -/
theorem capriLogitBoundCoefficient_le (w : Weights 8 16 4) :
    capriLogitBoundCoefficient w ≤ 544 * ‖w‖ ^ 2 := by
  let B := ‖w‖
  let E := capriEmbeddingMaxNorm w
  let D := ((layers w).map (fun block => frobenius block.down)).sum
  have hB : 0 ≤ B := norm_nonneg _
  have hcardC : Fintype.card (Channel 8) = 16 := by decide
  have hcardH : Fintype.card (Inner 16) = 16 := by decide
  have hsqrt : Real.sqrt (16 : ℝ) = 4 := by rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hrow (q : Token) : l2 (CapriMini.Projected.embedding w q) ≤ 4 * B := by
    have h := l2_le_sqrt_card_mul (CapriMini.Projected.embedding w q) hB
      (fun i => norm_le_pi_norm w (.inl (q, i)))
    simpa only [hcardC, Nat.cast_ofNat, hsqrt] using h
  have hE : E ≤ 4 * B := sup'_le _ _ (fun q _ => hrow q)
  have hEnonneg : 0 ≤ E :=
    (l2_nonneg (CapriMini.Projected.embedding w 0)).trans (l2_embedding_le_capriEmbeddingMaxNorm w 0)
  have hblock (j : Fin 4) : frobenius (layer w j).down ≤ 16 * B := by
    change l2 (fun ij : Inner 16 × Channel 8 => CapriMini.Projected.downMatrix w j ij.1 ij.2) ≤ _
    have hsqrt' : Real.sqrt (256 : ℝ) = 16 := by
      rw [show (256 : ℝ) = 16 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    have h := l2_le_sqrt_card_mul (fun ij : Inner 16 × Channel 8 => CapriMini.Projected.downMatrix w j ij.1 ij.2)
      hB (fun ij => norm_le_pi_norm w (.inr (j, .inr ij)))
    have hcard : Fintype.card (Inner 16 × Channel 8) = 256 := by
      rw [Fintype.card_prod, hcardH, hcardC]
    simpa only [hcard, Nat.cast_ofNat, hsqrt'] using h
  have hD : D ≤ 64 * B := by
    simp only [D, layers, List.map_ofFn, List.sum_ofFn]
    calc
      _ ≤ ∑ _ : Fin 4, 16 * B := sum_le_sum fun j _ => hblock j
      _ = 64 * B := by simp [nsmul_eq_mul]; ring
  have hDnonneg : 0 ≤ D := by
    simp only [D, layers, List.map_ofFn, List.sum_ofFn]
    exact sum_nonneg fun j _ => frobenius_nonneg _
  have hg : residualGain 4 ≤ 1 / 2 := by
    apply one_div_le_one_div_of_le (by norm_num)
    exact Real.le_sqrt_of_sq_le (by norm_num)
  have hgain : 0 ≤ residualGain 4 := gain_nonneg 4
  have hgD : residualGain 4 * 4 * D ≤ (1 / 2 : ℝ) * 4 * (64 * B) :=
    mul_le_mul (mul_le_mul_of_nonneg_right hg (by norm_num)) hD hDnonneg (by norm_num)
  change E * (2 * E + residualGain 4 * Real.sqrt (Fintype.card (Inner 16)) * D) ≤ 544 * B ^ 2
  rw [hcardH, Nat.cast_ofNat, hsqrt]
  calc
    _ ≤ (4 * B) * (2 * (4 * B) + (1 / 2 : ℝ) * 4 * (64 * B)) :=
      mul_le_mul hE (add_le_add (mul_le_mul_of_nonneg_left hE (by norm_num)) hgD)
        (by positivity) (by positivity)
    _ = 544 * B ^ 2 := by ring

end Transformer.Rotate90.CapriMicro
