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

end Transformer.Rotate90.CapriMicro
