module

public import Transformer.CapriInitialization.Law
public import Transformer.CapriMilli
public import Transformer.Rotate90.CapriMicro.WeightScale

/-!
# Capri-Initialization and the effective epsilon

Source: “Can we drop the √2 from Capri-Norm’s embeddings?”, in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`. The three
normalization sites carry the same factor into their epsilon. The exact
forward equality compares two real-arithmetic decoders at the resulting
epsilons. At zero epsilon, the AdamW comparison uses separate settings
for scaled coordinates because Capri-Milli also contains attention weights.
-/

@[expose] public section

namespace Transformer.CapriInitialization

open Capri (Shape Weights Coordinate Token Layer Row realOps MiddlePasses trainedPasses)
open CapriMilli.WithEpsilon (embeddingRow ffnBlock blockRow block hidden logits forward)
open Grokking.AdamW
open Rotate90.CapriMicro (dense_const_mul relu_const_mul rmsNorm_mul)
open Rotate90.Scale (projectedBlock_firstTwelve_eq)

variable {s : Shape} {document : ℕ+}

private theorem embeddingRow_scale {c : ℝ} (hc : 0 < c) (eps : ℝ) (w : Weights s) (q : Token s) :
    embeddingRow eps (scaleWeights c w) q = embeddingRow (eps / c ^ 2) w q :=
  rmsNorm_mul hc eps (Capri.embedRow w q)

/-- In the Field Notes' FFN argument, the positive factor on Up passes through
ReLU. The norms after ReLU and Down divide their epsilon by its square. -/
theorem ffnBlock_scale {c : ℝ} (hc : 0 < c) (eps : ℝ) (w : Weights s)
    (l : Layer s) (x : Row s ℝ) :
    ffnBlock eps (scaleWeights c w) l x = ffnBlock (eps / c ^ 2) w l x := by
  unfold ffnBlock
  rw [projectedBlock_firstTwelve_eq, projectedBlock_firstTwelve_eq]
  simp only [CapriMilli.ffnLayer, scaleWeights, normScale, dense_const_mul, relu_const_mul hc.le,
    rmsNorm_mul hc]

private theorem attention_scale (c : ℝ) (w : Weights s) (l : Layer s) (t : ℕ)
    (q : Row s ℝ) (v : Fin (t + 1) → Row s ℝ) :
    Capri.attention realOps .leRoPE (scaleWeights c w) l t q v =
      Capri.attention realOps .leRoPE w l t q v := by
  simp [Capri.attention, Capri.headScores, Capri.positionedHead, Capri.frequency,
    Capri.project, scaleWeights, normScale]

private theorem block_scale {c : ℝ} (hc : 0 < c) (eps : ℝ) (w : Weights s) :
    block (document := document) eps (scaleWeights c w) = block (eps / c ^ 2) w := by
  funext l x t
  simp only [block, blockRow, attention_scale, ffnBlock_scale hc]

private theorem hidden_scale {c : ℝ} (hc : 0 < c) (eps : ℝ) (passes : MiddlePasses) (w : Weights s)
    (tokens : Fin (document : ℕ) → Token s) :
    hidden eps passes (scaleWeights c w) tokens = hidden (eps / c ^ 2) passes w tokens := by
  simp only [CapriMilli.WithEpsilon.hidden, block_scale hc, embeddingRow_scale hc]

private theorem yarn_scale (c : ℝ) (w : Weights s) (training document : ℕ+) (temperature : ℝ) :
    Capri.yarnInferenceWeights training document temperature (scaleWeights c w) =
      scaleWeights c (Capri.yarnInferenceWeights training document temperature w) := by
  funext i
  cases i <;> simp [Capri.yarnInferenceWeights, Capri.yarnWeightView, Capri.frequency,
    scaleWeights, normScale]

/-- The Field Notes' epsilon transfer holds for the full causal decoder,
including YaRN and any pass budget. It rescales the three Capri-Norm sites by `eps / c²`. -/
theorem forward_scale {c : ℝ} (hc : 0 < c) (eps : ℝ) (w : Weights s)
    (tokens : Fin (document : ℕ) → Token s) (t : Fin (document : ℕ))
    (training : ℕ+) (temperature : ℝ) (passes : MiddlePasses := trainedPasses) :
    forward eps passes (scaleWeights c w) tokens t training temperature =
      forward (eps / c ^ 2) passes w tokens t training temperature := by
  unfold CapriMilli.WithEpsilon.forward CapriMilli.WithEpsilon.logits
  simp only [yarn_scale, hidden_scale hc, embeddingRow_scale hc]

/-- On a coupled fan-in and He draw, the difference in all three Capri-Norm
epsilons is exactly the factor two from the Field Notes' `√2` initializer. -/
theorem forward_sqrtTwo (w : Weights s) (tokens : Fin (document : ℕ) → Token s)
    (t : Fin (document : ℕ)) (training : ℕ+) (temperature : ℝ)
    (passes : MiddlePasses := trainedPasses) :
    CapriMilli.forwardWithPasses passes (scaleWeights (Real.sqrt 2) w) tokens t training temperature =
      forward (Capri.rowEps / 2) passes w tokens t training temperature := by
  unfold CapriMilli.forwardWithPasses
  rw [forward_scale (by positivity) (passes := passes), Real.sq_sqrt (by norm_num)]

/-- The Field Notes' AdamW equivalence at zero Capri-Norm epsilon, now for
losses of the complete Capri-Milli forward pass. Divide the rate by `c` and
multiply decay and Adam epsilon by `c` on the table, Up and Down. The
coordinate factor `1` gives the ordinary settings on the attention weights. -/
theorem adamW_scale {c : ℝ} (hc : 0 < c)
    (loss : ℕ → ((d : ℕ+) → (Fin (d : ℕ) → Token s) → Fin (d : ℕ) → Token s → ℝ) → ℝ)
    (training : ℕ+) (temperature b1 b2 : ℝ) (eps decay : Coordinate s → ℝ)
    (rate : ℕ → Coordinate s → ℝ) (start : Weights s) (step : ℕ) (i : Coordinate s)
    (passes : MiddlePasses := trainedPasses) :
    let objective := fun n (w : Weights s) =>
      loss n (fun _ tokens t => forward 0 passes w tokens t training temperature)
    coordinateRun (fun n => partialDeriv (objective n)) b1 b2 eps decay rate
        (scaleWeights c start) step i =
      (coordinateRun (fun n => partialDeriv (objective n)) b1 b2
        (fun j => normScale c j * eps j) (fun j => normScale c j * decay j)
        (fun n j => rate n j / normScale c j) start step i).rescale (normScale c i) := by
  intro objective
  have invariant (n : ℕ) (w : Weights s) :
      objective n (fun j => normScale c j * w j) = objective n w := by
    apply congrArg (loss n)
    funext d tokens t
    change forward 0 passes (scaleWeights c w) tokens t training temperature =
      forward 0 passes w tokens t training temperature
    have same := forward_scale hc 0 w tokens t training temperature passes
    rw [zero_div] at same
    exact same
  exact coordinateRun_invariant (loss := objective) (normScale_pos hc) invariant
    b1 b2 eps decay rate start step i

private def tiny : Shape := ⟨11, 2, 4, 3, 4, some 32⟩

example (w : Weights tiny) (x : Row tiny ℝ) :
    ffnBlock (1 / 100000) (scaleWeights 2 w) 0 x = ffnBlock (1 / 400000) w 0 x := by
  rw [ffnBlock_scale two_pos]
  norm_num

example (w : Weights tiny) (tokens : Fin (8 : ℕ+) → Token tiny) :
    forward 0 4 (scaleWeights 2 w) tokens 3 4 (1 / 10) = forward 0 4 w tokens 3 4 (1 / 10) := by
  rw [forward_scale two_pos (passes := 4), zero_div]

example (w : Weights tiny) (tokens : Fin (8 : ℕ+) → Token tiny) :
    CapriMilli.forward (scaleWeights (Real.sqrt 2) w) tokens 3 =
      forward (Capri.rowEps / 2) trainedPasses w tokens 3 4 (1 / 10) :=
  forward_sqrtTwo w tokens 3 4 (1 / 10)

example (w : Weights tiny) (t : ℕ) (i : Coordinate tiny) :
    let objective := fun (w : Weights tiny) => forward (document := 8) 0 2 w (fun _ => 0) 3 4
      (1 / 10) (0 : Token tiny)
    coordinateRun (fun _ => partialDeriv objective) (9 / 10) (98 / 100)
        (fun _ => 1 / 10 ^ 8) (fun _ => 1 / 100) (fun _ _ => 1 / 20)
        (scaleWeights (Real.sqrt 2) w) t i =
      (coordinateRun (fun _ => partialDeriv objective) (9 / 10) (98 / 100)
        (fun j => normScale (Real.sqrt 2) j * (1 / 10 ^ 8))
        (fun j => normScale (Real.sqrt 2) j * (1 / 100))
        (fun _ j => 1 / 20 / normScale (Real.sqrt 2) j) w t i).rescale (normScale (Real.sqrt 2) i) :=
  adamW_scale (by positivity) (fun _ z => z 8 (fun _ => 0) 3 0) 4 (1 / 10) _ _ _ _ _ w t i 2

end Transformer.CapriInitialization
