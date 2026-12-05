module

public import Transformer.Capri.YaRN
public import Transformer.CapriMilli.ScoreNormalization
public import Transformer.Rotate90.Scale.ProjectedFirstTwelve

/-!
# Capri-Milli

A causal decoder in real arithmetic using Capri's 1D Q/K RMSNorm
and LeRoPE attention (arXiv:2607.10134v1, §3.1). The SSMax logits use
the position factor `ln(t + e)` on zero-based query row `t` (Field Notes,
“Capri-Milli v1”). At inference,
full YaRN adapts the learned frequencies and the pre-softmax gain using
the document length (LeRoPE Appendix D.2).

Capri-Norm uses the tied embedding rows and the ReLU and Down normalization
sites of mask 675 from “Normalization order and residual scaling matter”,
step 12. Attention and FFN writes enter the same residual stream with
gain `1 / sqrt(2 * layers)`. The readout uses the final residual directly.
The middle layers use Capri's shared schedule with the previous pass's
residual as the message, added directly at each middle layer.
-/

@[expose] public section

namespace Transformer.CapriMilli

open Capri (Shape Weights Token Layer Row Inner addWrite attention dot embedRow gain realOps rowEps
  yarnInferenceWeights MiddlePasses trainedPasses runStack runStack_eqOn)
open Landscape.Neural (dense meanSquare rmsNorm)
open Rotate90.Scale (ProjectedLayer firstTwelveSites projectedBlock)

variable {s : Shape} {document : ℕ+}

/-- The projected FFN matrices in the shared Capri weight layout. -/
def ffnLayer (w : Weights s) (l : Layer s) : ProjectedLayer (Capri.Channel s) (Inner s) :=
  ⟨fun i j => w (.ffnUp l i j), fun i j => w (.ffnDown l i j)⟩

namespace WithEpsilon

/-- The normalized row shared by token lookup and the tied classifier. -/
noncomputable def embeddingRow (eps : ℝ) (w : Weights s) (q : Token s) : Row s ℝ :=
  rmsNorm eps (embedRow w q)

/-- Mask 675 adds a scaled RMSNorm of Down applied to normalized ReLU activations. -/
noncomputable def ffnBlock (eps : ℝ) (w : Weights s) (l : Layer s) (x : Row s ℝ) : Row s ℝ :=
  projectedBlock eps (gain s) firstTwelveSites (ffnLayer w l) x

/-- The attention branch uses Capri's Q/K RMSNorm, 1D LeRoPE and SSMax.
Capri-Norm's projected block reads the resulting residual row. -/
noncomputable def blockRow (eps : ℝ) (w : Weights s) (l : Layer s) (t : ℕ)
    (query : Row s ℝ) (visible : Fin (t + 1) → Row s ℝ) : Row s ℝ :=
  let joined := addWrite realOps (gain s) query (attention realOps .leRoPE w l t query visible)
  ffnBlock eps w l joined

/-- Apply a stored layer to every position, with the same causal prefix as Capri. -/
noncomputable def block (eps : ℝ) (w : Weights s) (l : Layer s) (x : Fin (document : ℕ) → Row s ℝ)
    (t : Fin (document : ℕ)) : Row s ℝ :=
  blockRow eps w l t.val (x t) (fun u => x (u.castLE t.isLt))

/-- Every repeat starts from the first-layer output and adds the previous
pass's raw residual at the same token before each middle layer. -/
noncomputable def hidden (eps : ℝ) (passes : MiddlePasses) (w : Weights s)
    (tokens : Fin (document : ℕ) → Token s) : Fin (document : ℕ) → Row s ℝ :=
  runStack realOps (block eps w) id passes (fun t => embeddingRow eps w (tokens t))

/-- The checkpoint logits with the unextended LeRoPE frequencies and SSMax scales. -/
noncomputable def logits (eps : ℝ) (passes : MiddlePasses) (w : Weights s)
    (tokens : Fin (document : ℕ) → Token s) (t : Fin (document : ℕ)) : Token s → ℝ :=
  fun q => dot realOps (hidden eps passes w tokens t) (embeddingRow eps w q)

/-- Full YaRN with an explicit Capri-Norm epsilon. Q/K keeps its own epsilon. -/
noncomputable def forward (eps : ℝ) (passes : MiddlePasses) (w : Weights s)
    (tokens : Fin (document : ℕ) → Token s) (t : Fin (document : ℕ))
    (training : ℕ+) (c : ℝ) : Token s → ℝ :=
  logits eps passes (yarnInferenceWeights training document c w) tokens t

end WithEpsilon

noncomputable abbrev embeddingRow := @WithEpsilon.embeddingRow s rowEps
noncomputable abbrev ffnBlock := @WithEpsilon.ffnBlock s rowEps
noncomputable abbrev blockRow := @WithEpsilon.blockRow s rowEps
noncomputable abbrev block := @WithEpsilon.block s document rowEps
noncomputable abbrev hidden := @WithEpsilon.hidden s document rowEps trainedPasses
noncomputable abbrev logits := @WithEpsilon.logits s document rowEps trainedPasses

/-- Full YaRN at the given positive number of passes through the middle stack. -/
noncomputable def forwardWithPasses (passes : MiddlePasses) (w : Weights s)
    (tokens : Fin (document : ℕ) → Token s) (t : Fin (document : ℕ))
    (training : ℕ+ := s.context) (c : ℝ := 1 / 10) : Token s → ℝ :=
  WithEpsilon.forward rowEps passes w tokens t training c

/-- LeRoPE Appendix D.2 inference at Capri's default budget of three passes. -/
noncomputable def forward (w : Weights s) (tokens : Fin (document : ℕ) → Token s)
    (t : Fin (document : ℕ)) (training : ℕ+ := s.context) (c : ℝ := 1 / 10) : Token s → ℝ :=
  forwardWithPasses trainedPasses w tokens t training c

/-- Step 12's two FFN normalizations can share one square root. The ReLU
row contributes its mean square to the effective epsilon of the Down norm. -/
theorem ffnBlock_fused (w : Weights s) (l : Layer s) (x : Row s ℝ) :
    let layer := ffnLayer w l
    let act := fun j => max 0 (dense layer.up x j)
    let eps := rowEps * (rowEps + meanSquare act)
    ffnBlock w l x = fun i => x i + gain s * rmsNorm eps (dense layer.down act) i := by
  exact Rotate90.Scale.projectedBlock_firstEleven_preRelu_eq
    (eps := rowEps) (by norm_num [rowEps]) (gain s) false (ffnLayer w l) x

open Rotate90.Scale in
/-- The FFN write in step 12 has squared RMS below the squared depth gain,
for any state received from attention. -/
theorem ffnWrite_meanSquare_lt (w : Weights s) (l : Layer s) (x : Row s ℝ) :
    meanSquare (fun i => ffnBlock w l x i - x i) < gain s ^ 2 := by
  let raw := projectedDown rowEps firstTwelveSites (ffnLayer w l) x
  have write : (fun i => ffnBlock w l x i - x i) =
      projectedScaledWrite rowEps (gain s) { firstTwelveSites with downOutput := true }
        (ffnLayer w l) x := by
    funext i
    change x i + gain s * rmsNorm rowEps raw i - x i = gain s * rmsNorm rowEps raw i
    ring
  have epsPos : 0 < rowEps := by norm_num [rowEps]
  rw [write, (projectedScaledWrite_downOutput_meanSquares epsPos (gain s) firstTwelveSites
    (ffnLayer w l) x).2]
  change gain s ^ 2 * (meanSquare raw / (rowEps + meanSquare raw)) < gain s ^ 2
  have normalized : meanSquare raw / (rowEps + meanSquare raw) < 1 :=
    (div_lt_one (Landscape.Neural.rmsNorm_radicand_pos epsPos raw)).2 (by linarith)
  have gainPos : 0 < gain s := by
    have depthPos : 0 < ((s.layers : ℕ) : ℝ) := by exact_mod_cast s.layers.pos
    unfold gain
    positivity
  simpa only [mul_one] using mul_lt_mul_of_pos_left normalized (by positivity : 0 < gain s ^ 2)

/-- A raw tied matrix product can be followed by the checkpoint's per-class
row divisors, as in Capri-Norm's tied readout in step 12. -/
theorem logits_eq_scaledReadout (w : Weights s) (tokens : Fin (document : ℕ) → Token s)
    (t : Fin (document : ℕ)) (q : Token s) :
    logits w tokens t q = dot realOps (hidden w tokens t) (embedRow w q) /
      Real.sqrt (rowEps + meanSquare (embedRow w q)) := by
  simp only [logits, WithEpsilon.logits, hidden, WithEpsilon.embeddingRow, dot, realOps,
    rmsNorm, Finset.sum_div, ← mul_div_assoc]

/-- LeRoPE Appendix D.2 recovers the checkpoint inside the training window. -/
theorem forward_of_le (w : Weights s) (tokens : Fin (document : ℕ) → Token s)
    (t : Fin (document : ℕ)) (training : ℕ+) (c : ℝ)
    (fits : (document : ℕ) ≤ (training : ℕ)) (passes : MiddlePasses := trainedPasses) :
    forwardWithPasses passes w tokens t training c = WithEpsilon.logits rowEps passes w tokens t := by
  unfold forwardWithPasses WithEpsilon.forward
  rw [Capri.yarnInferenceWeights_of_le training document c w fits]

/-- At fixed document length, the forward logits are determined by the tokens
through the query at every pass budget. YaRN's factors use the shared length. -/
theorem forward_agree (w : Weights s) (x y : Fin (document : ℕ) → Token s)
    (t : Fin (document : ℕ)) (training : ℕ+) (c : ℝ)
    (samePrefix : ∀ i ≤ t, x i = y i) (passes : MiddlePasses := trainedPasses) :
    forwardWithPasses passes w x t training c = forwardWithPasses passes w y t training c := by
  let weights := yarnInferenceWeights training document c w
  let positions : Set (Fin (document : ℕ)) := {i | i ≤ t}
  have blockAgree (l : Layer s) (a b : Fin (document : ℕ) → Row s ℝ)
      (agree : Set.EqOn a b positions) : Set.EqOn (block weights l a) (block weights l b) positions := by
    intro j hj
    have visible : (fun u : Fin (j.val + 1) => a (u.castLE j.isLt)) =
        (fun u : Fin (j.val + 1) => b (u.castLE j.isLt)) := by
      funext u
      apply agree
      change u.val ≤ t.val
      change j.val ≤ t.val at hj
      have hu := u.isLt
      omega
    unfold block WithEpsilon.block
    rw [agree hj, visible]
  have same : Set.EqOn (WithEpsilon.hidden rowEps passes weights x)
      (WithEpsilon.hidden rowEps passes weights y) positions :=
    runStack_eqOn realOps (block weights) id positions blockAgree (fun _ _ h => h) passes _ _
      (fun i hi => congrArg (embeddingRow weights) (samePrefix i hi))
  exact congrArg (fun row q => dot realOps row (embeddingRow weights q)) (same (le_rfl : t ≤ t))

private def tiny : Shape := ⟨2, 1, 1, 4, 4, some 5⟩

example (w : Weights tiny) (x : Row tiny ℝ) :
    meanSquare (fun i => ffnBlock w 2 x i - x i) < gain tiny ^ 2 :=
  ffnWrite_meanSquare_lt w 2 x

example (w : Weights tiny) (tokens : Fin (2 : ℕ+) → Token tiny) :
    forward w tokens 1 = logits w tokens 1 :=
  forward_of_le w tokens 1 tiny.context (1 / 10) (by decide)

example (w : Weights tiny) :
    forwardWithPasses 4 w (document := 8) (fun _ => 0) 1 =
      forwardWithPasses 4 w (document := 8) (fun i => if i ≤ 1 then 0 else 1) 1 := by
  apply forward_agree
  intro i hi
  rw [ite_eq_left hi]

/-- A one-pass budget follows the stored order. Both repeated middle layers
at a two-pass budget use the same raw first-pass message. -/
example (w : Weights tiny) (tokens : Fin (2 : ℕ+) → Token tiny) :
    let saved := block w 0 (fun t => embeddingRow w (tokens t))
    let previous := block w 2 (block w 1 saved)
    let inject := fun (x : Fin (2 : ℕ+) → Row tiny ℝ) t => addWrite realOps (gain tiny) (x t) (previous t)
    WithEpsilon.hidden rowEps 1 w tokens = block w 3 previous ∧
      WithEpsilon.hidden rowEps 2 w tokens =
        block w 3 (block w 2 (inject (block w 1 (inject saved)))) :=
  ⟨rfl, rfl⟩

end Transformer.CapriMilli
