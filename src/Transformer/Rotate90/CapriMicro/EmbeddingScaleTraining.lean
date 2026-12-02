module

public import Transformer.Rotate90.CapriMicro.EmbeddingScale

/-!
# Training Capri-norm from a rescaled embedding table

Source: “Can we drop the √2 from Capri-norm’s embeddings?” in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`.

`capriLogits eps` is the Capri-norm forward pass with epsilon `eps` in every RMSNorm. At
the model's epsilon it is `CapriNorm.logits` (`capriLogits_epsilon`). At `eps = 0` it
ignores any positive scale of the table (`capriLogits_zero_embeddingScale`), so every loss
of those logits does, whatever the minibatch of each step. AdamW from a table `c` times
larger is then exactly `c` times AdamW from the original table whose table coordinates use
learning rate `rate / c`, decay `c * decay` and epsilon `c * eps`; the FFN coordinates keep
their settings and their trajectories (`adamW_embeddingScale`). For the Capri-micro
initializer, `c = √2` against the table of variance `1 / width` (`adamW_initialWeights`).
The equality is exact only with RMSNorm epsilon zero; at `10⁻⁵` the rows differ by the
factor of `rows_sqrtTwo`.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale Grokking.AdamW
open CapriMini.Projected (embedding)

/-- With epsilon zero and normalized table rows, the projected logits ignore a positive
scale of the table. -/
theorem projectedLogits_zero_mul {K V H : Type*} [Fintype K] [Fintype V] [Fintype H]
    {c : ℝ} (hc : 0 < c) (gain : ℝ) {sites : ProjectedSites}
    (hrows : sites.embeddingRows = true) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) :
    projectedLogits 0 gain sites layers (fun q i => c * E q i) a b =
      projectedLogits 0 gain sites layers E a b := by
  have h : ∀ q, normAt 0 sites.embeddingRows (fun i => c * E q i) =
      normAt 0 sites.embeddingRows (E q) := by
    intro q
    simp only [normAt, hrows, ite_true, rmsNorm_mul hc, zero_div]
  simp only [projectedLogits, projectedLastState, h]

variable {pairs ffnWidth depth : ℕ+}

/-- The Capri-norm forward pass with epsilon `eps` in every RMSNorm. -/
noncomputable def capriLogits (eps : ℝ) (w : Weights pairs ffnWidth depth) (a b : Token) :
    Token → ℝ :=
  projectedLogits eps (CapriMini.residualGain depth) firstTwelveSites (CapriNorm.layers w)
    (embedding w) a b

/-- At the model's epsilon this is Capri-norm's forward pass. -/
theorem capriLogits_epsilon (w : Weights pairs ffnWidth depth) :
    capriLogits CapriMini.epsilon w = CapriNorm.logits w :=
  rfl

/-- With epsilon zero, Capri-norm's logits ignore a positive scale of the table. -/
theorem capriLogits_zero_embeddingScale {c : ℝ} (hc : 0 < c)
    (w : Weights pairs ffnWidth depth) :
    capriLogits 0 (fun j => embeddingScale c j * w j) = capriLogits 0 w := by
  funext a b
  rw [capriLogits, capriLogits, layers_embeddingScale, embedding_embeddingScale]
  exact projectedLogits_zero_mul hc _ (by decide) _ _ a b

open scoped Classical in
/-- AdamW on losses of the epsilon-zero Capri-norm logits from a table `c > 0` times
larger is `c` times AdamW from the original table with the table's learning rate divided
by `c` and its decay and epsilon multiplied by `c`. -/
theorem adamW_embeddingScale {c : ℝ} (hc : 0 < c)
    (loss : ℕ → (Token → Token → Token → ℝ) → ℝ) (b1 b2 : ℝ)
    (eps decay : Coordinate pairs ffnWidth depth → ℝ)
    (rate : ℕ → Coordinate pairs ffnWidth depth → ℝ) (start : Weights pairs ffnWidth depth)
    (t : ℕ) (i : Coordinate pairs ffnWidth depth) :
    coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2 eps decay
        rate (fun j => embeddingScale c j * start j) t i =
      (coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2
        (fun j => embeddingScale c j * eps j) (fun j => embeddingScale c j * decay j)
        (fun n j => rate n j / embeddingScale c j) start t i).rescale (embeddingScale c i) :=
  coordinateRun_invariant (fun j => by cases j <;> simp [embeddingScale, hc])
    (fun n w => by rw [capriLogits_zero_embeddingScale hc]) b1 b2 eps decay rate start t i

open scoped Classical in
/-- The Capri-micro initializer trains, with epsilon zero, as `√2` times the table of
variance `1 / width` whose learning rate is divided by `√2` and whose decay and epsilon are
multiplied by `√2`. -/
theorem adamW_initialWeights (seed : UInt32)
    (loss : ℕ → (Token → Token → Token → ℝ) → ℝ) (b1 b2 : ℝ)
    (eps decay : Coordinate pairs ffnWidth depth → ℝ)
    (rate : ℕ → Coordinate pairs ffnWidth depth → ℝ) (t : ℕ)
    (i : Coordinate pairs ffnWidth depth) :
    coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2 eps decay
        rate (initialWeights pairs ffnWidth depth seed) t i =
      (coordinateRun (fun n => partialDeriv fun w => loss n (capriLogits 0 w)) b1 b2
        (fun j => embeddingScale (Real.sqrt 2) j * eps j)
        (fun j => embeddingScale (Real.sqrt 2) j * decay j)
        (fun n j => rate n j / embeddingScale (Real.sqrt 2) j)
        (unitRowWeights pairs ffnWidth depth seed) t i).rescale
          (embeddingScale (Real.sqrt 2) i) := by
  rw [initialWeights_eq_embeddingScale]
  exact adamW_embeddingScale (by positivity) loss b1 b2 eps decay rate _ t i

example (w : Weights 16 32 8) :
    capriLogits 0 (fun j => embeddingScale (Real.sqrt 2) j * w j) = capriLogits 0 w :=
  capriLogits_zero_embeddingScale (by positivity) w

example (E : Fin 3 → Channels (Fin 2) → ℝ) :
    projectedLogits 0 1 firstTwelveSites ([] : List (ProjectedLayer (Channels (Fin 2)) (Fin 4)))
        (fun q i => 2 * E q i) 0 1 =
      projectedLogits 0 1 firstTwelveSites
        ([] : List (ProjectedLayer (Channels (Fin 2)) (Fin 4))) E 0 1 :=
  projectedLogits_zero_mul two_pos 1 (by decide) [] E 0 1

open scoped Classical in
/-- Here every step's loss is the class-0 logit for `a = 0` and `b = 1`; the theorem
allows any function of the logits. -/
example (t : ℕ) (i : Coordinate 16 32 8) :
    coordinateRun (fun n => partialDeriv fun w => (fun _ z => z 0 1 0) n (capriLogits 0 w))
        (9 / 10) (98 / 100) (fun _ => 1 / 10 ^ 8) (fun _ => 1 / 10 ^ 4) (fun _ _ => 1 / 10)
        (fun j => embeddingScale 2 j * initialWeights 16 32 8 11 j) t i =
      (coordinateRun (fun n => partialDeriv fun w => (fun _ z => z 0 1 0) n (capriLogits 0 w))
        (9 / 10) (98 / 100) (fun j => embeddingScale 2 j * (1 / 10 ^ 8))
        (fun j => embeddingScale 2 j * (1 / 10 ^ 4)) (fun _ j => 1 / 10 / embeddingScale 2 j)
        (initialWeights 16 32 8 11) t i).rescale (embeddingScale 2 i) :=
  adamW_embeddingScale two_pos (fun _ z => z 0 1 0) _ _ _ _ _ _ t i

end Transformer.Rotate90.CapriMicro
