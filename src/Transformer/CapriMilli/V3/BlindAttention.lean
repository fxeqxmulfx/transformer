module

public import Transformer.CapriMilli.V3.Analytic
public import Transformer.CapriMilli.V3.BlindDense

/-!
# An attention that does not read what tells the numbers apart joins nothing at first

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A, for the attention of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`.

An attention sees the rows through its queries, keys and values and in no other way
(`attentionFrom`, `attentionWrite_eq`), and its write is a differentiable function of these and of
the weights (`differentiableAt_attentionFrom`). Let its matrices not read the rows of `unread`, up
to which the visible rows are `Separate`. Then the queries, the keys and the values split
(`Separate.dense`, `splits_projected`), and with them the write (`splits_attentionWrite`): when the
weights begin to move, it changes by a part of `a` plus a part of `b`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Head HeadChannel Layer Row qkEps rowEps ssmaxRowLog)
open Landscape.Neural (analyticAt_dense analyticAt_parameter analyticAt_rmsNorm dense rmsNorm)

variable {shape : Shape}

/-- A head's part of a row, normalized and turned by the position: `turnedHead` after the matrix. -/
noncomputable def turnedPart (weights : Weights shape) (head : Head shape.toShape) (position : ℕ)
    (row : Row shape.toShape ℝ) : HeadChannel shape.toShape → ℝ :=
  let part := rmsNorm qkEps fun channel => row (head, channel)
  fun (side, band) =>
    let angle := turnAngle weights position band
    if side = 0 then part (0, band) * Real.cos angle - part (1, band) * Real.sin angle
    else part (1, band) * Real.cos angle + part (0, band) * Real.sin angle

/-- The score of a key, from the query and the key. -/
noncomputable def scoreFrom (weights : Weights shape) (block : Layer shape.toShape)
    (head : Head shape.toShape) (position : ℕ) (query : Row shape.toShape ℝ)
    (keys : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) : ℝ :=
  weights (.gain block head) * ssmaxRowLog position / √shape.headWidth *
    ∑ channel, turnedPart weights head position query channel *
      turnedPart weights head key (keys key) channel

/-- **The write of an attention, from its query, its keys and its values.** -/
noncomputable def attentionFrom (weights : Weights shape) (block : Layer shape.toShape)
    (position : ℕ) (query : Row shape.toShape ℝ)
    (keys values : Fin (position + 1) → Row shape.toShape ℝ) : Row shape.toShape ℝ :=
  rmsNorm rowEps (dense (fun input output => weights (.out block input output))
    fun (head, channel) => ∑ key, Real.exp (scoreFrom weights block head position query keys key) /
      (∑ other, Real.exp (scoreFrom weights block head position query keys other)) *
        values key (head, channel))

/-- An attention sees the rows through its three projections and in no other way. -/
theorem attentionWrite_eq (weights : Weights shape) (block : Layer shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) :
    attentionWrite weights block position visible = attentionFrom weights block position
      (projected weights block 0 (visible (Fin.last position)))
      (fun key => projected weights block 1 (visible key))
      fun key => projected weights block 2 (visible key) := rfl

section Smooth

variable {P : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P] {place : P}
  {weights : P → Weights shape}

lemma analyticAt_turnedPart
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) place)
    (head : Head shape.toShape) (position : ℕ) {row : P → Row shape.toShape ℝ}
    (row_analytic : ∀ channel, AnalyticAt ℝ (fun other => row other channel) place)
    (channel : HeadChannel shape.toShape) :
    AnalyticAt ℝ (fun other => turnedPart (weights other) head position (row other) channel)
      place := by
  obtain ⟨side, band⟩ := channel
  have part (channel : HeadChannel shape.toShape) := analyticAt_rmsNorm qkEps_pos
    (fun channel => row_analytic (head, channel)) channel
  have angle := analyticAt_turnAngle analytic position band
  have cosine := Real.analyticAt_cos.comp angle
  have sine := Real.analyticAt_sin.comp angle
  by_cases first : side = 0
  · simp only [turnedPart, first, ↓reduceIte]
    exact ((part (0, band)).fun_mul cosine).fun_sub ((part (1, band)).fun_mul sine)
  · simp only [turnedPart, first, ↓reduceIte]
    exact ((part (1, band)).fun_mul cosine).fun_add ((part (0, band)).fun_mul sine)

/-- The write of an attention is analytic in the weights, the query, the keys and the values. -/
lemma analyticAt_attentionFrom
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) place)
    (block : Layer shape.toShape) (position : ℕ) {query : P → Row shape.toShape ℝ}
    {keys values : P → Fin (position + 1) → Row shape.toShape ℝ}
    (query_analytic : ∀ channel, AnalyticAt ℝ (fun other => query other channel) place)
    (keys_analytic : ∀ key channel, AnalyticAt ℝ (fun other => keys other key channel) place)
    (values_analytic : ∀ key channel, AnalyticAt ℝ (fun other => values other key channel) place)
    (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other => attentionFrom (weights other) block position (query other)
      (keys other) (values other) channel) place := by
  have score (head : Head shape.toShape) (key : Fin (position + 1)) : AnalyticAt ℝ (fun other =>
      scoreFrom (weights other) block head position (query other) (keys other) key) place :=
    ((analytic (.gain block head)).fun_mul analyticAt_const).div_const.fun_mul <|
      Finset.analyticAt_fun_sum _ fun channel _ =>
        (analyticAt_turnedPart analytic head position query_analytic channel).fun_mul
          (analyticAt_turnedPart analytic head key (keys_analytic key) channel)
  exact analyticAt_rmsNorm rowEps_pos (analyticAt_dense (fun _ _ => analytic _)
    fun (head, channel) =>
    Finset.analyticAt_fun_sum _ fun key _ => ((score head key).rexp'.fun_div
      (Finset.analyticAt_fun_sum _ fun other _ => (score head other).rexp')
        (Landscape.Neural.sum_exp_pos _ key).ne').fun_mul (values_analytic key (head, channel)))
    channel

/-- What an attention reads: the weights, the query, the keys and the values. -/
abbrev AttentionInput (shape : Shape) (position : ℕ) :=
  EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ ×
    (Fin (position + 1) → Row shape.toShape ℝ) × (Fin (position + 1) → Row shape.toShape ℝ)

/-- **The write of an attention is a differentiable function of all that it reads.** -/
theorem differentiableAt_attentionFrom (block : Layer shape.toShape) (position : ℕ)
    (input : AttentionInput shape position) :
    DifferentiableAt ℝ (fun other : AttentionInput shape position =>
      attentionFrom (WithLp.ofLp other.1) block position other.2.1 other.2.2.1 other.2.2.2)
      input := by
  have third : AnalyticAt ℝ (fun other : AttentionInput shape position => other.2.2) input :=
    analyticAt_snd.comp analyticAt_snd
  refine differentiableAt_pi.2 fun channel => (analyticAt_attentionFrom
    (weights := fun other : AttentionInput shape position => WithLp.ofLp other.1)
    (fun coordinate => (analyticAt_parameter coordinate input.1).comp analyticAt_fst) block position
    (fun channel => ?_) (fun key channel => ?_) (fun key channel => ?_) channel).differentiableAt
  · exact ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) channel).analyticAt _).comp
      (analyticAt_fst.comp analyticAt_snd)
  · exact ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) channel).analyticAt _).comp
      (((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => Row shape.toShape ℝ)
        key).analyticAt _).comp (analyticAt_fst.comp third))
  · exact ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) channel).analyticAt _).comp
      (((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => Row shape.toShape ℝ)
        key).analyticAt _).comp (analyticAt_snd.comp third))

end Smooth

variable {point : EuclideanSpace ℝ (Coordinate shape)} {unread : Submodule ℝ (Row shape.toShape ℝ)}

lemma differentiableAt_coordinate (coordinate : Coordinate shape) :
    DifferentiableAt ℝ (fun other : EuclideanSpace ℝ (Coordinate shape) =>
      WithLp.ofLp other coordinate) point :=
  (analyticAt_parameter coordinate point).differentiableAt

/-- The query, key or value of separate rows splits, when its matrix does not read what separates
them. -/
theorem splits_projected {family : ZMod 97 → (ZMod 97)ˣ → EuclideanSpace ℝ (Coordinate shape) →
      Row shape.toShape ℝ} (separate : Separate unread family point) {block : Layer shape.toShape}
    {role : Fin 3} (blind : ∀ row ∈ unread, projected (WithLp.ofLp point) block role row = 0) :
    Splits (fun numerator denominator other =>
      projected (WithLp.ofLp other) block role (family numerator denominator other)) point :=
  separate.dense (fun _ _ => differentiableAt_coordinate _) blind

/-- **The write of an attention splits** when its matrices do not read what separates the visible
rows. -/
theorem splits_attentionWrite {position : ℕ} {visible : Fin (position + 1) → ZMod 97 → (ZMod 97)ˣ →
      EuclideanSpace ℝ (Coordinate shape) → Row shape.toShape ℝ}
    (separate : ∀ key, Separate unread (visible key) point) {block : Layer shape.toShape}
    (blind : ∀ role, ∀ row ∈ unread, projected (WithLp.ofLp point) block role row = 0) :
    Splits (fun numerator denominator other => attentionWrite (WithLp.ofLp other) block position
      fun key => visible key numerator denominator other) point :=
  ((Splits.const differentiableAt_id).prodMk
    ((splits_projected (separate (Fin.last position)) (blind 0)).prodMk
      ((Splits.pi fun key => splits_projected (separate key) (blind 1)).prodMk
        (Splits.pi fun key => splits_projected (separate key) (blind 2))))).map
    (differentiableAt_attentionFrom block position)

end Transformer.CapriMilli.V3
