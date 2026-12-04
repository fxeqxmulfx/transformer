module

public import Transformer.Rotate90.CapriMicro.V1WeightBounds

/-!
# Two-sided bounds for derivatives of all trainable v1 logits

Choose any perturbation of the tied embedding, Up and Down weights. Propagate
row radii along the real mask-675 model and include the readout side of the
same embedding. A coordinate perturbation gives the corresponding entry of
the backward weight gradient, including at a seeded Capri Initialization v1 draw.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.V1

open Scale Landscape.Neural CapriMilli.V1
open CapriMini (epsilon residualGain)
open Envelope

variable {pairs ffn depth : ℕ+}

noncomputable def weightLine (w dw : Weights pairs ffn depth) (t : ℝ) : Weights pairs ffn depth :=
  fun i => w i + t * dw i

/-- The normalized tied row changes on the input side and on the readout side. -/
noncomputable def rowEnvelope (w dw : Weights pairs ffn depth) (q : Token) :
    Envelope (Channel pairs) :=
  let base := WithLp.toLp 2 (CapriMini.Projected.embedding w q)
  let dir := WithLp.toLp 2 (CapriMini.Projected.embedding dw q)
  through (rmsVector epsilon) ⟨base, ‖dir‖⟩

theorem row_covers (w dw : Weights pairs ffn depth) (q : Token) :
    (rowEnvelope w dw q).Covers (fun t => WithLp.toLp 2 (CapriNorm.rows (weightLine w dw t) q)) := by
  let base := WithLp.toLp 2 (CapriMini.Projected.embedding w q)
  let dir := WithLp.toLp 2 (CapriMini.Projected.embedding dw q)
  have h : (⟨base, ‖dir‖⟩ : Envelope (Channel pairs)).Covers (fun t : ℝ => base + t • dir) :=
    ⟨by simp, dir, by simpa using ((hasDerivAt_id' (0 : ℝ)).smul_const dir).const_add base, le_rfl⟩
  exact through_covers h (rmsVector epsilon) (rmsVector_hasFDerivAt (by norm_num [epsilon]) base).differentiableAt

/-- The operand quarter-turn is a fixed Euclidean isometry. -/
noncomputable def turn : Vec (Channel pairs) →L[ℝ] Vec (Channel pairs) :=
  LinearMap.toContinuousLinearMap {
    toFun := fun x => WithLp.toLp 2 (rotate90 x.ofLp)
    map_add' := fun x y => by ext i; exact rotate90_add _ _ i
    map_smul' := fun s x => by ext i; exact rotate90_mul _ _ i }

noncomputable def inputEnvelope (w dw : Weights pairs ffn depth) (a b : Token) :
    Envelope (Channel pairs) :=
  let s := rowEnvelope w dw a
  let r := rowEnvelope w dw b
  ⟨s.value + turn r.value, s.radius + r.radius⟩

theorem input_covers (w dw : Weights pairs ffn depth) (a b : Token) :
    (inputEnvelope w dw a b).Covers (fun t =>
      WithLp.toLp 2 (tiedInput (CapriNorm.rows (weightLine w dw t)) a b)) := by
  obtain ⟨ha,u,hu,hbu⟩ := row_covers w dw a
  obtain ⟨hb,v,hv,hbv⟩ := row_covers w dw b
  have h := hu.add (turn.hasFDerivAt.comp_hasDerivAt 0 hv)
  refine ⟨?_, u+turn v, h, ?_⟩
  · change WithLp.toLp 2 (CapriNorm.rows _ a) + turn (WithLp.toLp 2 (CapriNorm.rows _ b)) = _
    dsimp only at ha hb
    rw [ha,hb]
    rfl
  · have ht : ‖turn v‖ = ‖v‖ := CapriNorm.l2_rotate90 v.ofLp
    exact (norm_add_le _ _).trans (by rw [ht]; exact add_le_add hbu hbv)

variable (w dw : Weights pairs ffn depth)

noncomputable def stateEnvelope (a b : Token) : Envelope (Channel pairs) :=
  (List.finRange (depth : ℕ)).foldl (fun s j => Envelope.layer (residualGain depth)
    (CapriNorm.layer w j) (CapriNorm.layer dw j) s) (inputEnvelope w dw a b)

theorem state_covers (a b : Token) : (stateEnvelope w dw a b).Covers
    (fun t => WithLp.toLp 2 (hidden (weightLine w dw t) a b)) := by
  let g := residualGain depth
  have aux (js : List (Fin (depth : ℕ))) (s : Envelope (Channel pairs)) (f : ℝ → Vec (Channel pairs))
      (hf : s.Covers f) :
      (js.foldl (fun e j => Envelope.layer g (CapriNorm.layer w j) (CapriNorm.layer dw j) e) s).Covers
        (fun t => WithLp.toLp 2 (js.foldl (fun x j =>
          block g (CapriNorm.layer (weightLine w dw t) j) x) (f t).ofLp)) := by
    induction js generalizing s f with
    | nil => exact hf
    | cons j js ih => exact ih _ _ (layer_covers hf g (CapriNorm.layer w j) (CapriNorm.layer dw j))
  unfold stateEnvelope hidden CapriNorm.layers
  simp only [List.ofFn_eq_map, List.foldl_map]
  exact aux _ _ _ (input_covers w dw a b)

/-- A computable-in-real-arithmetic radius for the signed derivative of one
logit along any weight direction. Basis directions isolate individual gradients. -/
noncomputable def weightRadius (a b q : Token) : ℝ :=
  let h := stateEnvelope w dw a b
  let r := rowEnvelope w dw q
  ‖h.value‖ * r.radius + h.radius * ‖r.value‖

theorem weight_derivative_interval (a b q : Token) :
    let f := fun t => logits (weightLine w dw t) a b q
    DifferentiableAt ℝ f 0 ∧ -weightRadius w dw a b q ≤ deriv f 0 ∧
      deriv f 0 ≤ weightRadius w dw a b q := by
  obtain ⟨hs,v,hv,hbv⟩ := state_covers w dw a b
  obtain ⟨hr,u,hu,hbu⟩ := row_covers w dw q
  let h := fun t => WithLp.toLp 2 (hidden (weightLine w dw t) a b)
  let r := fun t => WithLp.toLp 2 (CapriNorm.rows (weightLine w dw t) q)
  have heq : (fun t => logits (weightLine w dw t) a b q) = fun t => Inner.inner ℝ (h t) (r t) := by
    funext t
    simp [h,r,logits,tiedReadout,PiLp.inner_apply,mul_comm]
  change h 0 = _ at hs
  change r 0 = _ at hr
  change HasDerivAt h v 0 at hv
  change HasDerivAt r u 0 at hu
  have hd := hv.inner ℝ hu
  dsimp only
  rw [heq, hd.deriv]
  refine ⟨hd.differentiableAt, abs_le.mp ?_⟩
  rw [hs,hr]
  exact (abs_add_le _ _).trans (add_le_add
    ((abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left hbu (norm_nonneg _)))
    ((abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right hbv (norm_nonneg _))))

/-- At a zero checkpoint both factors of the tied readout vanish. Every
logit and every first-order weight derivative is then zero, so a positive
unconditional lower bound on the gradient norm would be false. -/
theorem zero_checkpoint (dw : Weights pairs ffn depth) (a b q : Token) :
    logits (0 : Weights pairs ffn depth) a b q = 0 ∧
      deriv (fun t => logits (weightLine 0 dw t) a b q) 0 = 0 := by
  have hr (k : Token) : CapriNorm.rows (0 : Weights pairs ffn depth) k = 0 := by
    funext i
    simp [CapriNorm.rows, CapriMini.Projected.embedding, rmsNorm]
  have hz (p : ProjectedLayer (Channel pairs) (Inner ffn)) :
      block (residualGain depth) p 0 = 0 := by
    funext i
    simp [block,downRaw,activated,silu,dense,rmsNorm]
  have hfold (ps : List (ProjectedLayer (Channel pairs) (Inner ffn))) :
      ps.foldl (fun v p => block (residualGain depth) p v) 0 = 0 := by
    induction ps with
    | nil => rfl
    | cons p ps ih => simpa only [List.foldl_cons,hz] using ih
  have hi : tiedInput (CapriNorm.rows (0 : Weights pairs ffn depth)) a b = 0 := by
    funext i
    simp [tiedInput,hr,rotate90]
  have hh : hidden (0 : Weights pairs ffn depth) a b = 0 := by
    unfold hidden
    rw [hi,hfold]
  have hline : weightLine 0 dw 0 = 0 := by funext i; simp [weightLine]
  have hstate := (state_covers 0 dw a b).1
  have hrow := (row_covers 0 dw q).1
  dsimp only at hrow hstate
  rw [hline,hh] at hstate
  rw [hline,hr] at hrow
  have hbound := (weight_derivative_interval 0 dw a b q).2
  simp only [weightRadius, ← hstate, ← hrow, WithLp.toLp_zero, norm_zero, zero_mul,
    mul_zero, add_zero, neg_zero] at hbound
  exact ⟨by simp [logits,tiedReadout,hh], le_antisymm hbound.2 hbound.1⟩

example (seed : UInt32) (i : Coordinate 8 16 4) (a b q : Token) :=
  weight_derivative_interval (seededWeights 8 16 4 seed)
    (fun j => if j = i then 1 else 0) a b q

end Transformer.Rotate90.CapriMicro.V1
