module

public import Transformer.Rotate90.CapriMicro.ZeroEpsilonContinuity
public import Transformer.Rotate90.CapriMicro.FiniteEpsilonScale

/-!
# Stability of the regular zero-epsilon domain

Source: `review/flat_spectrum.md`, *Composing selected-phase large updates*.
Strict inactivity or positive RMS inputs persist under nearby weight
perturbations at a regular zero-epsilon pass.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Landscape.Neural Scale
open CapriMini (residualGain)
open CapriMini.Projected (embedding)
open scoped Topology

private theorem continuous_meanSquare {I : Type*} [Fintype I] :
    Continuous (meanSquare : (I → ℝ) → ℝ) := by
  unfold meanSquare
  exact (continuous_finsetSum _ fun j _ => (continuous_apply j).pow 2).div_const _

variable {pairs ffnWidth depth : ℕ+} {α : Type*} [TopologicalSpace α]
  {w : α → Weights pairs ffnWidth depth} {p : α} {x : α → Channel pairs → ℝ}

private theorem eventually_zeroEpsilonBlockRegular (hw : ContinuousAt w p) (hx : ContinuousAt x p)
    (j : Fin (depth : ℕ)) (h : ZeroEpsilonBlockRegular (CapriNorm.layer (w p) j) (x p)) :
    ∀ᶠ t in 𝓝 p, ZeroEpsilonBlockRegular (CapriNorm.layer (w t) j) (x t) := by
  let up (t : α) := dense (CapriNorm.layer (w t) j).up (x t)
  have hUp : ContinuousAt up p :=
    continuousAt_dense ((CapriNorm.continuous_upLayer j).continuousAt.comp hw) hx
  rcases h with hinactive | ⟨hup, hdown⟩
  · have hnear : ∀ᶠ t in 𝓝 p, ∀ i, up t i < 0 := eventually_all.mpr fun i =>
      (continuousAt_pi.mp hUp i).eventually_lt_const (hinactive i)
    exact hnear.mono fun _ ht => Or.inl ht
  · let u (t : α) := CapriNorm.rectified (CapriNorm.layer (w t) j) (x t)
    have hu : ContinuousAt u p := continuousAt_pi.mpr fun i =>
      continuousAt_const.max (continuousAt_pi.mp hUp i)
    have hpos : ∀ᶠ t in 𝓝 p, 0 < meanSquare (u t) :=
      (continuous_meanSquare.continuousAt.comp hu).eventually_const_lt hup
    have hact := continuousAt_rmsNorm_varying (eps := fun _ : α => 0)
      continuousAt_const hu (by simpa only [zero_add] using hup)
    have hd := continuousAt_dense ((CapriNorm.continuous_downLayer j).continuousAt.comp hw) hact
    have hwrite := (continuous_meanSquare.continuousAt.comp hd).eventually_const_lt hdown
    exact (hpos.and hwrite).mono fun _ ht => Or.inr ht

private theorem eventually_zeroEpsilonStackRegular (hw : ContinuousAt w p) (hx : ContinuousAt x p)
    (layers : List (Fin (depth : ℕ))) (h : ZeroEpsilonStackRegular (w p) layers (x p)) :
    ∀ᶠ t in 𝓝 p, ZeroEpsilonStackRegular (w t) layers (x t) := by
  induction layers generalizing x with
  | nil => exact Eventually.of_forall fun _ => trivial
  | cons j rest ih =>
    obtain ⟨hblock, hrest⟩ := h
    exact (eventually_zeroEpsilonBlockRegular hw hx j hblock).and
      (ih (continuousAt_zeroEpsilonBlock continuousAt_const rfl hw j hx hblock) hrest)

/-- The domain of regular zero-epsilon evaluations at a fixed pair is open.
The active branch only requires positive normalization inputs, so a single
zero Up preactivation does not exclude an otherwise regular block. -/
theorem isOpen_zeroEpsilonRegular (a b : Token) :
    IsOpen {v : Weights pairs ffnWidth depth | ZeroEpsilonRegular v a b} := by
  apply isOpen_iff_mem_nhds.mpr
  intro v hv
  have hEmbedding (q : Token) : ContinuousAt (fun u : Weights pairs ffnWidth depth => embedding u q) v :=
    ((continuous_apply q).comp CapriNorm.continuous_embedding).continuousAt
  have hRows : ∀ᶠ u in 𝓝 v, ∀ q : Token, 0 < meanSquare (embedding u q) :=
    eventually_all.mpr fun q =>
      (continuous_meanSquare.continuousAt.comp (hEmbedding q)).eventually_const_lt (hv.1 q)
  have hrow (q : Token) : ContinuousAt (fun u => CapriNorm.WithEpsilon.rows 0 u q) v :=
    continuousAt_rmsNorm_varying continuousAt_const (hEmbedding q) (by
      simpa only [zero_add] using hv.1 q)
  have hinput : ContinuousAt (fun u => tiedInput (CapriNorm.WithEpsilon.rows 0 u) a b) v := by
    refine continuousAt_pi.mpr fun i => (continuousAt_pi.mp (hrow a) i).add ?_
    unfold rotate90
    split_ifs
    · exact (continuousAt_pi.mp (hrow b) _).neg
    · exact continuousAt_pi.mp (hrow b) _
  exact hRows.and (eventually_zeroEpsilonStackRegular continuousAt_id hinput _ hv.2)

private theorem zeroEpsilonBlockRegular_scale {c : ℝ} (hc : 0 < c)
    (layer : ProjectedLayer (Channel pairs) (Inner ffnWidth)) (x : Channel pairs → ℝ)
    (h : ZeroEpsilonBlockRegular layer x) : ZeroEpsilonBlockRegular (scaleLayer c c layer) x := by
  have hup : dense (scaleLayer c c layer).up x = fun i => c * dense layer.up x i :=
    dense_const_mul c layer.up x
  have hact : CapriNorm.rectified (scaleLayer c c layer) x = fun i => c * CapriNorm.rectified layer x i := by
    change (fun i => max 0 (dense (scaleLayer c c layer).up x i)) = fun i => c * max 0 (dense layer.up x i)
    rw [hup, relu_const_mul hc.le]
  have hdown : dense (scaleLayer c c layer).down (rmsNorm 0 (CapriNorm.rectified (scaleLayer c c layer) x)) =
      fun i => c * dense layer.down (rmsNorm 0 (CapriNorm.rectified layer x)) i := by
    rw [hact, rmsNorm_mul hc, zero_div]
    exact dense_const_mul c layer.down _
  rcases h with hidle | ⟨hu, hd⟩
  · exact Or.inl fun i => by rw [hup]; exact mul_neg_of_pos_of_neg hc (hidle i)
  · exact Or.inr ⟨by rw [hact, meanSquare_mul]; positivity,
      by rw [hdown, meanSquare_mul]; positivity⟩

private theorem zeroEpsilonStackRegular_scale {c : ℝ} (hc : 0 < c)
    (v : Weights pairs ffnWidth depth) (layers : List (Fin (depth : ℕ))) (x : Channel pairs → ℝ)
    (h : ZeroEpsilonStackRegular v layers x) : ZeroEpsilonStackRegular (c • v) layers x := by
  induction layers generalizing x with
  | nil => exact h
  | cons j rest ih =>
    obtain ⟨hblock, hrest⟩ := h
    have hl : CapriNorm.layer (c • v) j = scaleLayer c c (CapriNorm.layer v j) := rfl
    simp only [ZeroEpsilonStackRegular, hl, projectedBlock_uniformScale hc, zero_div]
    exact ⟨zeroEpsilonBlockRegular_scale hc _ _ hblock, ih _ hrest⟩

/-- A positive uniform scale preserves the zero-epsilon regularity of
the packed weights. Every normalized block reaches the same input state. -/
theorem zeroEpsilonRegular_smul {v : Weights pairs ffnWidth depth} {a b : Token} {c : ℝ} (hc : 0 < c)
    (hv : ZeroEpsilonRegular v a b) : ZeroEpsilonRegular (c • v) a b := by
  have hrows : CapriNorm.WithEpsilon.rows 0 (c • v) = CapriNorm.WithEpsilon.rows 0 v := by
    funext q
    change rmsNorm 0 (fun i => c * embedding v q i) = rmsNorm 0 (embedding v q)
    rw [rmsNorm_mul hc, zero_div]
  constructor
  · intro q
    change 0 < meanSquare (fun i => c * embedding v q i)
    rw [meanSquare_mul]
    exact mul_pos (sq_pos_of_pos hc) (hv.1 q)
  · rw [hrows]
    exact zeroEpsilonStackRegular_scale hc v _ _ hv.2

example (a b : Token) : IsOpen {v : Weights 8 16 4 | ZeroEpsilonRegular v a b} :=
  isOpen_zeroEpsilonRegular a b

end Transformer.Rotate90.CapriMicro
