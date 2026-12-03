module

public import Transformer.Rotate90.CapriMicro.FiniteEpsilonRowGradient
public import Transformer.Rotate90.CapriMicro.Continuity

/-!
# Continuity at zero RMS epsilon

Source: `review/flat_spectrum.md`, *Large positive rates and zero RMS epsilon*.
The mask-675 forward pass depends continuously on the weights and RMS epsilon
at a zero-epsilon evaluation with positive mean squares in active blocks.
Blocks with strictly negative Up preactivations are locally inactive.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Landscape.Neural Scale
open CapriMini (residualGain)
open CapriMini.Projected (embedding)

theorem continuousAt_rmsNorm_varying {α I : Type*} [TopologicalSpace α] [Fintype I]
    {eps : α → ℝ} {x : α → I → ℝ} {p : α}
    (heps : ContinuousAt eps p) (hx : ContinuousAt x p)
    (hpos : 0 < eps p + meanSquare (x p)) :
    ContinuousAt (fun a => rmsNorm (eps a) (x a)) p := by
  have hmean : Continuous (meanSquare : (I → ℝ) → ℝ) := by
    unfold meanSquare
    exact (continuous_finsetSum _ fun j _ => (continuous_apply j).pow 2).div_const _
  have hden := Real.continuous_sqrt.continuousAt.comp (heps.add (hmean.continuousAt.comp hx))
  refine continuousAt_pi.mpr fun i => ?_
  exact (continuousAt_pi.mp hx i).div hden (Real.sqrt_pos.2 hpos).ne'

theorem continuousAt_dense {α C H : Type*} [TopologicalSpace α] [Fintype C]
    {A : α → C → H → ℝ} {v : α → C → ℝ} {p : α}
    (hA : ContinuousAt A p) (hv : ContinuousAt v p) :
    ContinuousAt (fun a => dense (A a) (v a)) p :=
  (CapriNorm.continuous_dense continuous_fst continuous_snd).continuousAt.comp (hA.prodMk hv)

variable {pairs ffnWidth depth : ℕ+}

/-- An inactive block has zero residual write in a neighborhood. An active block
needs a positive mean square at both RMS sites. -/
def ZeroEpsilonBlockRegular (block : ProjectedLayer (Channel pairs) (Inner ffnWidth))
    (x : Channel pairs → ℝ) : Prop :=
  let rectified := CapriNorm.rectified block x
  (∀ j, dense block.up x j < 0) ∨
    (0 < meanSquare rectified ∧ 0 < meanSquare (dense block.down (rmsNorm 0 rectified)))

/-- Each block is regular at the zero-epsilon state reached by the stack. -/
def ZeroEpsilonStackRegular (w : Weights pairs ffnWidth depth) :
    List (Fin (depth : ℕ)) → (Channel pairs → ℝ) → Prop
  | [], _ => True
  | j :: rest, x =>
    let block := CapriNorm.layer w j
    ZeroEpsilonBlockRegular block x ∧
    ZeroEpsilonStackRegular w rest (projectedBlock 0 (residualGain depth) firstTwelveSites block x)

/-- All tied rows have positive mean square, and each block at this
operand pair has positive normalization inputs or is strictly inactive. -/
def ZeroEpsilonRegular (w : Weights pairs ffnWidth depth) (a b : Token) : Prop :=
  (∀ q : Token, 0 < meanSquare (embedding w q)) ∧
  ZeroEpsilonStackRegular w (List.finRange depth) (tiedInput (CapriNorm.WithEpsilon.rows 0 w) a b)

/-- Regularity of a concatenated stack gives regularity of both segments,
starting the second at the zero-epsilon output of the first. -/
theorem zeroEpsilonStackRegular_append (v : Weights pairs ffnWidth depth)
    (first rest : List (Fin (depth : ℕ))) (x : Channel pairs → ℝ) :
    ZeroEpsilonStackRegular v (first ++ rest) x ↔
      ZeroEpsilonStackRegular v first x ∧
        ZeroEpsilonStackRegular v rest ((first.map (CapriNorm.layer v)).foldl
          (fun a b => projectedBlock 0 (residualGain depth) firstTwelveSites b a) x) := by
  induction first generalizing x with
  | nil => simp [ZeroEpsilonStackRegular]
  | cons j first ih =>
    simp only [List.cons_append, ZeroEpsilonStackRegular, List.map_cons, List.foldl_cons,
      ih, and_assoc]

variable {α : Type*} [TopologicalSpace α]
variable {eps : α → ℝ} {w : α → Weights pairs ffnWidth depth} {p : α}

theorem continuousAt_zeroEpsilonBlock (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (j : Fin (depth : ℕ)) {x : α → Channel pairs → ℝ}
    (hx : ContinuousAt x p)
    (hreg : ZeroEpsilonBlockRegular (CapriNorm.layer (w p) j) (x p)) :
    ContinuousAt (fun a => projectedBlock (eps a) (residualGain depth) firstTwelveSites
      (CapriNorm.layer (w a) j) (x a)) p := by
  let up := fun a => dense (CapriNorm.layer (w a) j).up (x a)
  have hUp : ContinuousAt up p :=
    continuousAt_dense ((CapriNorm.continuous_upLayer j).continuousAt.comp hw) hx
  rcases hreg with hinactive | ⟨hup, hdown⟩
  · have hnear : ∀ᶠ a in nhds p, ∀ i, up a i < 0 := eventually_all.mpr fun i =>
      (continuousAt_pi.mp hUp i).eventually_lt_const (hinactive i)
    apply hx.congr
    filter_upwards [hnear] with a ha
    have hrect : (fun i => max 0 (up a i)) = 0 := funext fun i => max_eq_left (ha i).le
    rw [projectedBlock_firstTwelve_eq]
    change x a = (fun i => x a i + residualGain depth *
      rmsNorm (eps a) (dense (CapriNorm.layer (w a) j).down
        (rmsNorm (eps a) (fun j => max 0 (up a j)))) i)
    rw [hrect]
    funext i
    simp [rmsNorm, dense]
  · have hrect : ContinuousAt (fun a i => max 0 (up a i)) p := continuousAt_pi.mpr fun i =>
      continuousAt_const.max (continuousAt_pi.mp hUp i)
    have hact := continuousAt_rmsNorm_varying heps hrect (by
      rw [hzero, zero_add]
      exact hup)
    have hDown := continuousAt_dense
      ((CapriNorm.continuous_downLayer j).continuousAt.comp hw) hact
    have hwrite := continuousAt_rmsNorm_varying heps hDown (by
      rw [hzero, zero_add]
      exact hdown)
    simp_rw [projectedBlock_firstTwelve_eq]
    exact continuousAt_pi.mpr fun i => (continuousAt_pi.mp hx i).add
      (continuousAt_const.mul (continuousAt_pi.mp hwrite i))

theorem continuousAt_zeroEpsilonStack (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (layers : List (Fin (depth : ℕ))) {x : α → Channel pairs → ℝ}
    (hx : ContinuousAt x p) (hreg : ZeroEpsilonStackRegular (w p) layers (x p)) :
    ContinuousAt (fun a => (layers.map (CapriNorm.layer (w a))).foldl
      (fun v block => projectedBlock (eps a) (residualGain depth) firstTwelveSites block v)
      (x a)) p := by
  induction layers generalizing x with
  | nil => exact hx
  | cons j rest ih =>
    obtain ⟨hblock, hrest⟩ := hreg
    simp only [List.map_cons, List.foldl_cons]
    exact ih (continuousAt_zeroEpsilonBlock heps hzero hw j hx hblock)
      (by simpa only [hzero] using hrest)

/-- Positive mean square of the tied rows at zero epsilon gives continuity
of the normalized rows along the varying-epsilon path. -/
theorem continuousAt_zeroEpsilonRows (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (hrows : ∀ q : Token, 0 < meanSquare (embedding (w p) q)) :
    ContinuousAt (fun t => CapriNorm.WithEpsilon.rows (eps t) (w t)) p := by
  apply continuousAt_pi.mpr
  intro q
  exact continuousAt_rmsNorm_varying heps
    (((continuous_apply q).comp CapriNorm.continuous_embedding).continuousAt.comp hw)
    (by simpa only [hzero, zero_add] using hrows q)

/-- The tied operand sum of continuous normalized rows is continuous. -/
theorem continuousAt_tiedInput_of_rows {rows : α → Token → Channel pairs → ℝ}
    (hrows : ContinuousAt rows p) (a b : Token) : ContinuousAt (fun t => tiedInput (rows t) a b) p := by
  refine continuousAt_pi.mpr fun i => (continuousAt_pi.mp (continuousAt_pi.mp hrows a) i).add ?_
  unfold rotate90
  split_ifs
  · exact (continuousAt_pi.mp (continuousAt_pi.mp hrows b) _).neg
  · exact continuousAt_pi.mp (continuousAt_pi.mp hrows b) _

/-- The logits at one operand pair depend continuously on a varying epsilon
and varying weights at a regular zero-epsilon evaluation. ReLU gates may
vanish at individual coordinates. -/
theorem continuousAt_capriLogits_zeroEpsilon (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (a b : Token) (hreg : ZeroEpsilonRegular (w p) a b) :
    ContinuousAt (fun t => capriLogits (eps t) (w t) a b) p := by
  have hrows := continuousAt_zeroEpsilonRows heps hzero hw hreg.1
  have hinput := continuousAt_tiedInput_of_rows hrows a b
  have hlast := continuousAt_zeroEpsilonStack heps hzero hw (List.finRange depth) hinput
    (by simpa only [hzero] using hreg.2)
  rw [show (fun t => capriLogits (eps t) (w t) a b) = (fun t =>
      tiedReadout (CapriNorm.WithEpsilon.rows (eps t) (w t))
        (((List.finRange depth).map (CapriNorm.layer (w t))).foldl (fun v block =>
          projectedBlock (eps t) (residualGain depth) firstTwelveSites block v)
          (tiedInput (CapriNorm.WithEpsilon.rows (eps t) (w t)) a b))) by
    simp only [capriLogits, projectedLogits, projectedLastState, CapriNorm.layers, List.ofFn_eq_map]
    rfl]
  refine continuousAt_pi.mpr fun q => ?_
  have hreadout : Continuous (fun v : (Channel pairs → ℝ) × (Channel pairs → ℝ) =>
      ∑ i, v.1 i * v.2 i) := continuous_finsetSum _ fun i _ =>
    ((continuous_apply i).comp continuous_fst).mul ((continuous_apply i).comp continuous_snd)
  exact hreadout.continuousAt.comp (hlast.prodMk (continuousAt_pi.mp hrows q))

example : ContinuousAt (fun t : ℝ => rmsNorm t (fun _ : Fin 1 => 1)) 0 :=
  continuousAt_rmsNorm_varying continuous_id.continuousAt continuousAt_const
    (by norm_num [meanSquare])

example : ZeroEpsilonBlockRegular (pairs := 1) (ffnWidth := 1)
    ⟨fun _ _ => -1, fun _ _ => 0⟩ (fun _ => 1) := by
  left
  intro i
  change (∑ _ : Fin 1 × Fin 2, (1 : ℝ) * (-1)) < 0
  norm_num [Finset.sum_const, Fintype.card_prod]

end Transformer.Rotate90.CapriMicro
