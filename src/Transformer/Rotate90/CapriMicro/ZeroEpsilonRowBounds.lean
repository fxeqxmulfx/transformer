module

public import Transformer.Rotate90.CapriMicro.ZeroEpsilonPullbackBounds

/-!
# Bounds on a division row gradient near zero RMS epsilon

Source: `review/flat_spectrum.md`, *A large rate followed by near-cancellation
of decay*. Bounded pullbacks propagate through the residual stack, the
tied readout, and the two uses of the normalized operand table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Asymptotics Landscape.Neural Scale
open CapriMini (residualGain softmaxValue)
open CapriMini.Paired (inputAdjoint readoutAdjoint lossCotangent)
open CapriMini.Projected (embedding)
open CapriNorm.WithEpsilon
open scoped Topology

variable {pairs ffnWidth depth : ℕ+}
variable {α : Type*} [TopologicalSpace α] {p : α}
variable {eps : α → ℝ} {w : α → Weights pairs ffnWidth depth}

local notation "BoundedNear" f:arg => (f =O[𝓝 p] (fun _ : α => (1 : ℝ)))

private theorem zeroEpsilonStackRegular_append (v : Weights pairs ffnWidth depth)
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

private theorem boundedNear_zeroEpsilonStackInput (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (indices : List (Fin (depth : ℕ))) {x u : α → Channel pairs → ℝ}
    (hx : ContinuousAt x p) (hu : ∀ i, BoundedNear (fun a => u a i))
    (hreg : ZeroEpsilonStackRegular (w p) indices (x p)) (i : Channel pairs) :
    BoundedNear (fun a => stackInputPullback (eps a) (residualGain depth) (u a)
      (indices.map (CapriNorm.layer (w a))) (x a) i) := by
  induction indices generalizing x i with
  | nil => exact hu i
  | cons j rest ih =>
    obtain ⟨hblock, hrest⟩ := hreg
    have hy := continuousAt_zeroEpsilonBlock heps hzero hw j hx hblock
    have hback k := ih hy (by simpa only [hzero] using hrest) k
    exact (boundedNear_zeroEpsilonBlockPullback heps hzero
      ((CapriNorm.continuous_upLayer j).continuousAt.comp hw)
      ((CapriNorm.continuous_downLayer j).continuousAt.comp hw) hx hback hblock (residualGain depth)).1 i

private theorem boundedNear_inputAdjoint (a b q : Token) {u : α → Channel pairs → ℝ}
    (hu : ∀ i, BoundedNear (fun a => u a i)) (i : Channel pairs) :
    BoundedNear (fun t => inputAdjoint a b q (u t) i) := by
  unfold inputAdjoint rotate90
  apply IsBigO.add
  · split_ifs
    · exact hu i
    · exact isBigO_const_one ℝ 0 _
  · split_ifs
    · simpa only [neg_neg] using hu (i.1, 1)
    · exact (hu (i.1, 0)).neg_left
    · exact isBigO_const_one ℝ 0 _

/-- The full native row pullback is locally bounded at regular zero-epsilon
weights for every locally bounded cotangent on the logits. -/
theorem boundedNear_zeroEpsilonRowPullback (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (a b : Token) (hreg : ZeroEpsilonRegular (w p) a b)
    {d : α → Token → ℝ} (hd : ∀ q, BoundedNear (fun t => d t q)) (i : Coordinate pairs ffnWidth depth) :
    BoundedNear (fun t => rowPullbackAt (eps t) (w t) a b (d t) i) := by
  let E (t : α) := rows (eps t) (w t)
  let x (t : α) := tiedInput (E t) a b
  let u (t : α) := readoutAdjoint (E t) (d t)
  let indices := List.finRange (depth : ℕ)
  let forward (l : List (Fin (depth : ℕ))) (t : α) :=
    (l.map (CapriNorm.layer (w t))).foldl
      (fun v block => projectedBlock (eps t) (residualGain depth) firstTwelveSites block v) (x t)
  have hlayers (t : α) : CapriNorm.layers (w t) = indices.map (CapriNorm.layer (w t)) := by
    simp only [CapriNorm.layers, List.ofFn_eq_map, indices]
  have hE (q : Token) : ContinuousAt (fun t => E t q) p :=
    continuousAt_rmsNorm_varying heps
      (((continuous_apply q).comp CapriNorm.continuous_embedding).continuousAt.comp hw)
      (by rw [hzero, zero_add]; exact hreg.1 q)
  have hx : ContinuousAt x p := by
    refine continuousAt_pi.mpr fun i => (continuousAt_pi.mp (hE a) i).add ?_
    unfold rotate90
    split_ifs
    · exact (continuousAt_pi.mp (hE b) _).neg
    · exact continuousAt_pi.mp (hE b) _
  have hu (i : Channel pairs) : BoundedNear (fun t => u t i) :=
    boundedNear_denseAdjoint (continuousAt_pi.mpr fun k => continuousAt_pi.mpr fun q =>
      continuousAt_pi.mp (hE q) k) hd i
  have hstart : ZeroEpsilonStackRegular (w p) indices (x p) := by
    simpa only [x, E, hzero] using hreg.2
  cases i with
  | inl qi =>
    obtain ⟨q, i⟩ := qi
    have hlast : ContinuousAt (forward indices) p := continuousAt_zeroEpsilonStack heps hzero hw _ hx hstart
    have hback k := boundedNear_zeroEpsilonStackInput heps hzero hw _ hx hu hstart k
    simp only [rowPullbackAt, embeddingPullback, hlayers]
    exact boundedNear_rmsTangent heps
      (((continuous_apply q).comp CapriNorm.continuous_embedding).continuousAt.comp hw)
      (by rw [hzero, zero_add]; exact hreg.1 q)
      (fun k => (boundedNear_mul (hd q) ((continuousAt_pi.mp hlast k).tendsto.isBigO_one ℝ)).add
        (boundedNear_inputAdjoint a b q hback k)) i
  | inr ji =>
    obtain ⟨j, idx⟩ := ji
    let before := indices.take j.val
    let after := indices.drop (j.val + 1)
    have hj : j.val < indices.length := by simp [indices]
    have hj' : indices[j.val]'hj = j := by simp [indices]
    have hsplit : indices = before ++ j :: after := by
      rw [show j :: after = indices.drop j.val by rw [List.drop_eq_getElem_cons hj, hj']]
      exact (List.take_append_drop j.val indices).symm
    have hregular := (zeroEpsilonStackRegular_append (w p) before (j :: after) (x p)).mp
      (hsplit ▸ hstart)
    have hfirst : ContinuousAt (forward before) p :=
      continuousAt_zeroEpsilonStack heps hzero hw _ hx hregular.1
    obtain ⟨hblock, hrest⟩ := hregular.2
    have hblock' : ZeroEpsilonBlockRegular (CapriNorm.layer (w p) j) (forward before p) := by
      simpa only [forward, hzero] using hblock
    have hnext := continuousAt_zeroEpsilonBlock heps hzero hw j hfirst hblock'
    have hback k := boundedNear_zeroEpsilonStackInput heps hzero hw after hnext hu
      (by simpa only [forward, hzero] using hrest) k
    have hpull := boundedNear_zeroEpsilonBlockPullback heps hzero
      ((CapriNorm.continuous_upLayer j).continuousAt.comp hw)
      ((CapriNorm.continuous_downLayer j).continuousAt.comp hw) hfirst hback hblock' (residualGain depth)
    rcases idx with ⟨i, k⟩ | ⟨k, i⟩
    · simpa only [rowPullbackAt, layerPullback, layerInput, hlayers, List.map_take,
        List.map_drop, forward, before, after, x, E, u, Function.comp_apply, CapriNorm.layer]
        using hpull.2.1 i k
    · simpa only [rowPullbackAt, layerPullback, layerInput, hlayers, List.map_take,
        List.map_drop, forward, before, after, x, E, u, Function.comp_apply, CapriNorm.layer]
        using hpull.2.2 k i

/-- Regularity of the forward pass is sufficient to bound the native gradient,
with no continuity of the individual ReLU derivatives required. -/
theorem boundedNear_zeroEpsilonRowGradient (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (a b target : Token) (hreg : ZeroEpsilonRegular (w p) a b)
    (i : Coordinate pairs ffnWidth depth) :
    BoundedNear (fun t => rowGradient (eps t) (w t) a b target i) := by
  have hz := continuousAt_capriLogits_zeroEpsilon heps hzero hw a b hreg
  have hexp (q : Token) := Real.continuous_exp.continuousAt.comp (continuousAt_pi.mp hz q)
  apply boundedNear_zeroEpsilonRowPullback heps hzero hw a b hreg _ i
  intro q
  have hd : ContinuousAt (fun t => lossCotangent (softmaxValue (capriLogits (eps t) (w t) a b)) target q) p := by
    unfold lossCotangent softmaxValue
    exact ((hexp q).div (tendsto_finsetSum Finset.univ fun k _ => hexp k)
      (Landscape.Neural.sum_exp_pos _ q).ne').sub continuousAt_const
  exact hd.tendsto.isBigO_one ℝ

end Transformer.Rotate90.CapriMicro
