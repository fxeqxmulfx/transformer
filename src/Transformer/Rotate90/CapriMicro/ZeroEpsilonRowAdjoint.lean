module

public import Transformer.Rotate90.CapriMicro.ZeroEpsilonBlockAdjoint
public import Transformer.Rotate90.CapriMicro.ZeroEpsilonRowGates

/-!
# Continuity of the packed row gradient at strict zero-epsilon gates

Source: `review/flat_spectrum.md`, *Forward regularity for the large-weight windows*.
Each active reverse block is continuous in the normalized coordinates.
The tied embedding pullback collects the two operand reads and the readout.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale
open CapriMini (residualGain softmaxValue)
open CapriMini.Paired (inputAdjoint readoutAdjoint lossCotangent)
open CapriMini.Projected (embedding)
open CapriNorm.WithEpsilon

variable {pairs ffnWidth depth : ℕ+}
variable {α : Type*} [TopologicalSpace α] {p : α}
variable {eps : α → ℝ} {w : α → Weights pairs ffnWidth depth}

private theorem continuousAt_zeroEpsilonStackInput (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (indices : List (Fin (depth : ℕ))) {x u : α → Channel pairs → ℝ}
    (hx : ContinuousAt x p) (hu : ContinuousAt u p)
    (hreg : ZeroEpsilonStackRegular (w p) indices (x p))
    (hgate : ZeroEpsilonStackNonzeroGates (w p) indices (x p)) :
    ContinuousAt (fun t => stackInputPullback (eps t) (residualGain depth) (u t)
      (indices.map (CapriNorm.layer (w t))) (x t)) p := by
  induction indices generalizing x with
  | nil => exact hu
  | cons j rest ih =>
    obtain ⟨hblock, hrest⟩ := hreg
    obtain ⟨hnonzero, hgates⟩ := hgate
    have hy := continuousAt_zeroEpsilonBlock heps hzero hw j hx hblock
    have hback := ih hy (by simpa only [hzero] using hrest) (by simpa only [hzero] using hgates)
    exact (continuousAt_zeroEpsilonBlockPullback heps hzero
      ((CapriNorm.continuous_upLayer j).continuousAt.comp hw)
      ((CapriNorm.continuous_downLayer j).continuousAt.comp hw) hx hback hblock hnonzero (residualGain depth)).1

private theorem continuousAt_inputAdjoint_at (a b q : Token) {u : α → Channel pairs → ℝ}
    (hu : ContinuousAt u p) : ContinuousAt (fun t => inputAdjoint a b q (u t)) p := by
  apply continuousAt_pi.mpr
  intro i
  unfold inputAdjoint rotate90
  apply ContinuousAt.add
  · split_ifs
    · exact continuousAt_pi.mp hu i
    · exact continuousAt_const
  · split_ifs
    · simpa only [neg_neg] using (continuousAt_pi.mp hu (i.1, 1))
    · exact (continuousAt_pi.mp hu (i.1, 0)).neg
    · exact continuousAt_const

/-- The native reverse pass for a regular row with strict zero-epsilon
gates is continuous in the weights, input cotangent and RMS epsilon. -/
theorem continuousAt_zeroEpsilonRowPullback (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (a b : Token) (hreg : ZeroEpsilonRegular (w p) a b)
    (hgate : ZeroEpsilonRowNonzeroGates (w p) a b) {d : α → Token → ℝ} (hd : ContinuousAt d p) :
    ContinuousAt (fun t => rowPullbackAt (eps t) (w t) a b (d t)) p := by
  let E (t : α) := rows (eps t) (w t)
  let x (t : α) := tiedInput (E t) a b
  let u (t : α) := readoutAdjoint (E t) (d t)
  let indices := List.finRange (depth : ℕ)
  let forward (l : List (Fin (depth : ℕ))) (t : α) := (l.map (CapriNorm.layer (w t))).foldl
    (fun v block => projectedBlock (eps t) (residualGain depth) firstTwelveSites block v) (x t)
  have hlayers (t : α) : CapriNorm.layers (w t) = indices.map (CapriNorm.layer (w t)) := by
    simp only [CapriNorm.layers, List.ofFn_eq_map, indices]
  have hE : ContinuousAt E p := continuousAt_zeroEpsilonRows heps hzero hw hreg.1
  have hx : ContinuousAt x p := continuousAt_tiedInput_of_rows hE a b
  have hu : ContinuousAt u p := continuousAt_denseAdjoint_varying
    (continuousAt_pi.mpr fun i => continuousAt_pi.mpr fun q =>
      continuousAt_pi.mp (continuousAt_pi.mp hE q) i) hd
  have hstart : ZeroEpsilonStackRegular (w p) indices (x p) := by
    simpa only [x, E, hzero] using hreg.2
  have hgate' : ZeroEpsilonStackNonzeroGates (w p) indices (x p) := by
    simpa only [ZeroEpsilonRowNonzeroGates, x, E, hzero] using hgate
  apply continuousAt_pi.mpr
  intro coord
  cases coord with
  | inl qi =>
    obtain ⟨q, i⟩ := qi
    have hlast : ContinuousAt (forward indices) p := continuousAt_zeroEpsilonStack heps hzero hw _ hx hstart
    let back (t : α) := stackInputPullback (eps t) (residualGain depth) (u t)
      (indices.map (CapriNorm.layer (w t))) (x t)
    have hback : ContinuousAt back p := continuousAt_zeroEpsilonStackInput heps hzero hw _ hx hu hstart hgate'
    have hread := continuousAt_inputAdjoint_at a b q hback
    have hsum : ContinuousAt (fun t j => d t q * forward indices t j + inputAdjoint a b q (back t) j) p :=
      continuousAt_pi.mpr fun j => ((continuousAt_pi.mp hd q).mul (continuousAt_pi.mp hlast j)).add
        (continuousAt_pi.mp hread j)
    have hembed : ContinuousAt (fun t => embedding (w t) q) p :=
      (((continuous_apply q).comp CapriNorm.continuous_embedding).continuousAt.comp hw)
    have h := continuousAt_rmsTangent_varying heps hembed hsum
      (by rw [hzero, zero_add]; exact hreg.1 q)
    have hout (t : α) : projectedLastState (eps t) (residualGain depth) firstTwelveSites
        (CapriNorm.layers (w t)) (embedding (w t)) a b = forward indices t := by
      simp only [projectedLastState, hlayers, forward]
      rfl
    simp only [rowPullbackAt, embeddingPullback, hout]
    simpa only [hlayers] using (continuousAt_pi.mp h i)
  | inr ji =>
    obtain ⟨j, idx⟩ := ji
    let before := indices.take j.val
    let after := indices.drop (j.val + 1)
    have hsplit : indices = before ++ j :: after := split_finRange_at_layer j
    have hregular := (zeroEpsilonStackRegular_append (w p) before (j :: after) (x p)).mp (hsplit ▸ hstart)
    have hgates := (zeroEpsilonStackNonzeroGates_append (w p) before (j :: after) (x p)).mp (hsplit ▸ hgate')
    have hfirst : ContinuousAt (forward before) p :=
      continuousAt_zeroEpsilonStack heps hzero hw _ hx hregular.1
    obtain ⟨hblock, hrest⟩ := hregular.2
    obtain ⟨hpre, hgateRest⟩ := hgates.2
    have hblock' : ZeroEpsilonBlockRegular (CapriNorm.layer (w p) j) (forward before p) := by
      simpa only [forward, hzero] using hblock
    have hpre' (i : Inner ffnWidth) : dense (CapriNorm.layer (w p) j).up (forward before p) i ≠ 0 := by
      simpa only [forward, hzero] using hpre i
    have hnext := continuousAt_zeroEpsilonBlock heps hzero hw j hfirst hblock'
    have hback := continuousAt_zeroEpsilonStackInput heps hzero hw after hnext hu
      (by simpa only [forward, hzero] using hrest) (by simpa only [forward, hzero] using hgateRest)
    have hpull := continuousAt_zeroEpsilonBlockPullback heps hzero
      ((CapriNorm.continuous_upLayer j).continuousAt.comp hw)
      ((CapriNorm.continuous_downLayer j).continuousAt.comp hw) hfirst hback hblock' hpre' (residualGain depth)
    rcases idx with ⟨i, k⟩ | ⟨k, i⟩
    · simpa only [rowPullbackAt, layerPullback, layerInput, hlayers, List.map_take,
        List.map_drop, forward, before, after, x, E, u, Function.comp_apply, CapriNorm.layer]
        using continuousAt_pi.mp (continuousAt_pi.mp hpull.2.1 i) k
    · simpa only [rowPullbackAt, layerPullback, layerInput, hlayers, List.map_take,
        List.map_drop, forward, before, after, x, E, u, Function.comp_apply, CapriNorm.layer]
        using continuousAt_pi.mp (continuousAt_pi.mp hpull.2.2 k) i

/-- Under the same strict forward conditions, the actual cross-entropy
gradient is continuous through the zero-epsilon limit. -/
theorem continuousAt_zeroEpsilonRowGradient (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hw : ContinuousAt w p) (a b target : Token) (hreg : ZeroEpsilonRegular (w p) a b)
    (hgate : ZeroEpsilonRowNonzeroGates (w p) a b) :
    ContinuousAt (fun t => rowGradient (eps t) (w t) a b target) p := by
  have hz := continuousAt_capriLogits_zeroEpsilon heps hzero hw a b hreg
  have hexp (q : Token) := Real.continuous_exp.continuousAt.comp (continuousAt_pi.mp hz q)
  apply continuousAt_zeroEpsilonRowPullback heps hzero hw a b hreg hgate
  apply continuousAt_pi.mpr
  intro q
  unfold lossCotangent softmaxValue
  exact ((hexp q).div (tendsto_finsetSum Finset.univ fun k _ => hexp k)
    (Landscape.Neural.sum_exp_pos _ q).ne').sub continuousAt_const

end Transformer.Rotate90.CapriMicro
