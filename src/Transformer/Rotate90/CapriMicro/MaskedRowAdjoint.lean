module

public import Transformer.Rotate90.CapriMicro.MaskedBlockAdjoint
public import Transformer.Rotate90.CapriMicro.RowAdjointContinuity

/-!
# Row gradient with prescribed backward ReLU flags

Source: the native reverse pass in `CapriMicro.RowAdjoint` and step 12
of “Normalization order and residual scaling matter”. Each reverse
step uses the actual forward state at that layer. The ReLU flags are
the only additional input and are fixed while taking a limit.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural
open CapriMini (residualGain)
open CapriMini.Paired (inputAdjoint rmsTangent)
open CapriMini.Projected (embedding)

variable {pairs ffnWidth depth : ℕ+}

/-- Reverse a list of the row's layer indices with the supplied flags. -/
noncomputable def maskedSuffixPullback (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (mask : Fin (depth : ℕ) → Inner ffnWidth → Bool) :
    List (Fin (depth : ℕ)) → Channel pairs → ℝ
  | [] => terminalCotangent w d
  | j :: rest =>
    (maskedBlockPullback (residualGain depth) (layer w j) (prefixInput w a b j.val)
      (maskedSuffixPullback w a b d mask rest) (mask j)).input

/-- Pull back through one layer after reversing the subsequent layers. -/
noncomputable def maskedLayerPullback (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (mask : Fin (depth : ℕ) → Inner ffnWidth → Bool)
    (j : Fin (depth : ℕ)) :=
  maskedBlockPullback (residualGain depth) (layer w j) (prefixInput w a b j.val)
    (maskedSuffixPullback w a b d mask ((List.finRange _).drop (j.val + 1))) (mask j)

/-- Evaluate the cross-entropy gradient with fixed backward flags. -/
noncomputable def maskedRowGradient (w : Weights pairs ffnWidth depth)
    (a b target : Token) (mask : Fin (depth : ℕ) → Inner ffnWidth → Bool) :
    Weights pairs ffnWidth depth :=
  let d := rowLossCotangent w a b target
  fun
  | .inl (q, i) =>
    let back := maskedSuffixPullback w a b d mask (List.finRange _)
    rmsTangent (embedding w q) (fun c => d q * hidden w a b c + inputAdjoint a b q back c) i
  | .inr (j, .inl (i, k)) => (maskedLayerPullback w a b d mask j).up i k
  | .inr (j, .inr (k, i)) => (maskedLayerPullback w a b d mask j).down k i

private theorem maskedSuffixPullback_eq_native (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (mask : Fin (depth : ℕ) → Inner ffnWidth → Bool)
    (hmask : ∀ j i, mask j i = decide (0 < reluPreactivation w a b j i))
    (k : ℕ) (hk : k ≤ (depth : ℕ)) :
    maskedSuffixPullback w a b d mask ((List.finRange _).drop k) = suffixPullback w a b d k := by
  refine Nat.decreasingInduction (motive := fun n _ =>
    maskedSuffixPullback w a b d mask ((List.finRange _).drop n) = suffixPullback w a b d n)
    (fun n hn ih => ?_) ?_ hk
  · let j : Fin (depth : ℕ) := ⟨n, hn⟩
    have hlt : n < (List.finRange (depth : ℕ)).length := by
      rw [List.length_finRange]
      exact hn
    have hj : (List.finRange (depth : ℕ))[n]'hlt = j := by
      rw [List.getElem_finRange]
      exact Fin.ext rfl
    have hm (i : Inner ffnWidth) :
        mask j i = decide (0 < dense (layer w j).up (prefixInput w a b j.val) i) := hmask j i
    rw [List.drop_eq_getElem_cons hlt, hj, maskedSuffixPullback, ih,
      maskedBlockPullback_eq_native _ _ _ _ _ hm]
    exact (suffixPullback_eq_block_input w a b d j).symm
  · have hl : (List.finRange (depth : ℕ)).drop (depth : ℕ) = [] :=
      List.drop_eq_nil_iff.mpr (by rw [List.length_finRange])
    have hr : (layers w).drop (depth : ℕ) = [] :=
      List.drop_eq_nil_iff.mpr (layers_length w).le
    rw [hl, suffixPullback, hr, maskedSuffixPullback, stackInputPullback]

theorem maskedRowGradient_eq_native (w : Weights pairs ffnWidth depth)
    (a b target : Token) (mask : Fin (depth : ℕ) → Inner ffnWidth → Bool)
    (hmask : ∀ j i, mask j i = decide (0 < reluPreactivation w a b j i)) :
    maskedRowGradient w a b target mask = rowGradient w a b target := by
  let d := rowLossCotangent w a b target
  have hback : maskedSuffixPullback w a b d mask (List.finRange _) = inputCotangent w a b d := by
    simpa only [List.drop_zero, suffixPullback, prefixInput, stackState, List.take_zero, List.foldl_nil,
      inputCotangent] using maskedSuffixPullback_eq_native w a b d mask hmask 0 (Nat.zero_le _)
  have hgrad (j : Fin (depth : ℕ)) : maskedLayerPullback w a b d mask j = layerPullback w a b d j := by
    have hm (i : Inner ffnWidth) :
        mask j i = decide (0 < dense (layer w j).up (prefixInput w a b j.val) i) := hmask j i
    rw [maskedLayerPullback, maskedSuffixPullback_eq_native w a b d mask hmask _ j.isLt,
      suffixPullback_succ_eq_layerOutputCotangent,
      maskedBlockPullback_eq_native _ _ _ _ _ hm]
    rfl
  funext i
  rcases i with ⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩
  · show rmsTangent (embedding w q)
      (fun c => d q * hidden w a b c + inputAdjoint a b q
        (maskedSuffixPullback w a b d mask (List.finRange _)) c) i = _
    rw [hback]
    rfl
  · exact congrArg (fun g : BlockPullback (Channel pairs) (Inner ffnWidth) => g.up i k) (hgrad j)
  · exact congrArg (fun g : BlockPullback (Channel pairs) (Inner ffnWidth) => g.down k i) (hgrad j)

private theorem continuousAt_maskedSuffixPullback (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Weights pairs ffnWidth depth → Token → ℝ)
    (hd : ContinuousAt d w) (mask : Fin (depth : ℕ) → Inner ffnWidth → Bool)
    (l : List (Fin (depth : ℕ))) :
    ContinuousAt (fun v => maskedSuffixPullback v a b (d v) mask l) w := by
  induction l with
  | nil =>
    exact continuousAt_denseAdjoint (continuous_pi fun i => continuous_pi fun q =>
      ((continuous_apply i).comp ((continuous_apply q).comp continuous_rows))) hd
  | cons j l ih =>
    exact (continuousAt_maskedBlockPullback (residualGain depth) (mask j) (continuous_upLayer j)
      (continuous_downLayer j) (continuous_prefixInput a b j.val) ih).1

/-- Each prescribed backward branch extends continuously to a tied gate. -/
theorem continuousAt_maskedRowGradient (w : Weights pairs ffnWidth depth)
    (a b target : Token) (mask : Fin (depth : ℕ) → Inner ffnWidth → Bool) :
    ContinuousAt (fun v => maskedRowGradient v a b target mask) w := by
  let d (v : Weights pairs ffnWidth depth) := rowLossCotangent v a b target
  have hd : ContinuousAt d w := (continuous_rowLossCotangent a b target).continuousAt
  have hs (l : List (Fin (depth : ℕ))) : ContinuousAt
      (fun v => maskedSuffixPullback v a b (d v) mask l) w :=
    continuousAt_maskedSuffixPullback w a b d hd mask l
  have hm (j : Fin (depth : ℕ)) : ContinuousAt (fun v => (maskedLayerPullback v a b (d v) mask j).up) w ∧
      ContinuousAt (fun v => (maskedLayerPullback v a b (d v) mask j).down) w :=
    (continuousAt_maskedBlockPullback (residualGain depth) (mask j) (continuous_upLayer j)
      (continuous_downLayer j) (continuous_prefixInput a b j.val)
      (hs ((List.finRange _).drop (j.val + 1)))).2
  have he (q : Token) :
      ContinuousAt (fun v => rmsTangent (embedding v q)
        (fun i => d v q * hidden v a b i + inputAdjoint a b q
          (maskedSuffixPullback v a b (d v) mask (List.finRange _)) i)) w := by
    apply continuousAt_rmsTangent ((continuous_apply q).comp continuous_embedding)
    apply continuousAt_pi.mpr
    intro i
    apply ((continuousAt_pi.mp hd q).mul (((continuous_apply i).comp (continuous_hidden a b)).continuousAt)).add
    unfold inputAdjoint
    apply ContinuousAt.add
    · split_ifs
      · exact continuousAt_pi.mp (hs (List.finRange _)) i
      · exact continuousAt_const
    · split_ifs
      · apply ContinuousAt.neg
        unfold rotate90
        split_ifs
        · exact (continuousAt_pi.mp (hs (List.finRange _)) _).neg
        · exact continuousAt_pi.mp (hs (List.finRange _)) _
      · exact continuousAt_const
  apply continuousAt_pi.mpr
  rintro (⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩)
  · exact continuousAt_pi.mp (he q) i
  · exact continuousAt_pi.mp (continuousAt_pi.mp (hm j).1 i) k
  · exact continuousAt_pi.mp (continuousAt_pi.mp (hm j).2 k) i

example (w : Weights 8 16 4) (a b target : Token) :=
  maskedRowGradient_eq_native w a b target (fun j i => decide (0 < reluPreactivation w a b j i))
    (fun _ _ => rfl)

end Transformer.Rotate90.CapriMicro.CapriNorm
