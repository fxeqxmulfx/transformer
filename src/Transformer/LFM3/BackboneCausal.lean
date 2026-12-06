module

public import Transformer.LFM3.Backbone

/-!
# Prefix dependence of the LFM3 language model

Liquid AI, LFM3 technical report (arXiv:2612.00514), §3.1, equations (1)–(4).
The causal convolution, both attention masks, and pointwise residual
feed-forward updates preserve agreement on a prefix.
-/

@[expose] public section

namespace Transformer.LFM3

open scoped BigOperators

/-- Agreement up to position t suffices to fix the output at t. -/
def PrefixLocal {n d : ℕ} (f : Feature (Fin n) d → Feature (Fin n) d) : Prop :=
  ∀ (x y : Feature (Fin n) d) (t : Fin n),
    (∀ s : Fin n, s.val ≤ t.val → x s = y s) → f x t = f y t

private theorem conv_prefix {n d kernel : ℕ} (w : ConvWeights d (Fin kernel)) :
    PrefixLocal (w.forward (causalNeighbor (n := n))) := by
  intro x y t h
  have hself := h t (by omega)
  funext c
  unfold ConvWeights.forward project
  apply Finset.sum_congr rfl
  intro i _
  rw [hself]
  dsimp only
  congr 2
  apply Finset.sum_congr rfl
  intro j _
  unfold causalNeighbor
  dsimp only
  split
  · change w.kernel j i * (_ * _) = w.kernel j i * (_ * _)
    let s : Fin n := ⟨t.val - (kernel - 1 - j.val), by omega⟩
    have hs : s.val ≤ t.val := by dsimp [s]; omega
    rw [h s hs]
  · rfl

private theorem attention_prefix {n d kv share pairs : ℕ} (w : AttentionWeights d kv share pairs)
    (keys : Fin n → Finset (Fin n)) (hkeys : ∀ t s, s ∈ keys t → s.val ≤ t.val)
    (angle : Fin n → Fin pairs → ℝ) (gate : Vec d → Fin kv × Fin share → ℝ) :
    PrefixLocal (w.forward normEps keys angle gate) := by
  intro x y t h
  have ht := h t (by omega)
  funext c
  unfold AttentionWeights.forward
  unfold project
  apply Finset.sum_congr rfl
  rintro ⟨head, channel⟩ _
  dsimp only
  rw [ht]
  congr 2
  apply Finset.sum_congr rfl
  intro s hs
  have hs' := h s (hkeys t s hs)
  rw [hs']
  congr 1
  unfold maskedSoftmax
  dsimp only
  rw [hs']
  congr 1
  apply Finset.sum_congr rfl
  intro k hk
  rw [h k (hkeys t k hk)]

example (w : AttentionWeights 4 1 1 2) :
    PrefixLocal (w.forward normEps (windowKeys (n := 4) 256)
      (fun t => rotaryAngle 10000 2 t.val) (fun _ _ => 1)) :=
  attention_prefix w _ (fun t s hs => ((window_boundary t s).mp hs).1) _ _

private theorem layer_prefix {n d hidden : ℕ} {M : Type} {sandwich : Bool}
    (w : LayerWeights d hidden M sandwich)
    (mix : M → Feature (Fin n) d → Feature (Fin n) d)
    (hmix : PrefixLocal (mix w.mixer)) :
    PrefixLocal (w.forward normEps mix) := by
  intro x y t h
  have hm := hmix (fun s => rms normEps w.inputNorm (x s))
    (fun s => rms normEps w.inputNorm (y s)) t (fun s hs => by rw [h s hs])
  unfold LayerWeights.forward
  rw [h t (by omega), hm]

example (w : LayerWeights 4 8 Unit false) :
    PrefixLocal (w.forward normEps (fun _ (x : Feature (Fin 2) 4) => x)) :=
  layer_prefix w _ (fun _ _ t h => h t (by omega))

private theorem stack_prefix {n d depth : ℕ}
    (step : Fin depth → Feature (Fin n) d → Feature (Fin n) d)
    (hstep : ∀ i, PrefixLocal (step i))
    (layers : List (Fin depth)) :
    PrefixLocal (fun x => layers.foldl (fun state i => step i state) x) := by
  induction layers with
  | nil => exact fun _ _ t h => h t (by omega)
  | cons i rest ih =>
    intro x y t h
    change rest.foldl (fun state j => step j state) (step i x) t =
      rest.foldl (fun state j => step j state) (step i y) t
    apply ih
    intro s hs
    exact hstep i x y s (fun k hk => h k (by omega))

example : PrefixLocal (fun (x : Feature (Fin 2) 4) =>
    (List.finRange 3).foldl (fun state _ => state) x) :=
  stack_prefix (fun _ x => x) (fun _ _ _ t h => h t (by omega)) (List.finRange 3)

private theorem temporal_prefix {n d kernel kv share pairs : ℕ}
    (kind : MixerKind) (w : TemporalMixer d kernel kv share pairs kind)
    (keys : Fin n → Finset (Fin n)) (hkeys : ∀ t s, s ∈ keys t → s.val ≤ t.val)
    (angle : Fin n → Fin pairs → ℝ) :
    PrefixLocal (temporalMix kind keys angle w) := by
  cases kind
  · exact conv_prefix w
  · exact attention_prefix w.toAttentionWeights keys hkeys angle
      (fun x h => (1 + Real.exp (-project w.gate x h))⁻¹)
  · exact attention_prefix w.toAttentionWeights keys hkeys angle
      (fun x h => (1 + Real.exp (-project w.gate x h))⁻¹)

example (w : TemporalMixer 4 7 1 1 2 .global) :
    PrefixLocal (temporalMix .global (windowKeys (n := 4) 256)
      (fun t => rotaryAngle 1000000 1 t.val) w) :=
  temporal_prefix .global w _ (fun t s hs => ((window_boundary t s).mp hs).1) _

private theorem backbone_stack_prefix {n : ℕ} (w : BackboneWeights) :
    PrefixLocal (fun (x : Feature (Fin n) Width) => w.hidden x) := by
  let step : Fin backboneSchedule.length → Feature (Fin n) Width → Feature (Fin n) Width :=
    fun i =>
      let kind := backboneSchedule.get i
      let keys := if kind = .window then windowKeys 256 else causalKeys
      (w.layers i).forward normEps (temporalMix kind keys (fun t => backboneAngle kind t.val))
  have hstep (i : Fin backboneSchedule.length) : PrefixLocal (step i) := by
    apply layer_prefix
    apply temporal_prefix
    intro t s hs
    split at hs
    · exact ((window_boundary t s).mp hs).1
    · simpa [causalKeys] using hs
  intro x y t h
  have hstack := stack_prefix step hstep (List.finRange backboneSchedule.length) x y t h
  exact congrArg (rms normEps w.finalNorm) hstack

/-- §3.1, equations (1)–(4). Causal LFM3 gives identical next-token logits
at any position whose token prefix agrees, for arbitrary learned weights. -/
theorem backbone_logits_prefix {n : ℕ} (w : BackboneWeights) (x y : Fin n → Token)
    (t : Fin n) (h : ∀ s : Fin n, s.val ≤ t.val → x s = y s) :
    w.forward x t = w.forward y t := by
  apply congrArg w.logits
  exact backbone_stack_prefix w _ _ t (fun s hs => congrArg w.embedding (h s hs))

example (w : BackboneWeights) :
    w.forward (![1, 2] : Fin 2 → Token) 0 = w.forward (![1, 3] : Fin 2 → Token) 0 := by
  apply backbone_logits_prefix
  intro s hs
  have hzero : s = 0 := by
    apply Fin.ext
    exact Nat.eq_zero_of_le_zero hs
  subst s
  rfl

end Transformer.LFM3
