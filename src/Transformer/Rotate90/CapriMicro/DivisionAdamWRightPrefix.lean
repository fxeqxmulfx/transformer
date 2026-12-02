module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWPrefixMargin
public import Transformer.Rotate90.CapriMicro.RowRightTangent

/-!
# The right tangent of the native prefix through ReLU ties

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
At a tied gate with nonzero cotangent, a strictly negative preactivation
tangent keeps the gate closed on the positive-rate side. The tangent of
the first `k` updates supplies this test for batch `k`, so the test is
causal, including when a scale coefficient is zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

namespace CapriNorm

variable {pairs ffnWidth depth : ℕ+}

/-- A tied gate with nonzero cotangent may stay closed only along the
chosen right tangent. A locally closed gate is sufficient as well. -/
def rowPullbackGatesStableAlongTangent (w u : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) : Prop :=
  ∀ j i, reluPreactivation w a b j i = 0 → reluRowIncomingCotangent w a b d j i ≠ 0 →
    (∀ᶠ v in 𝓝 w, reluPreactivation v a b j i ≤ 0) ∨
      reluPreactivationRightTangent w u a b j i < 0

theorem rowPullbackGatesStableAlongTangent_of_stable {w u : Weights pairs ffnWidth depth}
    {a b : Token} {d : Token → ℝ} (h : rowPullbackGatesStable w a b d) :
    rowPullbackGatesStableAlongTangent w u a b d := by
  intro j i hp hd
  rcases h j i with hn | hz | hc
  · exact (hn hp).elim
  · exact (hd hz).elim
  · exact Or.inl hc

/-- Only the portion of the weight space approached by the right
curve matters for continuity of the backward pass. -/
theorem continuousWithinAt_rowGradient_alongTangent
    {w : ℝ → Weights pairs ffnWidth depth} {u : Weights pairs ffnWidth depth}
    (hw : ∀ i, HasDerivWithinAt (fun t => w t i) (u i) (Ioi 0) 0) (a b target : Token)
    (hgate : rowPullbackGatesStableAlongTangent (w 0) u a b (rowLossCotangent (w 0) a b target)) :
    ContinuousWithinAt (fun t => rowGradient (w t) a b target) (Ioi 0) 0 := by
  let d := rowLossCotangent (w 0) a b target
  let S : Set (Weights pairs ffnWidth depth) := {v | ∀ j i, reluPreactivation (w 0) a b j i = 0 →
    reluRowIncomingCotangent (w 0) a b d j i ≠ 0 → reluPreactivation v a b j i ≤ 0}
  have hmem : ∀ᶠ v in 𝓝[S] (w 0), v ∈ S := self_mem_nhdsWithin
  have hstable : rowPullbackGatesStableWithin (w 0) a b d S := by
    intro j i
    by_cases hp : reluPreactivation (w 0) a b j i = 0
    · by_cases hz : reluRowIncomingCotangent (w 0) a b d j i = 0
      · exact Or.inr (Or.inl hz)
      · exact Or.inr (Or.inr (hmem.mono fun v hv => hv j i hp hz))
    · exact Or.inl hp
  have hc : ContinuousWithinAt w (Ioi 0) 0 :=
    continuousWithinAt_pi.mpr fun i => (hw i).continuousWithinAt
  have hS : ∀ᶠ t in 𝓝[>] (0 : ℝ), w t ∈ S := by
    change ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ j i, reluPreactivation (w 0) a b j i = 0 →
      reluRowIncomingCotangent (w 0) a b d j i ≠ 0 → reluPreactivation (w t) a b j i ≤ 0
    apply eventually_all.mpr
    intro j
    apply eventually_all.mpr
    intro i
    by_cases hp : reluPreactivation (w 0) a b j i = 0
    · by_cases hz : reluRowIncomingCotangent (w 0) a b d j i = 0
      · exact Eventually.of_forall fun _ _ h => (h hz).elim
      · rcases hgate j i hp hz with hclosed | hdec
        · exact (hc.tendsto.eventually hclosed).mono fun _ h _ _ => h
        · have hd := (hasDerivWithinAt_reluPreactivation_right hw a b j i).neg
          have hb : 0 ≤ -reluPreactivation (w 0) a b j i := by rw [hp, neg_zero]
          have hneg := eventually_pos_of_right_tangent hd hb (fun _ => neg_pos.mpr hdec)
          exact hneg.mono fun _ h _ _ => (neg_pos.mp h).le
    · exact Eventually.of_forall fun _ h _ => (hp h).elim
  exact (continuousWithinAt_rowGradient_of_stable_relu a b target hstable).tendsto.comp
    (tendsto_nhdsWithin_iff.2 ⟨hc, hS⟩)

end CapriNorm

/-- The directional gate test for the rows of an actual scheduled batch. -/
def divisionBatchReLUPullbacksStableAlongTangent (w u : Weights 8 16 4)
    (batch : List (Fin 9312)) : Prop :=
  ∀ slot ∈ batch, let row := Reference.operands slot
    CapriNorm.rowPullbackGatesStableAlongTangent w u row.1 row.2
      (CapriNorm.rowLossCotangent w row.1 row.2 (division97Label row.1 row.2))

theorem divisionBatchReLUPullbacksStableAlongTangent_of_stable {w u : Weights 8 16 4}
    {batch : List (Fin 9312)} (h : divisionBatchReLUPullbacksStable w batch) :
    divisionBatchReLUPullbacksStableAlongTangent w u batch :=
  fun slot hs => CapriNorm.rowPullbackGatesStableAlongTangent_of_stable (h slot hs)

private theorem continuousWithinAt_sum_map {A : Type*} {f : A → ℝ → ℝ} (batch : List A)
    (h : ∀ a ∈ batch, ContinuousWithinAt (f a) (Ioi 0) 0) :
    ContinuousWithinAt (fun t => (batch.map fun a => f a t).sum) (Ioi 0) 0 := by
  induction batch with
  | nil => exact continuousWithinAt_const
  | cons a batch ih =>
    exact (h a (List.mem_cons_self ..)).add (ih fun b hb => h b (List.mem_cons_of_mem a hb))

/-- Continuous minibatch gradients on the positive-rate side follow
from the directional gate test along the preceding weight tangent. -/
theorem continuousWithinAt_divisionBatchGradient_alongTangent
    {w : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => w t i) (u i) (Ioi 0) 0)
    (batch : List (Fin 9312)) (hgate : divisionBatchReLUPullbacksStableAlongTangent (w 0) u batch) :
    ContinuousWithinAt (fun t => divisionBatchGradient CapriMini.epsilon (w t) batch) (Ioi 0) 0 := by
  apply continuousWithinAt_pi.mpr
  intro i
  simp only [divisionBatchGradient, CapriNorm.WithEpsilon.rowGradient_default]
  apply ContinuousWithinAt.div_const
  apply continuousWithinAt_sum_map batch
  intro slot hs
  let row := Reference.operands slot
  exact continuousWithinAt_pi.mp (CapriNorm.continuousWithinAt_rowGradient_alongTangent hw
    row.1 row.2 (division97Label row.1 row.2) (hgate slot hs)) i

/-- For the actual positive-rate prefix, the test at each batch uses
the tangent of the updates strictly before that batch. -/
theorem divisionAdamW_exists_positive_prefix_right_tangent (coeff : ℕ → ℝ) (n : ℕ)
    (hc : ∀ k < n, 0 ≤ coeff k)
    (hgate : ∀ k < n, 0 < k → divisionBatchReLUPullbacksStableAlongTangent
      (divisionAdamWFrozenState 0).weights (divisionAdamWPrefixVelocity coeff k)
      (divisionAdamWFrozenSample k).2) :
    ∃ path : ℝ → ℕ → DivisionAdamWState,
      (∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k)) ∧
      (path 0 n).weights = (divisionAdamWFrozenState 0).weights ∧
      (∀ x > 0, ∀ k < n, 0 < divisionAdamWPrefixRate coeff x k) ∧
      ∀ i, HasDerivWithinAt (fun x => (path x n).weights i) (divisionAdamWPrefixVelocity coeff n i) (Ioi 0) 0 := by
  choose path hpath using fun x k => divisionAdamWContinuation_total (divisionAdamWPrefixRate coeff x) k
  refine ⟨path, hpath, divisionAdamWPrefix_weights_zero coeff hpath n,
    fun _ hx k hk => divisionAdamWPrefixRate_pos coeff hx k (hc k hk), fun i => ?_⟩
  apply divisionAdamW_hasDerivWithinAt_prefix_weights coeff hpath n _ i
  intro k hk hk₀ hd
  apply continuousWithinAt_divisionBatchGradient_alongTangent hd
  rw [divisionAdamWPrefix_weights_zero coeff hpath k]
  exact hgate k hk hk₀

example := divisionAdamW_exists_positive_prefix_right_tangent (fun _ => 1) 1
  (fun _ _ => zero_le_one) (fun _ hk hk₀ => (by omega : False).elim)

end Transformer.Rotate90.CapriMicro
