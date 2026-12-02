module

public import Transformer.Rotate90.CapriMicro.MaskedRowAdjoint
public import Transformer.Rotate90.CapriMicro.DivisionAdamWRightPrefix

/-!
# The batch-gradient limit when ReLU gates open on the right

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
A tied gate with a nonzero preactivation slope takes the sign of
that slope for sufficiently small positive scales. Freeze those
backward flags and evaluate the continuous branch at the base
weights. This is the right gradient limit even for an opening gate
whose native pullback at scale zero is closed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

namespace CapriNorm

variable {pairs ffnWidth depth : ℕ+}

/-- The ReLU flag determined by the base activation and its right slope. -/
noncomputable def reluRightMask (w u : Weights pairs ffnWidth depth) (a b : Token)
    (j : Fin (depth : ℕ)) (i : Inner ffnWidth) : Bool :=
  decide (0 < reluPreactivation w a b j i ∨
    (reluPreactivation w a b j i = 0 ∧ 0 < reluPreactivationRightTangent w u a b j i))

/-- A tied slope decides the flag when it is nonzero. A locally closed
gate can also be resolved when its slope is zero. -/
def rowReLUDirectionsResolved (w u : Weights pairs ffnWidth depth) (a b : Token) : Prop :=
  ∀ j i, reluPreactivation w a b j i = 0 →
    reluPreactivationRightTangent w u a b j i ≠ 0 ∨
      ∀ᶠ v in 𝓝 w, reluPreactivation v a b j i ≤ 0

private theorem eventually_reluRightMask {w : ℝ → Weights pairs ffnWidth depth}
    {u : Weights pairs ffnWidth depth}
    (hw : ∀ k, HasDerivWithinAt (fun t => w t k) (u k) (Ioi 0) 0) (a b : Token)
    (hres : rowReLUDirectionsResolved (w 0) u a b) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), reluRightMask (w 0) u a b j i =
      decide (0 < reluPreactivation (w t) a b j i) := by
  let f (t : ℝ) := reluPreactivation (w t) a b j i
  let d := reluPreactivationRightTangent (w 0) u a b j i
  have hd : HasDerivWithinAt f d (Ioi 0) 0 := hasDerivWithinAt_reluPreactivation_right hw a b j i
  change ∀ᶠ t in 𝓝[>] (0 : ℝ), decide (0 < f 0 ∨ (f 0 = 0 ∧ 0 < d)) = decide (0 < f t)
  rcases lt_trichotomy (f 0) 0 with hn | hz | hp
  · filter_upwards [hd.continuousWithinAt.tendsto.eventually_lt_const hn] with t ht
    simp [not_lt.mpr hn.le, hn.ne, not_lt.mpr ht.le]
  · by_cases hpos : 0 < d
    · have he := eventually_pos_of_right_tangent hd hz.ge (fun _ => hpos)
      filter_upwards [he] with t ht
      simp [hz, hpos, ht]
    · have he : ∀ᶠ t in 𝓝[>] (0 : ℝ), f t ≤ 0 := by
        rcases hres j i hz with hn | hclosed
        · have hneg : d < 0 := lt_of_le_of_ne (le_of_not_gt hpos) hn
          have hb : 0 ≤ -f 0 := by rw [hz, neg_zero]
          exact (eventually_pos_of_right_tangent hd.neg hb (fun _ => neg_pos.mpr hneg)).mono
            (fun _ ht => (neg_pos.mp ht).le)
        · have hc : ContinuousWithinAt w (Ioi 0) 0 :=
            continuousWithinAt_pi.mpr fun k => (hw k).continuousWithinAt
          exact hc.tendsto.eventually hclosed
      filter_upwards [he] with t ht
      simp [hz, hpos, not_lt.mpr ht]
  · filter_upwards [hd.continuousWithinAt.tendsto.eventually_const_lt hp] with t ht
    simp [hp, ht]

/-- The true gradient on the right tends to the fixed-mask evaluation
at the base weights. Its value exactly at that point can differ. -/
theorem tendsto_rowGradient_right {w : ℝ → Weights pairs ffnWidth depth}
    {u : Weights pairs ffnWidth depth}
    (hw : ∀ k, HasDerivWithinAt (fun t => w t k) (u k) (Ioi 0) 0) (a b target : Token)
    (hres : rowReLUDirectionsResolved (w 0) u a b) :
    Tendsto (fun t => rowGradient (w t) a b target) (𝓝[>] (0 : ℝ))
      (𝓝 (maskedRowGradient (w 0) a b target (reluRightMask (w 0) u a b))) := by
  let mask := reluRightMask (w 0) u a b
  have hc : ContinuousWithinAt w (Ioi 0) 0 :=
    continuousWithinAt_pi.mpr fun k => (hw k).continuousWithinAt
  refine ((continuousAt_maskedRowGradient (w 0) a b target mask).tendsto.comp hc.tendsto).congr' ?_
  have hm : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ j i, mask j i = decide (0 < reluPreactivation (w t) a b j i) :=
    eventually_all.mpr fun j => eventually_all.mpr fun i => eventually_reluRightMask hw a b hres j i
  filter_upwards [hm] with t ht
  exact maskedRowGradient_eq_native (w t) a b target mask ht

end CapriNorm

/-- The directional gate test on the rows of a scheduled batch. -/
def divisionBatchReLUDirectionsResolved (w u : Weights 8 16 4) (batch : List (Fin 9312)) : Prop :=
  ∀ slot ∈ batch, let row := Reference.operands slot
    CapriNorm.rowReLUDirectionsResolved w u row.1 row.2

/-- The mean of the fixed-mask row gradients using the right flags. -/
noncomputable def divisionDirectionalBatchGradient (w u : Weights 8 16 4)
    (batch : List (Fin 9312)) : Weights 8 16 4 := fun i =>
  (batch.map fun slot =>
    let (a, b) := Reference.operands slot
    CapriNorm.maskedRowGradient w a b (division97Label a b) (CapriNorm.reluRightMask w u a b) i).sum /
      (batch.length : ℝ)

private theorem tendsto_list_sum_map {A : Type*} {f : A → ℝ → ℝ} {g : A → ℝ} (l : List A)
    (h : ∀ a ∈ l, Tendsto (f a) (𝓝[>] (0 : ℝ)) (𝓝 (g a))) :
    Tendsto (fun t => (l.map fun a => f a t).sum) (𝓝[>] (0 : ℝ)) (𝓝 (l.map g).sum) := by
  induction l with
  | nil => exact tendsto_const_nhds
  | cons a l ih =>
    exact (h a (List.mem_cons_self ..)).add (ih fun b hb => h b (List.mem_cons_of_mem a hb))

theorem tendsto_divisionBatchGradient_right {w : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => w t i) (u i) (Ioi 0) 0)
    (batch : List (Fin 9312)) (hres : divisionBatchReLUDirectionsResolved (w 0) u batch) :
    Tendsto (fun t => divisionBatchGradient CapriMini.epsilon (w t) batch) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionDirectionalBatchGradient (w 0) u batch)) := by
  apply tendsto_pi_nhds.mpr
  intro i
  simp only [divisionBatchGradient, divisionDirectionalBatchGradient, CapriNorm.WithEpsilon.rowGradient_default]
  apply Tendsto.div_const
  apply tendsto_list_sum_map batch
  intro slot hs
  let row := Reference.operands slot
  exact tendsto_pi_nhds.mp (CapriNorm.tendsto_rowGradient_right hw row.1 row.2
    (division97Label row.1 row.2) (hres slot hs)) i

example (w : Weights 8 16 4) :=
  tendsto_divisionBatchGradient_right (w := fun _ => w) (u := 0)
    (fun i => hasDerivWithinAt_const 0 (Ioi 0) (w i)) [] (fun _ h => (List.not_mem_nil h).elim)

end Transformer.Rotate90.CapriMicro
