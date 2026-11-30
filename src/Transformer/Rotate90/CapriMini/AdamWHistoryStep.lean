module

public import Transformer.Rotate90.CapriMini.AdamWHistory

/-!
# Directed optimizer steps retaining shared AdamW errors

Propagate the old terms through the signed parameter and buffer update.
The current gradient supplies one term and rounding the new center adds
three independent remainders. Intersect the projection with the direct box.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Grokking.AdamW

variable {bits : ℕ}

def rebaseAdamWHistory (H : AdamWHistory bits) (B : AdamWOffsetBounds bits)
    (R : ScalarStateBounds bits) (G G₀ : DyadicBounds bits) : AdamWHistory bits :=
  let center := R.midpoint
  let rounding := adamwAxisTerms (scalarStateOffsetBounds R (adamwCenterBox bits center))
  let gradient := (Vector.ofFn B.gradient, G.add G₀.neg)
  let earlier := H.terms.map (transportAdamWTerm B.transport)
  ⟨center, compressAdamWTerms (rounding ++ gradient :: earlier)⟩

theorem rebaseAdamWHistory_sound {H : AdamWHistory bits} {B : AdamWOffsetBounds bits}
    {R : ScalarStateBounds bits} {G G₀ : DyadicBounds bits} {s a r : ScalarState}
    {T : Matrix (Fin 3) (Fin 3) ℝ} {f : Fin 3 → ℝ} {g g₀ : ℝ}
    (hH : H.Encloses s) (hR : R.Encloses r)
    (hT : ∀ i j, (B.transport i j).Holds (T i j)) (hf : ∀ i, (B.gradient i).Holds (f i))
    (hG : G.Holds g) (hG₀ : G₀.Holds g₀)
    (hStep : adamwOffsets a r =
      T.mulVec (adamwOffsets s (adamwCenterState bits H.center s.clock)) + (g - g₀) • f) :
    (rebaseAdamWHistory H B R G G₀).Encloses a := by
  obtain ⟨_, ts, ht, hOld⟩ := hH
  let c := adamwCenterState bits R.midpoint a.clock
  obtain ⟨rs, hr, hRound⟩ := adamwAxisTerms_sound
    (scalarStateOffsetBounds_sound hR (adamwCenterBox_sound bits R.midpoint a.clock))
  have hTransport := transportAdamWTerms_sound hT ht
  have hGradient : AdamWBoundTerm.Encloses (Vector.ofFn B.gradient, G.add G₀.neg) (f, g - g₀) := by
    refine ⟨fun i => ?_, ?_⟩
    · simpa only [Vector.get_ofFn] using hf i
    · change (G.add G₀.neg).Holds (g - g₀)
      rw [sub_eq_add_neg]
      exact DyadicBounds.add_sound hG (DyadicBounds.neg_sound hG₀)
  have hTerms := appendAdamWTerms hr (.cons hGradient hTransport)
  obtain ⟨us, hu, hSum⟩ := compressAdamWTerms_sound hTerms
  refine ⟨R.midpoint_variance_nonneg, us, hu, ?_⟩
  change adamwOffsets a c = adamwTermSum us
  rw [adamwOffsets_add a r c, hStep, hOld, hSum, adamwTermSum_append, hRound]
  congr 1
  change T.mulVec (adamwTermSum ts) + (g - g₀) • f =
    (g - g₀) • f + adamwTermSum (ts.map fun t => (T.mulVec t.1, t.2))
  rw [adamwTermSum_transport, add_comm]

/-- Signed history update with a direct fallback if the secant cannot be
bounded. The direct argument encloses the updated actual state. -/
def adamwHistoryStep (C : AdamWStepCoefficients bits) (H : AdamWHistory bits)
    (direct : ScalarStateBounds bits) (G : DyadicBounds bits) :
    ScalarStateBounds bits × AdamWHistory bits :=
  let G₀ := DyadicBounds.point ((G.lo + G.hi) / 2) bits
  let next := (scalarStateStepBounds C (adamwCenterBox bits H.center) G₀).bind fun reference =>
    (adamwOffsetBounds C direct reference G G₀).map fun coeffs =>
      rebaseAdamWHistory H coeffs reference G G₀
  match next with
  | none => (direct, adamwHistoryStart direct)
  | some H' => (direct.intersect (adamwHistoryProjection H'), H')

theorem adamwHistoryStep_sound {C : AdamWStepCoefficients bits} {G : DyadicBounds bits}
    {H : AdamWHistory bits} {direct : ScalarStateBounds bits} {s : ScalarState}
    {b1 b2 eps decay rate g : ℝ}
    (hC : C.Encloses b1 b2 eps decay rate s.clock) (hH : H.Encloses s) (hG : G.Holds g)
    (hb2 : 0 ≤ b2) (hb2' : b2 < 1) (hv : 0 ≤ s.variance)
    (hDirect : direct.Encloses (scalarNativeStep b1 b2 eps decay rate s g)) :
    let result := adamwHistoryStep C H direct G
    let next := scalarNativeStep b1 b2 eps decay rate s g
    result.1.Encloses next ∧ result.2.Encloses next := by
  let k := (G.lo + G.hi) / 2
  let G₀ := DyadicBounds.point k bits
  let g₀ : ℝ := (k : ℝ) / DyadicBounds.scaleAt bits
  let s₀ := adamwCenterState bits H.center s.clock
  have fallback := And.intro hDirect (adamwHistoryStart_sound hDirect)
  change (let next := (scalarStateStepBounds C (adamwCenterBox bits H.center) G₀).bind fun R =>
      (adamwOffsetBounds C direct R G G₀).map fun B => rebaseAdamWHistory H B R G G₀
    let result := match next with
      | none => (direct, adamwHistoryStart direct)
      | some H' => (direct.intersect (adamwHistoryProjection H'), H')
    result.1.Encloses (scalarNativeStep b1 b2 eps decay rate s g) ∧
      result.2.Encloses (scalarNativeStep b1 b2 eps decay rate s g))
  dsimp only
  cases hr : scalarStateStepBounds C (adamwCenterBox bits H.center) G₀ with
  | none =>
    simp only [Option.bind_none]
    exact fallback
  | some R =>
    simp only [Option.bind_some]
    cases hB : adamwOffsetBounds C direct R G G₀ with
    | none =>
      simp only [Option.map_none]
      exact fallback
    | some B =>
      simp only [Option.map_some]
      have hG₀ : G₀.Holds g₀ := DyadicBounds.point_sound k
      have hv₀ : 0 ≤ s₀.variance := adamwCenterState_variance_nonneg hH.1 s.clock
      have hR := scalarStateStepBounds_sound (s := s₀) hC
        (adamwCenterBox_sound bits H.center s.clock) hG₀ hb2 hb2' hv₀ hr
      have hBias := (bias_correction_positive b2 (s.clock + 1) hb2 hb2' (by omega)).le
      have hvar := scalar_native_variance_nonneg b1 b2 eps decay rate g s hb2 hb2'.le hv
      have hvar₀ := scalar_native_variance_nonneg b1 b2 eps decay rate g₀ s₀ hb2 hb2'.le hv₀
      obtain ⟨T, f, hT, hf, hs⟩ := adamwOffsetBounds_sound hC (s₀ := s₀) rfl hG hG₀
        hDirect hR (div_nonneg hvar hBias) (div_nonneg hvar₀ hBias) hB
      have hHistory := rebaseAdamWHistory_sound hH hR hT hf hG hG₀ hs
      exact ⟨ScalarStateBounds.intersect_sound hDirect (adamwHistoryProjection_sound hHistory), hHistory⟩

end Transformer.Rotate90.CapriMini
