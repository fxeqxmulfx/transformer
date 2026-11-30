module

public import Transformer.Rotate90.CapriMini.AdamWBounds

/-!
# Full AdamW coordinate state in directed arithmetic

The continued replay keeps both uncorrected moment buffers. A step
takes enclosures of the bias denominators at the new clock and applies
the same update as scalarNativeStep.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Grokking.AdamW

variable {bits : ℕ}

/-- Continuous fields of the optimizer state. The integer clock is
shared by every coordinate and supplied with the step coefficients. -/
structure ScalarStateBounds (bits : ℕ) where
  parameter : DyadicBounds bits
  moment : DyadicBounds bits
  variance : DyadicBounds bits
  deriving Inhabited

def ScalarStateBounds.Encloses (B : ScalarStateBounds bits) (s : ScalarState) : Prop :=
  B.parameter.Holds s.parameter ∧ B.moment.Holds s.moment ∧ B.variance.Holds s.variance

def momentBounds (beta previous signal : DyadicBounds bits) : DyadicBounds bits :=
  let complement := (DyadicBounds.exact 1 bits).add beta.neg
  (beta.mul previous).add (complement.mul signal)

theorem momentBounds_sound {B M G : DyadicBounds bits} {beta m g : ℝ}
    (hb : B.Holds beta) (hm : M.Holds m) (hg : G.Holds g) :
    (momentBounds B M G).Holds (beta * m + (1 - beta) * g) := by
  have hOne : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
    simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
  rw [sub_eq_add_neg]
  exact DyadicBounds.add_sound (DyadicBounds.mul_sound hb hm)
    (DyadicBounds.mul_sound (DyadicBounds.add_sound hOne (DyadicBounds.neg_sound hb)) hg)

def squareBounds (G : DyadicBounds bits) : DyadicBounds bits := (G.mul G).relu

theorem squareBounds_sound {G : DyadicBounds bits} {g : ℝ} (hg : G.Holds g) :
    (squareBounds G).Holds (g ^ 2) := by
  simpa [squareBounds, pow_two, max_eq_right (mul_self_nonneg g)] using
    DyadicBounds.relu_sound (DyadicBounds.mul_sound hg hg)

/-- Enclosures of the common coefficients and bias corrections for
one step. Construct these once and use them for all coordinates. -/
structure AdamWStepCoefficients (bits : ℕ) where
  beta1 : DyadicBounds bits
  beta2 : DyadicBounds bits
  epsilon : DyadicBounds bits
  decay : DyadicBounds bits
  rate : DyadicBounds bits
  correction1 : DyadicBounds bits
  correction2 : DyadicBounds bits

def AdamWStepCoefficients.Encloses (C : AdamWStepCoefficients bits)
    (b1 b2 eps decay rate : ℝ) (clock : ℕ) : Prop :=
  C.beta1.Holds b1 ∧ C.beta2.Holds b2 ∧ C.epsilon.Holds eps ∧ C.decay.Holds decay ∧
    C.rate.Holds rate ∧ C.correction1.Holds (1 - b1 ^ (clock + 1)) ∧
    C.correction2.Holds (1 - b2 ^ (clock + 1))

def scalarStateStepBounds (C : AdamWStepCoefficients bits) (B : ScalarStateBounds bits)
    (G : DyadicBounds bits) : Option (ScalarStateBounds bits) :=
  if 0 < C.correction1.lo ∧ 0 < C.correction2.lo then
    let m := momentBounds C.beta1 B.moment G
    let v := momentBounds C.beta2 B.variance (squareBounds G)
    let d := (v.mul C.correction2.recip).sqrt.add C.epsilon
    if 0 < d.lo then
      let direction := (m.mul C.correction1.recip).mul d.recip
      let shrink := (DyadicBounds.exact 1 bits).add (C.rate.mul C.decay).neg
      some ⟨(shrink.mul B.parameter).add (C.rate.mul direction).neg, m, v⟩
    else none
  else none

theorem scalarStateStepBounds_sound {C : AdamWStepCoefficients bits}
    {B R : ScalarStateBounds bits} {G : DyadicBounds bits}
    {b1 b2 eps decay rate g : ℝ} {s : ScalarState}
    (hC : C.Encloses b1 b2 eps decay rate s.clock)
    (hB : B.Encloses s) (hG : G.Holds g)
    (hb2 : 0 ≤ b2) (hb2' : b2 < 1) (hv : 0 ≤ s.variance)
    (h : scalarStateStepBounds C B G = some R) :
    R.Encloses (scalarNativeStep b1 b2 eps decay rate s g) := by
  rcases hC with ⟨hb, hb', he, hd, hr, hc, hc'⟩
  unfold scalarStateStepBounds at h
  by_cases hp : 0 < C.correction1.lo ∧ 0 < C.correction2.lo
  · rw [ite_eq_left hp] at h
    let M := momentBounds C.beta1 B.moment G
    let V := momentBounds C.beta2 B.variance (squareBounds G)
    let D := (V.mul C.correction2.recip).sqrt.add C.epsilon
    let m := b1 * s.moment + (1 - b1) * g
    let v := b2 * s.variance + (1 - b2) * g^2
    have hM : M.Holds m := momentBounds_sound hb hB.2.1 hG
    have hV : V.Holds v := momentBounds_sound hb' hB.2.2 (squareBounds_sound hG)
    have hv' : 0 ≤ v := scalar_native_variance_nonneg b1 b2 eps decay rate g s hb2 hb2'.le hv
    have hcPos := bias_correction_positive b2 (s.clock + 1) hb2 hb2' (by omega)
    have hD : D.Holds (Real.sqrt (v / (1 - b2^(s.clock + 1))) + eps) := by
      rw [div_eq_mul_inv]
      exact DyadicBounds.add_sound (DyadicBounds.sqrt_sound
        (DyadicBounds.mul_sound hV (DyadicBounds.recip_sound hc' hp.2))
        (mul_nonneg hv' (inv_nonneg.mpr hcPos.le))) he
    change (if 0 < D.lo then some ⟨_, M, V⟩ else none) = some R at h
    by_cases hDlo : 0 < D.lo
    · rw [ite_eq_left hDlo, Option.some.injEq] at h
      subst R
      have hDir : ((M.mul C.correction1.recip).mul D.recip).Holds
          (nextBufferDirection b1 b2 eps s.moment s.variance g s.clock) := by
        unfold nextBufferDirection
        rw [div_eq_mul_inv (m / _), div_eq_mul_inv m]
        exact DyadicBounds.mul_sound (DyadicBounds.mul_sound hM (DyadicBounds.recip_sound hc hp.1))
          (DyadicBounds.recip_sound hD hDlo)
      have hOne : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
        simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
      refine ⟨?_, hM, hV⟩
      change DyadicBounds.Holds _ ((1 - rate * decay) * s.parameter -
        rate * nextBufferDirection b1 b2 eps s.moment s.variance g s.clock)
      rw [sub_eq_add_neg, sub_eq_add_neg 1]
      exact DyadicBounds.add_sound (DyadicBounds.mul_sound
        (DyadicBounds.add_sound hOne (DyadicBounds.neg_sound (DyadicBounds.mul_sound hr hd))) hB.1)
        (DyadicBounds.neg_sound (DyadicBounds.mul_sound hr hDir))
    · rw [ite_eq_right hDlo] at h
      cases h
  · rw [ite_eq_right hp] at h
    cases h

/-- The initialized update uses the monotone bias-corrected direction and
still stores both uncorrected moments for the next update. -/
def initialScalarStateStepBounds (C : AdamWStepCoefficients bits) (P G : DyadicBounds bits) :
    Option (ScalarStateBounds bits) :=
  (initialParameterBounds C.epsilon C.decay C.rate P G).map fun parameter =>
    let zero := DyadicBounds.exact 0 bits
    ⟨parameter, momentBounds C.beta1 zero G, momentBounds C.beta2 zero (squareBounds G)⟩

theorem initialScalarStateStepBounds_sound {C : AdamWStepCoefficients bits}
    {P G : DyadicBounds bits} {R : ScalarStateBounds bits} {b1 b2 eps decay rate p g : ℝ}
    (hC : C.Encloses b1 b2 eps decay rate 0) (hP : P.Holds p) (hG : G.Holds g)
    (hb1 : b1 ≠ 1) (hb2 : b2 ≠ 1) (he : 0 < eps)
    (h : initialScalarStateStepBounds C P G = some R) :
    R.Encloses (scalarNativeStep b1 b2 eps decay rate (seededScalarState p) g) := by
  rcases hC with ⟨hBeta1, hBeta2, hEps, hDecay, hRate, _, _⟩
  unfold initialScalarStateStepBounds at h
  cases hp : initialParameterBounds C.epsilon C.decay C.rate P G with
  | none => simp [hp] at h
  | some parameter =>
    rw [hp, Option.map_some, Option.some.injEq] at h
    subst R
    have hz : (DyadicBounds.exact 0 bits).Holds (0 : ℝ) := by
      simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 bits
    exact ⟨initialParameterBounds_sound hb1 hb2 he hEps hDecay hRate hP hG hp,
      momentBounds_sound hBeta1 hz hG, momentBounds_sound hBeta2 hz (squareBounds_sound hG)⟩

example :
    let zero := DyadicBounds.exact 0 40
    let one := DyadicBounds.exact 1 40
    let C : AdamWStepCoefficients 40 := ⟨zero, zero, one, zero, one, one, one⟩
    (initialScalarStateStepBounds C (.exact 2 40) one).any (fun R =>
      decide (R.parameter.lo = 3 * 2 ^ 39 ∧ R.parameter.hi = 3 * 2 ^ 39 ∧
        R.moment.lo = one.lo ∧ R.moment.hi = one.hi ∧
        R.variance.lo = one.lo ∧ R.variance.hi = one.hi)) = true := by
  decide +kernel

end Transformer.Rotate90.CapriMini
