module

public import Transformer.Rotate90.CapriMicro.DivisionRecoveryViolations
public import Transformer.Rotate90.CapriMicro.DivisionObservableTangent

/-!
# Right slopes of recovery violations

Source: `review/flat_spectrum.md`, *Choosing an active recovery witness*.
When several witnesses tie, the right slope of the violation is the
smallest of their slopes. This rule needs only right derivatives.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set
open scoped Topology

private theorem hasDerivWithinAt_finset_inf'_right {ι : Type*} [Fintype ι] [Nonempty ι]
    (f : ι → ℝ → ℝ) (d : ι → ℝ) (h : ∀ i, HasDerivWithinAt (f i) (d i) (Ioi 0) 0) :
    let value (t : ℝ) := univ.inf' univ_nonempty (fun i => f i t)
    ∃ i, f i 0 = value 0 ∧ (∀ j, f j 0 = value 0 → d i ≤ d j) ∧
      HasDerivWithinAt value (d i) (Ioi 0) 0 := by
  classical
  let value (t : ℝ) := univ.inf' univ_nonempty (fun i => f i t)
  let active := univ.filter (fun i => f i 0 = value 0)
  have hm (i : ι) (t : ℝ) : value t ≤ f i t := inf'_le _ (mem_univ i)
  have hactive : active.Nonempty := by
    obtain ⟨i, hi, he⟩ := exists_mem_eq_inf' (univ_nonempty : (univ : Finset ι).Nonempty) (fun i => f i 0)
    exact ⟨i, mem_filter.mpr ⟨hi, he.symm⟩⟩
  obtain ⟨i, hi, he⟩ := exists_mem_eq_inf' hactive d
  have hi₀ := (mem_filter.mp hi).2
  have hmin (j : ι) (hj : f j 0 = value 0) : d i ≤ d j := by
    rw [← he]
    exact inf'_le _ (mem_filter.mpr ⟨mem_univ j, hj⟩)
  have hnot : (0 : ℝ) ∉ Set.Ioi 0 := lt_irrefl _
  have hs (j : ι) := (hasDerivWithinAt_iff_tendsto_slope' hnot).mp (h j)
  refine ⟨i, hi₀, hmin, (hasDerivWithinAt_iff_tendsto_slope' hnot).mpr ?_⟩
  apply tendsto_order.mpr
  constructor
  · intro a ha
    have hall : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ j, value 0 + t * a < f j t := by
      apply eventually_all.mpr
      intro j
      by_cases hj : f j 0 = value 0
      · filter_upwards [(hs j).eventually_const_lt (ha.trans_le (hmin j hj)), self_mem_nhdsWithin]
          with t ht ht₀
        have ht' : 0 < t := ht₀
        rw [slope_def_field, sub_zero, hj, lt_div_iff₀ ht'] at ht
        linarith only [ht]
      · have hlt : value 0 < f j 0 := lt_of_le_of_ne (hm j 0) (Ne.symm hj)
        have ht : Tendsto (fun t : ℝ => value 0 + t * a) (𝓝[>] (0 : ℝ)) (𝓝 (value 0)) := by
          have hc : Continuous (fun t : ℝ => value 0 + t * a) :=
            continuous_const.fun_add (continuous_id.fun_mul continuous_const)
          simpa only [zero_mul, add_zero] using
            (hc.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ)))
        exact ht.eventually_lt (h j).continuousWithinAt.tendsto hlt
    filter_upwards [hall, self_mem_nhdsWithin] with t ht ht₀
    have ht' : 0 < t := ht₀
    have hlt : value 0 + t * a < value t := (lt_inf'_iff univ_nonempty).mpr fun j _ => ht j
    rw [slope_def_field, sub_zero, lt_div_iff₀ ht']
    linarith only [hlt]
  · intro a ha
    filter_upwards [(hs i).eventually_lt_const ha, self_mem_nhdsWithin] with t ht ht₀
    have ht' : 0 < t := ht₀
    rw [slope_def_field, sub_zero, hi₀, div_lt_iff₀ ht'] at ht
    rw [slope_def_field, sub_zero, div_lt_iff₀ ht']
    exact (sub_le_sub_right (hm i t) _).trans_lt ht

/-- The wrong odds tilt each relative logit slope by its current odds
and its coefficient in the signed test. -/
noncomputable def divisionRelativeOddsSlope (correct : Token) (weight : Token → ℝ)
    (z dz : Token → ℝ) : ℝ :=
  ∑ q ∈ univ.erase correct, weight q * Real.exp (z q - z correct) * (dz q - dz correct)

/-- Coordinate error bounds on a phase direction propagate to an odds
slope through the same wrong odds and the readout gap errors. -/
theorem abs_divisionRelativeOddsSlope_sub_le (w u v e : Weights 8 16 4) (a b correct : Token)
    (weight : Token → ℝ) (hn : ∀ q ≠ correct, 0 ≤ weight q) (h : ∀ i, |u i - v i| ≤ e i) :
    let z := CapriNorm.logits w a b
    let du := CapriNorm.logitRightTangent w u a b
    let dv := CapriNorm.logitRightTangent w v a b
    |divisionRelativeOddsSlope correct weight z du - divisionRelativeOddsSlope correct weight z dv| ≤
      ∑ q ∈ univ.erase correct, (weight q * Real.exp (z q - z correct)) *
        CapriNorm.logitGapRightTangentError w e a b correct q := by
  let z := CapriNorm.logits w a b
  let du := CapriNorm.logitRightTangent w u a b
  let dv := CapriNorm.logitRightTangent w v a b
  dsimp only
  unfold divisionRelativeOddsSlope
  rw [← sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (sum_le_sum fun q hq => ?_)
  let c := weight q * Real.exp (z q - z correct)
  have hc : 0 ≤ c := mul_nonneg (hn q (mem_erase.mp hq).1) (Real.exp_pos _).le
  change |c * (du q - du correct) - c * (dv q - dv correct)| ≤
    c * CapriNorm.logitGapRightTangentError w e a b correct q
  rw [← mul_sub, abs_mul, abs_of_nonneg hc]
  have he : (du q - du correct) - (dv q - dv correct) =
      -((du correct - du q) - (dv correct - dv q)) := by ring
  rw [he, abs_neg]
  exact mul_le_mul_of_nonneg_left (CapriNorm.abs_logitGapRightTangent_sub_le w u v e h a b correct q) hc

private theorem hasDerivWithinAt_relativeOdds (correct : Token) (weight : Token → ℝ)
    {z : ℝ → Token → ℝ} {dz : Token → ℝ}
    (hz : ∀ q, HasDerivWithinAt (fun t => z t q) (dz q) (Ioi 0) 0) :
    HasDerivWithinAt
      (fun t => ∑ q ∈ univ.erase correct, weight q * Real.exp (z t q - z t correct))
      (divisionRelativeOddsSlope correct weight (z 0) dz) (Ioi 0) 0 := by
  unfold divisionRelativeOddsSlope
  exact HasDerivWithinAt.fun_sum fun q _ =>
    (((hz q).sub (hz correct)).exp.const_mul (weight q)).congr_deriv (by rw [Pi.sub_apply]; ring)

/-- The coefficients of a fixed zero-answer odds witness. -/
noncomputable def divisionZeroWitnessOddsWeight (χ : MulChar (ZMod 97) ℂ)
    (witness : DivisionZeroOddsWitness) : Token → ℝ :=
  match witness with
  | none => fun _ => 1
  | some (edge, f) => divisionPhaseEdgeDeficit χ edge.val f

/-- Changing the tangent affects the weighted odds with fixed threshold. -/
noncomputable def divisionZeroWitnessSlope (χ : MulChar (ZMod 97) ℂ)
    (witness : DivisionZeroOddsWitness) (z dz : Token → ℝ) : ℝ :=
  divisionRelativeOddsSlope 0 (divisionZeroWitnessOddsWeight χ witness) z dz

private theorem hasDerivWithinAt_zeroWitness (χ : MulChar (ZMod 97) ℂ) (wrong : Token)
    (witness : DivisionZeroOddsWitness) {z : ℝ → Token → ℝ} {dz : Token → ℝ}
    (hz : ∀ q, HasDerivWithinAt (fun t => z t q) (dz q) (Ioi 0) 0) :
    HasDerivWithinAt (fun t => divisionZeroWitnessViolation χ wrong witness (z t))
      (divisionZeroWitnessSlope χ witness (z 0) dz) (Ioi 0) 0 := by
  cases witness with
  | none =>
    simpa only [divisionZeroWitnessViolation, divisionZeroRelativeMass, divisionZeroWitnessSlope,
      divisionZeroWitnessOddsWeight, one_mul] using
      (hasDerivWithinAt_relativeOdds 0 (fun _ => 1) hz).sub_const 1
  | some edge =>
    exact (hasDerivWithinAt_relativeOdds 0 (divisionPhaseEdgeDeficit χ edge.1.val edge.2) hz).sub_const _

/-- For a zero comparison, an active witness with negative slope
suffices. The other witnesses can tie or be above it. -/
def DivisionSignedOddsInward (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96))
    (i : DivisionSignedOddsTest observed) (w u : Weights 8 16 4) : Prop :=
  match i with
  | .inl ⟨(cell, j), _⟩ =>
    let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    divisionRelativeOddsSlope y (divisionCoordinateOddsWeight χ y j) (CapriNorm.logits w cell.1 b)
      (CapriNorm.logitRightTangent w u cell.1 b) < 0
  | .inr ⟨(cell, wrong), _⟩ =>
    let b := divisionDenominator cell.2
    let z := CapriNorm.logits w cell.1 b
    let dz := CapriNorm.logitRightTangent w u cell.1 b
    ∃ witness, divisionZeroWitnessViolation χ wrong witness z = divisionZeroOddsViolation χ wrong z ∧
      divisionZeroWitnessSlope χ witness z dz < 0

/-- The selected test gives a negative right derivative of the exact
violation along a native weight curve, including at ties. -/
theorem hasDerivWithinAt_divisionSignedOddsViolation_of_inward (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (i : DivisionSignedOddsTest observed)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ j, HasDerivWithinAt (fun t => weights t j) (u j) (Ioi 0) 0)
    (hin : DivisionSignedOddsInward χ observed i (weights 0) u) :
    ∃ d < 0, HasDerivWithinAt (fun t => divisionSignedOddsViolation χ observed i (weights t)) d (Ioi 0) 0 := by
  rcases i with ⟨⟨cell, j⟩, hc⟩ | ⟨⟨cell, wrong⟩, hc⟩
  · let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    have hd := hasDerivWithinAt_relativeOdds y (divisionCoordinateOddsWeight χ y j)
      (fun q => CapriNorm.hasDerivWithinAt_logits_right hw cell.1 b q)
    refine ⟨_, hin, ?_⟩
    simpa only [divisionSignedOddsViolation, divisionCoordinateExponentialSum_eq_weighted] using hd.sub_const 1
  · let b := divisionDenominator cell.2
    let z (t : ℝ) := CapriNorm.logits (weights t) cell.1 b
    let dz := CapriNorm.logitRightTangent (weights 0) u cell.1 b
    have hz (q : Token) : HasDerivWithinAt (fun t => z t q) (dz q) (Ioi 0) 0 :=
      CapriNorm.hasDerivWithinAt_logits_right hw cell.1 b q
    obtain ⟨witness, _, hmin, hd⟩ := hasDerivWithinAt_finset_inf'_right
      (fun j t => divisionZeroWitnessViolation χ wrong j (z t))
      (fun j => divisionZeroWitnessSlope χ j (z 0) dz)
      (fun j => hasDerivWithinAt_zeroWitness χ wrong j hz)
    obtain ⟨other, he, hlt⟩ := hin
    exact ⟨_, (hmin other he).trans_lt hlt, hd⟩

example (a b : ℝ) :
    ∃ i : Bool,
      (∀ j : Bool, (if i then a else b) ≤ (if j then a else b)) ∧
      HasDerivWithinAt (fun t : ℝ => univ.inf' univ_nonempty (fun j : Bool => t * (if j then a else b)))
        (if i then a else b) (Ioi 0) 0 := by
  obtain ⟨i, _, hm, hd⟩ := hasDerivWithinAt_finset_inf'_right
    (fun j : Bool => fun t : ℝ => t * (if j then a else b)) (fun j => if j then a else b) (by
      intro j
      simpa only [one_mul, id_eq] using ((hasDerivAt_id 0).mul_const (if j then a else b)).hasDerivWithinAt)
  refine ⟨i, fun j => hm j ?_, hd⟩
  simp only [zero_mul, Finset.inf'_const]

example (w : Weights 8 16 4) :=
  abs_divisionRelativeOddsSlope_sub_le w w w (fun _ => 0) 0 1 0 (fun _ => 1)
    (fun _ _ => zero_le_one) (fun _ => by simp only [sub_self, abs_zero, le_rfl])

end Transformer.Rotate90.CapriMicro
