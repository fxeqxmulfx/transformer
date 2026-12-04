module

public import Transformer.Rotate90.CapriMicro.ResidualExponentialBounds
public import Transformer.Rotate90.CapriMicro.DivisionLargeRateRecovery
public import Transformer.Rotate90.CapriMicro.ForwardBounds

/-!
# Relative-logit bounds from the tied operand and readout rows

Source: `review/flat_spectrum.md`, *Testing signed recovery from the tied
rows*. On a fixed model ray the normalized table determines the logits
at the operand sum. The remaining blocks can move the prefix state by
at most the sum of the lengths of their normalized writes.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Landscape.Neural Scale
open CapriNorm (l2)

/-- The effective score table is the native table at the corresponding
uniformly scaled checkpoint. -/
theorem divisionLogitTable_eq_scaled_native {eps : ℝ} (heps : 0 < eps) (w : Weights 8 16 4) :
    divisionLogitTable eps w = (fun a b => CapriNorm.logits
      (fun i => Real.sqrt (CapriMini.epsilon / eps) * w i) a (divisionDenominator b)) := by
  funext a b
  exact congrFun (congrFun (capriLogits_eq_native_scale heps w) a) (divisionDenominator b)

/-- The maximum displacement from the residual writes after the
first `first` blocks. -/
noncomputable def divisionResidualRadius (first : ℕ) : ℝ :=
  ((4 - first : ℕ) : ℝ) * (CapriMini.residualGain 4 * Real.sqrt (Fintype.card (Channel 8) : ℝ))

/-- The readout for a wrong score minus the readout for the correct score. -/
noncomputable def divisionReadoutDifference (eps : ℝ) (w : Weights 8 16 4)
    (correct q : Token) (i : Channel 8) : ℝ :=
  CapriNorm.WithEpsilon.rows eps w q i - CapriNorm.WithEpsilon.rows eps w correct i

/-- The hidden state after the first `first` blocks, with zero blocks
giving the tied operand sum. -/
noncomputable def divisionPrefixHidden (first : ℕ) (eps : ℝ) (w : Weights 8 16 4)
    (a b : Token) : Channel 8 → ℝ :=
  ((CapriNorm.layers w).take first).foldl
    (fun v block => projectedBlock eps (CapriMini.residualGain 4) firstTwelveSites block v)
    (tiedInput (CapriNorm.WithEpsilon.rows eps w) a b)

/-- The relative score read out at the prefix hidden state. -/
noncomputable def divisionPrefixRelativeScore (first : ℕ) (eps : ℝ) (w : Weights 8 16 4)
    (a b correct q : Token) : ℝ :=
  ∑ i, divisionPrefixHidden first eps w a b i * divisionReadoutDifference eps w correct q i

/-- The lower relative exponential bound uses the prefix state and readout. -/
noncomputable def divisionResidualOddsLower (first : ℕ) (eps : ℝ) (w : Weights 8 16 4)
    (a b correct : Token) (weight : Token → ℝ) : ℝ :=
  residualExponentialLower (univ.erase correct) weight
    (divisionPrefixRelativeScore first eps w a b correct) (divisionReadoutDifference eps w correct)
    (divisionResidualRadius first)

/-- The upper relative exponential bound uses the same prefix state and radius. -/
noncomputable def divisionResidualOddsUpper (first : ℕ) (eps : ℝ) (w : Weights 8 16 4)
    (a b correct : Token) (weight : Token → ℝ) : ℝ :=
  residualExponentialUpper (univ.erase correct) weight
    (divisionPrefixRelativeScore first eps w a b correct) (divisionReadoutDifference eps w correct)
    (divisionResidualRadius first)

/-- The full residual stack fits between the lower and upper bounds
computed from the prefix state and the tied readout. -/
theorem divisionResidualOdds_bounds (first : ℕ) {eps : ℝ} (heps : 0 < eps) (w : Weights 8 16 4)
    (a b correct : Token) (weight : Token → ℝ) (hw : ∀ q ≠ correct, 0 ≤ weight q) :
    let z := capriLogits eps w a b
    let sum := ∑ q ∈ univ.erase correct, weight q * Real.exp (z q - z correct)
    divisionResidualOddsLower first eps w a b correct weight ≤ sum ∧
      sum ≤ divisionResidualOddsUpper first eps w a b correct weight := by
  let E := CapriNorm.WithEpsilon.rows eps w
  let step (v : Channel 8 → ℝ) (block : ProjectedLayer (Channel 8) (Inner 16)) :=
    projectedBlock eps (CapriMini.residualGain 4) firstTwelveSites block v
  let input := tiedInput E a b
  let center := divisionPrefixHidden first eps w a b
  let last := (CapriNorm.layers w).foldl step input
  let res (i : Channel 8) := last i - center i
  have hlast : last = ((CapriNorm.layers w).drop first).foldl step center := by
    change (CapriNorm.layers w).foldl step input =
      ((CapriNorm.layers w).drop first).foldl step (((CapriNorm.layers w).take first).foldl step input)
    rw [← List.foldl_append, List.take_append_drop]
  have hres : l2 res ≤ divisionResidualRadius first := by
    unfold res
    rw [hlast]
    have h := CapriNorm.fold_displacement_l2_le_at_epsilon heps (CapriMini.residualGain 4)
      ((CapriNorm.layers w).drop first) center
    rw [List.length_drop, CapriNorm.layers_length, abs_of_nonneg (CapriNorm.gain_nonneg 4)] at h
    exact h
  have hgap (q : Token) : capriLogits eps w a b q - capriLogits eps w a b correct =
      divisionPrefixRelativeScore first eps w a b correct q +
        ∑ i, res i * divisionReadoutDifference eps w correct q i := by
    change (∑ i, last i * E q i) - (∑ i, last i * E correct i) =
      (∑ i, center i * divisionReadoutDifference eps w correct q i) +
      ∑ i, res i * divisionReadoutDifference eps w correct q i
    rw [← sum_sub_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    change last i * E q i - last i * E correct i =
      center i * (E q i - E correct i) + (last i - center i) * (E q i - E correct i)
    ring
  dsimp only
  simp_rw [hgap]
  exact ⟨residualExponentialLower_le _ _ _ _ res hres (fun q hq => hw q (mem_erase.mp hq).1),
    le_residualExponentialUpper _ _ _ _ res hres (fun q hq => hw q (mem_erase.mp hq).1)⟩

/-- After all four blocks the displacement radius is zero and the upper
bound gives the exact relative exponential sum. -/
theorem divisionResidualOddsUpper_full {eps : ℝ} (heps : 0 < eps) (w : Weights 8 16 4)
    (a b correct : Token) (weight : Token → ℝ) (hw : ∀ q ≠ correct, 0 ≤ weight q) :
    let z := capriLogits eps w a b
    divisionResidualOddsUpper 4 eps w a b correct weight =
      ∑ q ∈ univ.erase correct, weight q * Real.exp (z q - z correct) := by
  obtain ⟨hl, hu⟩ := divisionResidualOdds_bounds 4 heps w a b correct weight hw
  have heq : divisionResidualOddsLower 4 eps w a b correct weight =
      divisionResidualOddsUpper 4 eps w a b correct weight := by
    simp [divisionResidualOddsLower, divisionResidualOddsUpper, residualExponentialLower,
      residualExponentialUpper, divisionResidualRadius]
  rw [heq] at hl
  exact le_antisymm hl hu

example (w : Weights 8 16 4) :=
  divisionResidualOdds_bounds 1 two_pos w 0 1 0 (fun _ => 1) (fun _ _ => zero_le_one)

end Transformer.Rotate90.CapriMicro
