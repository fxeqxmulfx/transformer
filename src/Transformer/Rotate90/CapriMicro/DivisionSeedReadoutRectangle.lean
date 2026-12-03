module

public import Transformer.Rotate90.CapriMicro.DivisionReadoutRectangle
public import Transformer.Rotate90.CapriMicro.DivisionSeedMatchingFamily

/-!
# Antipodal readout separation on the two exact splits

Source: `review/flat_spectrum.md`, *Readout separation on held-out
rectangles*. The two integer split masks provide different squares with
answers 1 and 96. The normalized readout bound gives a necessary
condition on any effective epsilon on either seed's large-rate ray.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Reference Landscape.Neural
open CapriNorm (rows logits l2)
open Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem label_of_mul {a b q : Token} (hb : (b.val : ZMod 97) ≠ 0)
    (h : (a.val : ZMod 97) = (q.val : ZMod 97) * (b.val : ZMod 97)) :
    division97Label a b = q := by
  have hq : (q.val : ZMod 97) = (q : ZMod 97) := ZMod.natCast_zmod_val (n := 97) q
  exact (div_eq_iff hb).mpr (hq ▸ h)

private theorem not_observed_of_bit_false {seed : UInt32} {table : Vector (Fin 9312) 9312}
    (hs : splitOrder seed = some table) (a b : Fin 96)
    (hbit : (divisionTrainingMask seed).testBit (a.succ.val * 96 + b.val) = false) :
    (a.succ, b) ∉ divisionObserved table := by
  intro h
  obtain ⟨p, _, hp⟩ := mem_image.mp h
  let pos : Fin 9312 := ⟨p.val, by omega⟩
  let slot := table.get pos
  have ha : slot.val / 96 = a.succ.val := congrArg (fun cell : Token × Fin 96 => cell.1.val) hp
  have hb : slot.val % 96 = b.val := congrArg (fun cell : Token × Fin 96 => cell.2.val) hp
  have hslot : slot.val = a.succ.val * 96 + b.val := by omega
  have hm := divisionTrainingMask_mark_position hs pos p.isLt
  change (divisionTrainingMask seed).testBit slot.val = true at hm
  rw [hslot, hbit] at hm
  cases hm

private def squareClear (seed : UInt32) (a c : Fin 96) : Bool :=
  strict (divisionTrainingMask seed) fun mask =>
    !(mask.testBit (a.succ.val * 96 + a.val)) &&
    !(mask.testBit (c.succ.val * 96 + c.val)) &&
    !(mask.testBit (a.succ.val * 96 + c.val)) &&
    !(mask.testBit (c.succ.val * 96 + a.val))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem seed11_squareClear : squareClear 11 30 65 = true := by decide +kernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem seed17_squareClear : squareClear 17 10 85 = true := by decide +kernel

/-- The held-out portions of the exact seed-11 and seed-17 splits both
contain a square with 1 on the diagonal and 96 elsewhere. -/
theorem divisionSeed_heldout_opposite_square {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (hs : splitOrder seed = some table) :
    ∃ (a c : Fin 96),
      ((a.succ, a) ∉ divisionObserved table ∧ division97Label a.succ (divisionDenominator a) = 1) ∧
      ((c.succ, c) ∉ divisionObserved table ∧ division97Label c.succ (divisionDenominator c) = 1) ∧
      ((a.succ, c) ∉ divisionObserved table ∧ division97Label a.succ (divisionDenominator c) = 96) ∧
      ((c.succ, a) ∉ divisionObserved table ∧ division97Label c.succ (divisionDenominator a) = 96) := by
  have absent (a c : Fin 96) (hc : squareClear seed a c = true) :
      (a.succ, a) ∉ divisionObserved table ∧ (c.succ, c) ∉ divisionObserved table ∧
      (a.succ, c) ∉ divisionObserved table ∧ (c.succ, a) ∉ divisionObserved table := by
    simp only [squareClear, strict_eq, Bool.and_eq_true, Bool.not_eq_true'] at hc
    rcases hc with ⟨⟨⟨haa, hcc⟩, hac⟩, hca⟩
    exact ⟨not_observed_of_bit_false hs a a haa, not_observed_of_bit_false hs c c hcc,
      not_observed_of_bit_false hs a c hac, not_observed_of_bit_false hs c a hca⟩
  rcases hseed with rfl | rfl
  · obtain ⟨haa, hcc, hac, hca⟩ := absent 30 65 seed11_squareClear
    exact ⟨30, 65, ⟨haa, label_of_mul (by decide) (by decide)⟩,
      ⟨hcc, label_of_mul (by decide) (by decide)⟩,
      ⟨hac, label_of_mul (by decide) (by decide)⟩, ⟨hca, label_of_mul (by decide) (by decide)⟩⟩
  · obtain ⟨haa, hcc, hac, hca⟩ := absent 10 85 seed17_squareClear
    exact ⟨10, 85, ⟨haa, label_of_mul (by decide) (by decide)⟩,
      ⟨hcc, label_of_mul (by decide) (by decide)⟩,
      ⟨hac, label_of_mul (by decide) (by decide)⟩, ⟨hca, label_of_mul (by decide) (by decide)⟩⟩

private theorem divisionProbeCode_96 (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ) :
    (divisionProbeCode χ 96).1 = -(divisionProbeCode χ 1).1 := by
  change χ (-1 : ZMod 97) = -χ 1
  rw [map_one]
  have hsq : χ (-1) ^ 2 = (1 : ℂ) ^ 2 := by rw [← map_pow, neg_one_sq, map_one, one_pow]
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp hsq with h | h
  · exact ((by decide : (-1 : ZMod 97) ≠ 1) (hχ (h.trans (map_one χ).symm))).elim
  · exact h

/-- Either exact split forces the same lower bound on the normalized
distance between the two antipodal answer rows. -/
theorem divisionSeed_opposite_readout_gap {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (hs : splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (hrec : HasDivisionAffineRecovery χ (divisionObserved table) w) :
    7 < (16 / Real.sqrt 8) * l2 (fun i => rows w 1 i - rows w 96 i) := by
  obtain ⟨a, c, haa, hcc, hac, hca⟩ := divisionSeed_heldout_opposite_square hseed hs
  have hopp := divisionProbeCode_96 χ hχ
  have hgap {p : Fin 96 × Fin 96} {y q : Token} (hq : q ≠ 0) (hy : y ≠ 0)
      (hp : (p.1.succ, p.2) ∉ divisionObserved table)
      (hlabel : division97Label p.1.succ (divisionDenominator p.2) = y)
      (ho : (divisionProbeCode χ q).1 = -(divisionProbeCode χ y).1) :
      7 < logits w p.1.succ (divisionDenominator p.2) y -
        logits w p.1.succ (divisionDenominator p.2) q := by
    have h := division_opposite_logit_gap χ hfive _ w hrec (p.1.succ, p.2) hp q hq
      (hlabel.symm ▸ hy) (hlabel.symm ▸ ho)
    simpa only [hlabel] using h
  have hr : (divisionProbeCode χ 1).1 = -(divisionProbeCode χ 96).1 := by rw [hopp, neg_neg]
  exact division_rectangle_readout_gap w a.succ c.succ (divisionDenominator a) (divisionDenominator c) 1 96
    (hgap (p := (a, a)) (by decide) (by decide) haa.1 haa.2 hopp)
    (hgap (p := (c, c)) (by decide) (by decide) hcc.1 hcc.2 hopp)
    (hgap (p := (a, c)) (by decide) (by decide) hac.1 hac.2 hr)
    (hgap (p := (c, a)) (by decide) (by decide) hca.1 hca.2 hr)

/-- The same rectangle bounds the native held-out margin in the
continuation with the two spectral budgets. -/
theorem divisionSeed_margin_le_opposite_readout {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (hs : splitOrder seed = some table)
    (w : Weights 8 16 4) {margin : ℝ}
    (hmargin : HasDivisionHeldoutMarginOn (divisionObserved table) w margin) :
    margin ≤ (16 / Real.sqrt 8) * l2 (fun i => rows w 1 i - rows w 96 i) := by
  obtain ⟨a, c, haa, hcc, hac, hca⟩ := divisionSeed_heldout_opposite_square hseed hs
  refine le_of_forall_lt fun m hm => ?_
  have hg {p : Fin 96 × Fin 96} {y q : Token} (hq : q ≠ y)
      (hp : (p.1.succ, p.2) ∉ divisionObserved table)
      (hl : division97Label p.1.succ (divisionDenominator p.2) = y) :
      margin ≤ logits w p.1.succ (divisionDenominator p.2) y -
        logits w p.1.succ (divisionDenominator p.2) q := by
    simpa only [hl] using hmargin (p.1.succ, p.2) hp q (hl.symm ▸ hq)
  exact division_rectangle_readout_gap w a.succ c.succ (divisionDenominator a) (divisionDenominator c) 1 96
    (hm.trans_le (hg (p := (a, a)) (by decide) haa.1 haa.2))
    (hm.trans_le (hg (p := (c, c)) (by decide) hcc.1 hcc.2))
    (hm.trans_le (hg (p := (a, c)) (by decide) hac.1 hac.2))
    (hm.trans_le (hg (p := (c, a)) (by decide) hca.1 hca.2))

example {table : Vector (Fin 9312) 9312} (hs : splitOrder 17 = some table) :=
  divisionSeed_heldout_opposite_square (Or.inr rfl) hs

example {table : Vector (Fin 9312) 9312} (hs : splitOrder 11 = some table) (w : Weights 8 16 4)
    {margin : ℝ} (hm : HasDivisionHeldoutMarginOn (divisionObserved table) w margin) :=
  divisionSeed_margin_le_opposite_readout (Or.inl rfl) hs w hm

end Transformer.Rotate90.CapriMicro
