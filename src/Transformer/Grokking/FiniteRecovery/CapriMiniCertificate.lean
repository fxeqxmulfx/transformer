module

public import Transformer.Grokking.FiniteRecovery.CapriMiniConvergence
public import Transformer.Rotate90.CapriMini.CertifiedForward
public import Transformer.Rotate90.CapriMini.DifferenceMatrixBounds

/-!
# Terminal correctness certificates for capri-mini

The checker scores all 9,312 equations in the division table. It bounds
each gap between the correct logit and a competitor with outward
arithmetic, then proves the real model's prediction. For the seed-11
convergence statement, the enclosing box must contain the weights of
the real AdamW trajectory at step 6,000.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90
open Transformer.Rotate90.CapriMini

variable {cfg : RunConfig} {bits : ℕ}

abbrev Box (cfg : RunConfig) (bits : ℕ := 40) :=
  Paired.Coordinate cfg.pairs cfg.depth → DyadicBounds bits

/-- The terminal table can use a coarser grid than the training replay. -/
def terminalCheckBits (bits : ℕ) : ℕ := min 40 bits

def terminalCheckBox {pairs depth : ℕ+} (W : Paired.Coordinate pairs depth → DyadicBounds bits) :
    Paired.Coordinate pairs depth → DyadicBounds (terminalCheckBits bits) :=
  fun i => Paired.trimDyadicBounds (W i) (min_le_right _ _)

theorem terminalCheckBox_sound {W : Box cfg bits} {w : Weights cfg}
    (hW : ∀ i, (W i).Holds (w i)) : ∀ i, (terminalCheckBox W i).Holds (w i) :=
  fun i => Paired.trimDyadicBounds_sound (min_le_right _ _) (hW i)

def checkReadout {pairs depth : ℕ+} (W : Paired.Coordinate pairs depth → DyadicBounds bits)
    (gap : ℤ) (slot : Fin 9312) (H : Paired.BoundVector pairs bits) : Bool :=
  let z := Paired.readoutBounds W H
  let q := target slot
  let lower := (z q).lo
  (List.finRange 97).all fun k => k == q ||
    decide ((z k).hi + gap ≤ lower ∨ gap ≤ (Paired.readoutGapBounds W H q k).lo)

/-- Each competitor can be checked with a separate kernel reduction. -/
theorem checkReadout_eq_true_iff {pairs depth : ℕ+}
    {W : Paired.Coordinate pairs depth → DyadicBounds bits} {gap : ℤ} {slot : Fin 9312}
    {H : Paired.BoundVector pairs bits} :
    checkReadout W gap slot H = true ↔ ∀ k : Fin 97,
      k = target slot ∨
        (Paired.readoutBounds W H k).hi + gap ≤ (Paired.readoutBounds W H (target slot)).lo ∨
        gap ≤ (Paired.readoutGapBounds W H (target slot) k).lo := by
  simp only [checkReadout, List.all_eq_true, List.mem_finRange, true_implies, Bool.or_eq_true,
    beq_iff_eq, decide_eq_true_eq]

/-- Try the one-box forward pass and refine across layers if the margin
certificate needs it. Both passes share the hidden vector across logits. -/
def checkRow {pairs depth : ℕ+} (W : Paired.Coordinate pairs depth → DyadicBounds bits)
    (gain : DyadicBounds bits) (gap : ℤ) (slot : Fin 9312) : Bool :=
  let row := Reference.operands slot
  let check := checkReadout W gap slot
  (Paired.hiddenBounds W gain row.1 row.2 false).any check ||
    (Paired.hiddenBounds W gain row.1 row.2 true).any check

theorem checkRow_of_hidden {pairs depth : ℕ+}
    {W : Paired.Coordinate pairs depth → DyadicBounds bits} {gain : DyadicBounds bits}
    {gap : ℤ} {slot : Fin 9312} {H : Paired.BoundVector pairs bits} {refine : Bool}
    (hHidden : Paired.hiddenBounds W gain (Reference.operands slot).1 (Reference.operands slot).2 refine = some H)
    (hReadout : checkReadout W gap slot H = true) : checkRow W gain gap slot = true := by
  cases refine <;> simp [checkRow, hHidden, hReadout]

def checkAll {pairs depth : ℕ+} (W : Paired.Coordinate pairs depth → DyadicBounds bits)
    (gain : DyadicBounds bits) (gap : ℤ) : Bool :=
  (List.finRange 9312).all (checkRow W gain gap)

theorem checkAll_eq_true_iff {pairs depth : ℕ+}
    {W : Paired.Coordinate pairs depth → DyadicBounds bits} {gain : DyadicBounds bits} {gap : ℤ} :
    checkAll W gain gap = true ↔ ∀ slot, checkRow W gain gap slot = true := by
  simp only [checkAll, List.all_eq_true, List.mem_finRange, true_implies]

private theorem checkReadout_sound {W : Box cfg bits} {w : Weights cfg} {H : Paired.BoundVector cfg.pairs bits}
    {gap : ℤ} {slot : Fin 9312} (hW : ∀ i, (W i).Holds (w i)) (hgap : 0 < gap)
    (hH : H.Encloses (Paired.hidden w (Reference.operands slot).1 (Reference.operands slot).2))
    (h : checkReadout W gap slot H = true) :
    Protocol.predict (rowLogits w slot) = target slot := by
  let row := Reference.operands slot
  let z := Paired.readoutBounds W H
  have hMargins := checkReadout_eq_true_iff.1 h
  have hb := Paired.readoutBounds_sound hW hH
  have hlt (k : Fin 97) (hk : k ≠ target slot) :
      rowLogits w slot k < rowLogits w slot (target slot) := by
    have hs := DyadicBounds.scaleAt_pos bits
    have hgap' : (0 : ℝ) < (gap : ℝ) := by exact_mod_cast hgap
    change Paired.logit w row.1 row.2 k < Paired.logit w row.1 row.2 (target slot)
    rcases (hMargins k).resolve_left hk with hDirect | hShared
    · have hGap : ((z k).hi : ℝ) + gap ≤ ((z (target slot)).lo : ℝ) := by exact_mod_cast hDirect
      apply lt_of_mul_lt_mul_left _ hs.le
      exact (hb k).2.trans_lt ((show ((z k).hi : ℝ) < (z (target slot)).lo by
        linarith).trans_le (hb (target slot)).1)
    · have hGap : (gap : ℝ) ≤ ((Paired.readoutGapBounds W H (target slot) k).lo : ℝ) := by
        exact_mod_cast hShared
      have hMargin := Paired.readoutGapBounds_sound hW hH (target slot) k
      exact sub_pos.1 (pos_of_mul_pos_right (hgap'.trans_le (hGap.trans hMargin.1)) hs.le)
  apply Protocol.predict_eq_iff.2
  exact ⟨fun k => if hk : k = target slot then by simp [hk] else (hlt k hk).le,
    fun k hk => hlt k (ne_of_lt hk)⟩

private theorem checkRow_sound {W : Box cfg bits} {w : Weights cfg} {gain : DyadicBounds bits}
    {gap : ℤ} {slot : Fin 9312} (hW : ∀ i, (W i).Holds (w i))
    (hg : gain.Holds (residualGain cfg.depth)) (hgap : 0 < gap)
    (h : checkRow W gain gap slot = true) :
    Protocol.predict (rowLogits w slot) = target slot := by
  let row := Reference.operands slot
  have go (refine : Bool)
      (hPass : (Paired.hiddenBounds W gain row.1 row.2 refine).any (checkReadout W gap slot) = true) :
      Protocol.predict (rowLogits w slot) = target slot := by
    cases hH : Paired.hiddenBounds W gain row.1 row.2 refine with
    | none => simp [hH] at hPass
    | some H =>
      have hh := Paired.hiddenBounds_sound row.1 row.2 hW hg hH
      exact checkReadout_sound hW hgap hh (by simpa only [hH, Option.any_some] using hPass)
  simp only [checkRow, Bool.or_eq_true] at h
  rcases h with hDirect | hRefined
  · exact go false hDirect
  · exact go true hRefined

/-- A successful full-table certificate solves modular division for every
real weight vector in the enclosure, including its center. -/
theorem checkAll_sound {W : Box cfg bits} {w : Weights cfg} {gain : DyadicBounds bits} {gap : ℤ}
    (hW : ∀ i, (W i).Holds (w i)) (hg : gain.Holds (residualGain cfg.depth))
    (hgap : 0 < gap) (h : checkAll W gain gap = true) : SolvesDivision w := by
  intro slot
  exact checkRow_sound hW hg hgap
    (checkAll_eq_true_iff.1 h slot)

/-- One terminal box and a proof that it contains the actual seed-11
iterate suffice for the convergence goal in `CapriMiniConvergence`. -/
theorem seed11_converges_of_box {W : Box seed11Wsd bits} {gap : ℤ}
    (hgap : 0 < gap) (h : checkAll W (.rational 1 4 bits) gap = true)
    {s : RunState seed11Wsd} (hrun : run seed11Wsd 6000 = some s)
    (hW : ∀ i, (W i).Holds (s.weights i)) : ConvergesToDivision seed11Wsd := by
  apply seed11_converges_iff_endpoint_solves.2
  refine ⟨s, hrun, checkAll_sound hW ?_ hgap h⟩
  have hg : residualGain seed11Wsd.depth = 1 / 4 := by
    change 1 / Real.sqrt (2 * (8 : ℝ)) = _
    norm_num
  rw [hg]
  simpa using DyadicBounds.rational_sound 1 4 (by decide) bits

theorem seed11_converges_of_terminal_check_box {W : Box seed11Wsd bits} {gap : ℤ}
    (hgap : 0 < gap)
    (h : checkAll (terminalCheckBox W) (.rational 1 4 (terminalCheckBits bits)) gap = true)
    {s : RunState seed11Wsd} (hrun : run seed11Wsd 6000 = some s)
    (hW : ∀ i, (W i).Holds (s.weights i)) : ConvergesToDivision seed11Wsd :=
  seed11_converges_of_box hgap h hrun (terminalCheckBox_sound hW)

example :
    let W : Box seed11Wsd 96 := fun _ => ⟨1, 3⟩
    let i : Paired.Coordinate 6 8 := .inl (0, (0, 0))
    (terminalCheckBox W i).lo = 0 ∧ (terminalCheckBox W i).hi = 1 := by
  decide +kernel

end Transformer.Grokking.FiniteRecovery.CapriMini
