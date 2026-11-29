module

public import Transformer.Grokking.FiniteRecovery.CapriMiniConvergence
public import Transformer.Rotate90.CapriMini.CertifiedForward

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

def checkRow {pairs depth : ℕ+} (W : Paired.Coordinate pairs depth → DyadicBounds bits)
    (gain : DyadicBounds bits) (gap : ℤ) (slot : Fin 9312) : Bool :=
  let row := SiLU.operands slot
  match Paired.logitBounds W gain row.1 row.2 with
  | none => false
  | some z =>
    let q := target slot
    let lower := (z q).lo
    (List.finRange 97).all fun k => k == q || decide ((z k).hi + gap ≤ lower)

def checkAll {pairs depth : ℕ+} (W : Paired.Coordinate pairs depth → DyadicBounds bits)
    (gain : DyadicBounds bits) (gap : ℤ) : Bool :=
  (List.finRange 9312).all (checkRow W gain gap)

private theorem checkRow_sound {W : Box cfg bits} {w : Weights cfg} {gain : DyadicBounds bits}
    {gap : ℤ} {slot : Fin 9312} (hW : ∀ i, (W i).Holds (w i))
    (hg : gain.Holds (residualGain cfg.depth)) (hgap : 0 < gap)
    (h : checkRow W gain gap slot = true) :
    Protocol.predict (rowLogits w slot) = target slot := by
  let row := SiLU.operands slot
  unfold checkRow at h
  cases hz : Paired.logitBounds W gain row.1 row.2 with
  | none => simp [row, hz] at h
  | some z =>
    change (match Paired.logitBounds W gain row.1 row.2 with
      | none => false
      | some z => (List.finRange 97).all fun k =>
          k == target slot || decide ((z k).hi + gap ≤ (z (target slot)).lo)) = true at h
    simp only [hz, List.all_eq_true, List.mem_finRange, true_implies, Bool.or_eq_true,
      beq_iff_eq, decide_eq_true_eq] at h
    have hb := Paired.logitBounds_sound row.1 row.2 hW hg hz
    have hlt (k : Fin 97) (hk : k ≠ target slot) :
        rowLogits w slot k < rowLogits w slot (target slot) := by
      have hs := DyadicBounds.scaleAt_pos bits
      have hh : ((z k).hi : ℝ) + gap ≤ ((z (target slot)).lo : ℝ) := by
        exact_mod_cast (h k).resolve_left hk
      have hgap' : (0 : ℝ) < (gap : ℝ) := by exact_mod_cast hgap
      change Paired.logit w row.1 row.2 k < Paired.logit w row.1 row.2 (target slot)
      apply lt_of_mul_lt_mul_left _ hs.le
      exact (hb k).2.trans_lt ((show ((z k).hi : ℝ) < (z (target slot)).lo by
        linarith).trans_le (hb (target slot)).1)
    apply Protocol.predict_eq_iff.2
    exact ⟨fun k => if hk : k = target slot then by simp [hk] else (hlt k hk).le,
      fun k hk => hlt k (ne_of_lt hk)⟩

/-- A successful full-table certificate solves modular division for every
real weight vector in the enclosure, including its center. -/
theorem checkAll_sound {W : Box cfg bits} {w : Weights cfg} {gain : DyadicBounds bits} {gap : ℤ}
    (hW : ∀ i, (W i).Holds (w i)) (hg : gain.Holds (residualGain cfg.depth))
    (hgap : 0 < gap) (h : checkAll W gain gap = true) : SolvesDivision w := by
  intro slot
  exact checkRow_sound hW hg hgap
    (List.all_eq_true.1 h slot (List.mem_finRange slot))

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

end Transformer.Grokking.FiniteRecovery.CapriMini
