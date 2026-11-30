module

public import Transformer.Rotate90.CapriMini.AdamWOffsetTerms
public import Transformer.Rotate90.CapriMini.NormalizationBounds

/-!
# Centered AdamW history and its interval projection

A grid point centers each scalar optimizer state. The list of terms
represents the discrepancy from that point while keeping shared sources.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Grokking.AdamW

variable {bits : ℕ}

structure AdamWHistory (bits : ℕ) where
  center : Vector ℤ 3
  terms : List (AdamWBoundTerm bits)

noncomputable def adamwCenterState (bits : ℕ) (center : Vector ℤ 3) (clock : ℕ) : ScalarState :=
  let q : ℝ := DyadicBounds.scaleAt bits
  ⟨(center.get 0 : ℝ) / q, (center.get 1 : ℝ) / q, (center.get 2 : ℝ) / q, clock⟩

def adamwCenterBox (bits : ℕ) (center : Vector ℤ 3) : ScalarStateBounds bits :=
  ⟨.point (center.get 0) bits, .point (center.get 1) bits, .point (center.get 2) bits⟩

theorem adamwCenterBox_sound (bits : ℕ) (center : Vector ℤ 3) (clock : ℕ) :
    (adamwCenterBox bits center).Encloses (adamwCenterState bits center clock) :=
  ⟨DyadicBounds.point_sound _, DyadicBounds.point_sound _, DyadicBounds.point_sound _⟩

theorem adamwCenterState_variance_nonneg {center : Vector ℤ 3}
    (h : 0 ≤ center.get 2) (clock : ℕ) :
    0 ≤ (adamwCenterState bits center clock).variance := by
  exact div_nonneg (by exact_mod_cast h) (DyadicBounds.scaleAt_pos bits).le

def AdamWHistory.Encloses (H : AdamWHistory bits) (s : ScalarState) : Prop :=
  0 ≤ H.center.get 2 ∧
    ∃ ts, List.Forall₂ AdamWBoundTerm.Encloses H.terms ts ∧
      adamwOffsets s (adamwCenterState bits H.center s.clock) = adamwTermSum ts

def ScalarStateBounds.coordinates (B : ScalarStateBounds bits) : Vector (DyadicBounds bits) 3 :=
  #v[B.parameter, B.moment, B.variance]

def ScalarStateBounds.midpoint (B : ScalarStateBounds bits) : Vector ℤ 3 :=
  #v[(B.parameter.lo + B.parameter.hi) / 2,
    (B.moment.lo + B.moment.hi) / 2, max 0 ((B.variance.lo + B.variance.hi) / 2)]

theorem ScalarStateBounds.midpoint_variance_nonneg (B : ScalarStateBounds bits) :
    0 ≤ B.midpoint.get 2 :=
  le_max_left _ _

def scalarStateOffsetBounds (B C : ScalarStateBounds bits) : Vector (DyadicBounds bits) 3 :=
  .ofFn fun i => (B.coordinates.get i).add (C.coordinates.get i).neg

theorem scalarStateOffsetBounds_sound {B C : ScalarStateBounds bits} {s c : ScalarState}
    (hB : B.Encloses s) (hC : C.Encloses c) (i : Fin 3) :
    ((scalarStateOffsetBounds B C).get i).Holds (adamwOffsets s c i) := by
  simp only [scalarStateOffsetBounds, Vector.get_ofFn]
  fin_cases i
  · change (B.parameter.add C.parameter.neg).Holds (s.parameter - c.parameter)
    rw [sub_eq_add_neg]
    exact DyadicBounds.add_sound hB.1 (DyadicBounds.neg_sound hC.1)
  · change (B.moment.add C.moment.neg).Holds (s.moment - c.moment)
    rw [sub_eq_add_neg]
    exact DyadicBounds.add_sound hB.2.1 (DyadicBounds.neg_sound hC.2.1)
  · change (B.variance.add C.variance.neg).Holds (s.variance - c.variance)
    rw [sub_eq_add_neg]
    exact DyadicBounds.add_sound hB.2.2 (DyadicBounds.neg_sound hC.2.2)

theorem adamwOffsets_add (s r c : ScalarState) :
    adamwOffsets s c = adamwOffsets r c + adamwOffsets s r := by
  funext i
  fin_cases i <;> simp [adamwOffsets]

def adamwHistoryStart (B : ScalarStateBounds bits) : AdamWHistory bits :=
  let center := B.midpoint
  ⟨center, adamwAxisTerms (scalarStateOffsetBounds B (adamwCenterBox bits center))⟩

theorem adamwHistoryStart_sound {B : ScalarStateBounds bits} {s : ScalarState} (hB : B.Encloses s) :
    (adamwHistoryStart B).Encloses s := by
  obtain ⟨ts, ht, he⟩ := adamwAxisTerms_sound
    (scalarStateOffsetBounds_sound hB (adamwCenterBox_sound bits B.midpoint s.clock))
  exact ⟨B.midpoint_variance_nonneg, ts, ht, he.symm⟩

def adamwHistoryProjection (H : AdamWHistory bits) : ScalarStateBounds bits :=
  let center := adamwCenterBox bits H.center
  let offsets := adamwTermSumBounds H.terms
  ⟨center.parameter.add (offsets.get 0), center.moment.add (offsets.get 1),
    center.variance.add (offsets.get 2)⟩

theorem adamwHistoryProjection_sound {H : AdamWHistory bits} {s : ScalarState}
    (h : H.Encloses s) : (adamwHistoryProjection H).Encloses s := by
  obtain ⟨_, ts, ht, he⟩ := h
  have hs (i : Fin 3) := adamwTermSumBounds_sound ht i
  rw [← he] at hs
  let c := adamwCenterState bits H.center s.clock
  have hc := adamwCenterBox_sound bits H.center s.clock
  refine ⟨?_, ?_, ?_⟩
  · have hSum := DyadicBounds.add_sound hc.1 (hs 0)
    change DyadicBounds.Holds _ (c.parameter + (s.parameter - c.parameter)) at hSum
    rwa [add_comm c.parameter, sub_add_cancel] at hSum
  · have hSum := DyadicBounds.add_sound hc.2.1 (hs 1)
    change DyadicBounds.Holds _ (c.moment + (s.moment - c.moment)) at hSum
    rwa [add_comm c.moment, sub_add_cancel] at hSum
  · have hSum := DyadicBounds.add_sound hc.2.2 (hs 2)
    change DyadicBounds.Holds _ (c.variance + (s.variance - c.variance)) at hSum
    rwa [add_comm c.variance, sub_add_cancel] at hSum

def ScalarStateBounds.intersect (A B : ScalarStateBounds bits) : ScalarStateBounds bits :=
  ⟨Paired.dyadicIntersection A.parameter B.parameter, Paired.dyadicIntersection A.moment B.moment,
    Paired.dyadicIntersection A.variance B.variance⟩

theorem ScalarStateBounds.intersect_sound {A B : ScalarStateBounds bits} {s : ScalarState}
    (hA : A.Encloses s) (hB : B.Encloses s) : (A.intersect B).Encloses s :=
  ⟨Paired.dyadicIntersection_sound hA.1 hB.1, Paired.dyadicIntersection_sound hA.2.1 hB.2.1,
    Paired.dyadicIntersection_sound hA.2.2 hB.2.2⟩

end Transformer.Rotate90.CapriMini
