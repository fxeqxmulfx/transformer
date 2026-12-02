module

public import Transformer.Rotate90.Reference.DivisionSeed17Split
public import Transformer.Rotate90.CapriMicro.DivisionMaskHall
public import Transformer.Rotate90.CapriMicro.DivisionAdamWFrozen

/-!
# The exact seed-17 division mask contains an observed matching

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*
and *Theorem G for moduli one*. Only the integer split enters these
checks. Partition the 96 columns into 16 consecutive groups of six.
The two degree bounds and the triple-neighborhood bound imply Hall
without constructing, searching or storing a particular permutation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open Reference
open Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

private def edge (mask : ℕ) (a b : Fin 96) : Bool :=
  mask.testBit (a.succ.val * 96 + b.val)

private def neighbors (mask : ℕ) (b : Fin 96) : Finset (Fin 96) :=
  univ.filter fun a => edge mask a b = true

private def rowNeighbors (mask : ℕ) (a : Fin 96) : Finset (Fin 96) :=
  univ.filter fun b => edge mask a b = true

private def group (b : Fin 96) : Fin 16 :=
  ⟨b.val / 6, by omega⟩

private def offset (b : Fin 96) : Fin 6 :=
  ⟨b.val % 6, by omega⟩

private def inGroup (g : Fin 16) (i : Fin 6) : Fin 96 :=
  ⟨g.val * 6 + i.val, by omega⟩

private theorem inGroup_offset (b : Fin 96) : inGroup (group b) (offset b) = b := by
  apply Fin.ext
  change (b.val / 6) * 6 + b.val % 6 = b.val
  omega

private def tripleNeighbors (mask : ℕ) (b c d : Fin 96) : Finset (Fin 96) :=
  univ.filter fun a => (edge mask a b || edge mask a c || edge mask a d) = true

private theorem tripleNeighbors_eq (mask : ℕ) (b c d : Fin 96) :
    tripleNeighbors mask b c d = neighbors mask b ∪ neighbors mask c ∪ neighbors mask d := by
  ext a
  simp [tripleNeighbors, neighbors, or_assoc]

private def maskChecks (mask : ℕ) : Prop :=
  (∀ b : Fin 96, 32 ≤ (neighbors mask b).card) ∧
  (∀ a : Fin 96, 32 ≤ (rowNeighbors mask a).card) ∧
  ∀ (g : Fin 16) (i j k : Fin 6), i < j → j < k →
    64 ≤ (tripleNeighbors mask (inGroup g i) (inGroup g j) (inGroup g k)).card

private instance (mask : ℕ) : Decidable (maskChecks mask) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ ∀ (g : Fin 16) (i j k : Fin 6), i < j → j < k →
    64 ≤ (tripleNeighbors mask (inGroup g i) (inGroup g j) (inGroup g k)).card))

private def checkSeed17 : Bool :=
  strict divisionSeed17TrainingMask fun mask => decide (maskChecks mask)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem checkSeed17_true : checkSeed17 = true := by decide +kernel

private theorem seed17MaskChecks : maskChecks divisionSeed17TrainingMask := by
  simpa only [checkSeed17, strict_eq, decide_eq_true_eq] using checkSeed17_true

private theorem triple_of_ordered (N : Fin 6 → Finset (Fin 96))
    (h : ∀ i j k, i < j → j < k → 64 ≤ (N i ∪ N j ∪ N k).card)
    (i j k : Fin 6) (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) :
    64 ≤ (N i ∪ N j ∪ N k).card := by
  rcases lt_or_gt_of_ne hij with hij | hji
  · rcases lt_or_gt_of_ne hjk with hjk | hkj
    · exact h i j k hij hjk
    · rcases lt_or_gt_of_ne hik with hik | hki
      · simpa only [union_comm, union_left_comm, union_assoc] using h i k j hik hkj
      · simpa only [union_comm, union_left_comm, union_assoc] using h k i j hki hij
  · rcases lt_or_gt_of_ne hik with hik | hki
    · simpa only [union_comm, union_left_comm, union_assoc] using h j i k hji hik
    · rcases lt_or_gt_of_ne hjk with hjk | hkj
      · simpa only [union_comm, union_left_comm, union_assoc] using h j k i hjk hki
      · simpa only [union_comm, union_left_comm, union_assoc] using h k j i hkj hji

private theorem seed17_neighbors_match :
    ∃ r : Fin 96 ↪ Fin 96, ∀ b, r b ∈ neighbors divisionSeed17TrainingMask b := by
  have h := seed17MaskChecks
  apply divisionMask_match_of_grouped_triples _ group h.1
  · intro a
    have he : (univ.filter fun b => a ∈ neighbors divisionSeed17TrainingMask b) =
        rowNeighbors divisionSeed17TrainingMask a := by
      ext b
      simp [neighbors, rowNeighbors]
    rw [he]
    exact h.2.1 a
  · intro b c d hbc hbd hbcn hbdn hcdn
    let g := group b
    have hb : inGroup g (offset b) = b := inGroup_offset b
    have hc : inGroup g (offset c) = c := by rw [show g = group c from hbc, inGroup_offset]
    have hd : inGroup g (offset d) = d := by rw [show g = group d from hbd, inGroup_offset]
    have hsorted (i j k : Fin 6) (hi : i < j) (hj : j < k) :
        64 ≤ (neighbors divisionSeed17TrainingMask (inGroup g i) ∪
          neighbors divisionSeed17TrainingMask (inGroup g j) ∪
          neighbors divisionSeed17TrainingMask (inGroup g k)).card := by
      rw [← tripleNeighbors_eq]
      exact h.2.2 g i j k hi hj
    have ht := triple_of_ordered (fun i => neighbors divisionSeed17TrainingMask (inGroup g i))
      hsorted (offset b) (offset c) (offset d)
      (fun he => hbcn (hb.symm.trans ((congrArg (inGroup g) he).trans hc)))
      (fun he => hbdn (hb.symm.trans ((congrArg (inGroup g) he).trans hd)))
      (fun he => hcdn (hc.symm.trans ((congrArg (inGroup g) he).trans hd)))
    simpa only [hb, hc, hd] using ht

/-- The observed half of the exact split contains a distinct nonzero
numerator for each of the 96 denominator columns. -/
theorem divisionSeed17_observed_matching {table : Vector (Fin 9312) 9312}
    (htable : Reference.splitOrder 17 = some table) :
    ∃ r : Fin 96 ↪ Token, (∀ b, r b ≠ 0) ∧ ∀ b, (r b, b) ∈ divisionObserved table := by
  obtain ⟨r, hr⟩ := seed17_neighbors_match
  let succ : Fin 96 ↪ Token := ⟨Fin.succ, Fin.succ_injective _⟩
  refine ⟨r.trans succ, fun b => Fin.succ_ne_zero _, fun b => ?_⟩
  let slot : Fin 9312 := ⟨(r b).succ.val * 96 + b.val, by
    have h := (r b).succ.isLt
    have hd := b.isLt
    omega⟩
  have hmark : divisionSeed17TrainingMask.testBit slot.val = true :=
    (mem_filter.mp (hr b)).2
  obtain ⟨p, hp, hslot⟩ := divisionSeed17TrainingMask_read htable slot hmark
  apply mem_image.mpr
  refine ⟨⟨p.val, hp⟩, by simp, ?_⟩
  change ((⟨(table.get p).val / 96, _⟩ : Token), (⟨(table.get p).val % 96, _⟩ : Fin 96)) =
    ((r b).succ, b)
  have he := congrArg Fin.val hslot
  apply Prod.ext <;> apply Fin.ext
  · change (table.get p).val / 96 = (r b).succ.val
    rw [he]
    change (((r b).succ.val * 96 + b.val) / 96) = (r b).succ.val
    omega
  · change (table.get p).val % 96 = b.val
    rw [he]
    change (((r b).succ.val * 96 + b.val) % 96) = b.val
    omega

private theorem split_eq_of_initialized
    {split : Option (Vector (Fin 9312) 9312)}
    {sample : Option (Shuffle CapriMini.fullTraining.rows)} {s : DivisionAdamWState}
    (h : (do
      let table ← split
      let sampler ← sample
      return (⟨table, sampler, fun i =>
        Grokking.AdamW.seededScalarState (initialWeights 8 16 4 17 i)⟩ : DivisionAdamWState)) = some s) :
    split = some s.table := by
  cases split with
  | none => simp at h
  | some table =>
    cases sample with
    | none => simp at h
    | some sampler => exact congrArg (fun v : DivisionAdamWState => some v.table) (Option.some.inj h)

/-- The state at the continuation boundary still has the source split. -/
theorem divisionAdamWFrozenState_split :
    Reference.splitOrder 17 = some (divisionAdamWFrozenState 0).table := by
  let tail : ℕ → ℝ := fun _ => 0
  choose state hstate using scheduledRun_total (divisionAdamWExtendedRate tail)
  have hzero : state 2000 = divisionAdamWFrozenState 0 := Option.some.inj
    ((hstate 2000).symm.trans ((scheduledRun_tail tail 0).trans (divisionAdamWFrozenState_spec 0)))
  have htable : (divisionAdamWFrozenState 0).table = (state 0).table := by
    rw [← hzero]
    exact scheduledRun_table hstate 2000
  rw [htable]
  have hinit : divisionAdamWInitial = some (state 0) := hstate 0
  exact split_eq_of_initialized (split := Reference.splitOrder 17) (sample := Reference.firstEpoch 17) hinit

theorem divisionSeed17_frozen_matching :
    ∃ r : Fin 96 ↪ Token, (∀ b, r b ≠ 0) ∧
      ∀ b, (r b, b) ∈ divisionObserved (divisionAdamWFrozenState 0).table :=
  divisionSeed17_observed_matching divisionAdamWFrozenState_split

end Transformer.Rotate90.CapriMicro
