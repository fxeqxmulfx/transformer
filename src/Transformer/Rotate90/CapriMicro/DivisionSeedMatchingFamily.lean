module

public import Transformer.Rotate90.Reference.DivisionSeed17Split
public import Transformer.Rotate90.CapriMicro.DivisionMaskPairHall
public import Transformer.Rotate90.CapriMicro.DivisionAdamWTrajectory

/-!
# Six disjoint matchings in both seeded division splits

Source: `review/flat_spectrum.md`, *Disjoint matchings on the two division splits*.
Kernel reduction checks only the integer split and its graph on the nonzero
numerators. The matchings follow from the grouped Hall criterion.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Reference
open Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

private def edge (mask : ℕ) (a b : Fin 96) : Bool :=
  mask.testBit (a.succ.val * 96 + b.val)

private def colNeighbors (mask : ℕ) (b : Fin 96) : Finset (Fin 96) :=
  univ.filter fun a => edge mask a b = true

private def rowNeighbors (mask : ℕ) (a : Fin 96) : Finset (Fin 96) :=
  univ.filter fun b => edge mask a b = true

private def colPair (mask : ℕ) (b c : Fin 96) : Finset (Fin 96) :=
  univ.filter fun a => (edge mask a b || edge mask a c) = true

private def rowPair (mask : ℕ) (a d : Fin 96) : Finset (Fin 96) :=
  univ.filter fun b => (edge mask a b || edge mask d b) = true

private theorem colPair_eq (mask : ℕ) (b c : Fin 96) :
    colPair mask b c = colNeighbors mask b ∪ colNeighbors mask c := by
  ext a
  simp [colPair, colNeighbors]

private theorem rowPair_eq (mask : ℕ) (a d : Fin 96) :
    rowPair mask a d = rowNeighbors mask a ∪ rowNeighbors mask d := by
  ext b
  simp [rowPair, rowNeighbors]

private def group (b : Fin 96) : Fin 16 := ⟨b.val / 6, by omega⟩
private def offset (b : Fin 96) : Fin 6 := ⟨b.val % 6, by omega⟩
private def inGroup (g : Fin 16) (i : Fin 6) : Fin 96 := ⟨g.val * 6 + i.val, by omega⟩

private theorem inGroup_offset (b : Fin 96) : inGroup (group b) (offset b) = b := by
  apply Fin.ext
  change b.val / 6 * 6 + b.val % 6 = b.val
  omega

private def maskChecks (mask : ℕ) : Prop :=
  (∀ b : Fin 96, 32 ≤ (colNeighbors mask b).card) ∧
  (∀ a : Fin 96, 32 ≤ (rowNeighbors mask a).card) ∧
  ∀ (g : Fin 16) (i j : Fin 6), i < j →
    58 ≤ (colPair mask (inGroup g i) (inGroup g j)).card ∧
    58 ≤ (rowPair mask (inGroup g i) (inGroup g j)).card

private instance (mask : ℕ) : Decidable (maskChecks mask) := by
  unfold maskChecks
  infer_instance

private def checkMask (seed : UInt32) : Bool :=
  strict (divisionTrainingMask seed) fun mask => decide (maskChecks mask)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem checkMask_seed11 : checkMask 11 = true := by decide +kernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem checkMask_seed17 : checkMask 17 = true := by decide +kernel

private theorem grouped_pair (N : Fin 96 → Finset (Fin 96))
    (h : ∀ (g : Fin 16) (i j : Fin 6), i < j →
      58 ≤ (N (inGroup g i) ∪ N (inGroup g j)).card)
    (b c : Fin 96) (hb : group b = group c) (hne : b ≠ c) :
    58 ≤ (N b ∪ N c).card := by
  have hb' := inGroup_offset b
  have hc' : inGroup (group b) (offset c) = c := by rw [hb, inGroup_offset]
  have hoff : offset b ≠ offset c := fun he =>
    hne (hb'.symm.trans ((congrArg (inGroup (group b)) he).trans hc'))
  rcases lt_or_gt_of_ne hoff with hlt | hlt
  · simpa only [hb', hc'] using h (group b) (offset b) (offset c) hlt
  · simpa only [hb', hc', union_comm] using h (group b) (offset c) (offset b) hlt

private theorem observed_of_col_mem {seed : UInt32} {table : Vector (Fin 9312) 9312}
    (htable : Reference.splitOrder seed = some table) {a b : Fin 96}
    (h : a ∈ colNeighbors (divisionTrainingMask seed) b) :
    (a.succ, b) ∈ divisionObserved table := by
  let slot : Fin 9312 := ⟨a.succ.val * 96 + b.val, by
    have ha := a.succ.isLt
    have hb := b.isLt
    omega⟩
  have hmark : (divisionTrainingMask seed).testBit slot.val = true :=
    (mem_filter.mp h).2
  obtain ⟨p, hp, hslot⟩ := divisionTrainingMask_read htable slot hmark
  apply mem_image.mpr
  refine ⟨⟨p.val, hp⟩, mem_univ _, ?_⟩
  have he := congrArg Fin.val hslot
  apply Prod.ext <;> apply Fin.ext
  · change (table.get p).val / 96 = a.succ.val
    rw [he]
    change (a.succ.val * 96 + b.val) / 96 = a.succ.val
    omega
  · change (table.get p).val % 96 = b.val
    rw [he]
    change (a.succ.val * 96 + b.val) % 96 = b.val
    omega

/-- The certified nonzero block on each exact split has degree at least
thirty-two and grouped pair unions of size at least fifty-eight on both sides. -/
theorem divisionSeed_observed_grouped_pairs {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table) :
    ∃ (N : Fin 96 → Finset (Fin 96)) (group : Fin 96 → Fin 16),
      (∀ b, ∀ a ∈ N b, (a.succ, b) ∈ divisionObserved table) ∧
      (∀ b, 32 ≤ (N b).card) ∧ (∀ a, 32 ≤ (divisionMaskRowNeighbors N a).card) ∧
      (∀ b c, group b = group c → b ≠ c → 58 ≤ (N b ∪ N c).card) ∧
      (∀ a d, group a = group d → a ≠ d →
        58 ≤ (divisionMaskRowNeighbors N a ∪ divisionMaskRowNeighbors N d).card) := by
  have hcheck : checkMask seed = true := by
    rcases hseed with h | h
    · rw [h]; exact checkMask_seed11
    · rw [h]; exact checkMask_seed17
  let mask := divisionTrainingMask seed
  have hm : maskChecks mask := by simpa only [checkMask, strict_eq, decide_eq_true_eq] using hcheck
  have hrows (a : Fin 96) : divisionMaskRowNeighbors (colNeighbors mask) a = rowNeighbors mask a := by
    ext b
    simp [divisionMaskRowNeighbors, colNeighbors, rowNeighbors]
  refine ⟨colNeighbors mask, group, fun _ _ h => observed_of_col_mem htable h, hm.1,
    fun a => (hrows a).symm ▸ hm.2.1 a, ?_, ?_⟩
  · exact grouped_pair _ (fun g i j hij => by rw [← colPair_eq]; exact (hm.2.2 g i j hij).1)
  · intro a d hg hne
    rw [hrows, hrows]
    exact grouped_pair _ (fun g i j hij => by rw [← rowPair_eq]; exact (hm.2.2 g i j hij).2)
      a d hg hne

/-- Six edge-disjoint perfect matchings are present in each exact
observed split, using only the nonzero numerators. -/
theorem divisionSeed_observed_six_matchings {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table) :
    ∃ r : Fin 6 → (Fin 96 ↪ Token),
      (∀ i b, r i b ≠ 0 ∧ (r i b, b) ∈ divisionObserved table) ∧
      ∀ b, Function.Injective (fun i => r i b) := by
  obtain ⟨N, group, hseen, hcol, hrow, hcolPair, hrowPair⟩ :=
    divisionSeed_observed_grouped_pairs hseed htable
  obtain ⟨matching, hmatching, hinj⟩ := divisionMask_six_disjoint_matchings N group group
    (fun b => (show 21 ≤ 32 by decide).trans (hcol b))
    (fun a => (show 21 ≤ 32 by decide).trans (hrow a)) hcolPair hrowPair
  let next : Fin 96 ↪ Token := ⟨Fin.succ, Fin.succ_injective _⟩
  exact ⟨fun i => (matching i).trans next,
    fun i b => ⟨Fin.succ_ne_zero _, hseen b _ (hmatching i b)⟩,
    fun b => next.injective.comp (hinj b)⟩

/-- The source split is invariant throughout the original exact AdamW run. -/
theorem divisionAdamWRun_split {seed : UInt32} {t : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWRun t seed = some s) : Reference.splitOrder seed = some s.table := by
  induction t generalizing s with
  | zero =>
    change divisionAdamWInitial seed = some s at hs
    unfold divisionAdamWInitial at hs
    cases hsplit : Reference.splitOrder seed with
    | none => simp [hsplit] at hs
    | some table =>
      cases hsampler : Reference.firstEpoch seed with
      | none => simp [hsplit, hsampler] at hs
      | some sampler =>
        rw [hsplit, hsampler] at hs
        exact congrArg (fun s : DivisionAdamWState => some s.table) (Option.some.inj hs)
  | succ t ih =>
    rw [divisionAdamWRun] at hs
    cases hp : divisionAdamWRun t seed with
    | none => simp [hp] at hs
    | some prev =>
      rw [hp, Option.bind_some] at hs
      unfold divisionAdamWStep divisionAdamWStepWithRate at hs
      cases hb : CapriMini.scheduledBatch CapriMini.fullTraining t prev.table prev.sampler with
      | none => simp [hb] at hs
      | some batch =>
        rw [hb] at hs
        have htable := congrArg (Option.map DivisionAdamWState.table) hs
        change some prev.table = some s.table at htable
        exact (ih hp).trans htable

example : ∃ (s : DivisionAdamWState) (r : Fin 6 → Fin 96 ↪ Token),
    divisionAdamWRun 2000 11 = some s ∧ Reference.splitOrder 11 = some s.table ∧
    ∀ i b, (r i b, b) ∈ divisionObserved s.table := by
  obtain ⟨state, hstate⟩ := divisionAdamW_prefix_total 11
  have hs := hstate 2000 le_rfl
  have hsplit := divisionAdamWRun_split hs
  obtain ⟨r, hr, _⟩ := divisionSeed_observed_six_matchings (Or.inl rfl) hsplit
  exact ⟨state 2000, r, hs, hsplit, fun i b => (hr i b).2⟩

end Transformer.Rotate90.CapriMicro
