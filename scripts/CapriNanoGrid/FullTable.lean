import CapriNanoGrid.Training

/-!
# Exact recovery of the full division table

Use both halves' forward checks and the existing reached state. A separate
kernel check verifies that their slots cover the complete enumeration.
-/

namespace CapriNanoGrid

open Lean Elab Command Transformer.Rotate90
open Transformer.Rotate90.CapriNano Transformer.Rotate90.CapriMini
open Transformer.Grokking.FiniteRecovery.CapriMini

private def slotMask (slots : List ℕ) : ℕ :=
  slots.foldr (fun i rest => Nat.lor (Nat.pow 2 i) rest) 0

private theorem slotMask_testBit (slots : List ℕ) (i : ℕ) :
    (slotMask slots).testBit i = true ↔ i ∈ slots := by
  induction slots with
  | nil => simp [slotMask]
  | cons j js ih =>
    change (2 ^ j ||| slotMask js).testBit i = true ↔ i ∈ j :: js
    rw [Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_true, decide_eq_true_eq, ih, List.mem_cons]
    rw [eq_comm (a := j) (b := i)]

/-- The checked slots cover the whole table. -/
def coversK (cs : List (List ℕ)) : Bool :=
  Nat.beq (slotMask cs.flatten) (Nat.sub (Nat.pow 2 9312) 1)

private theorem mem_of_mask {slots : List ℕ} {n : ℕ}
    (h : Nat.beq (slotMask slots) (Nat.sub (Nat.pow 2 n) 1) = true) (i : ℕ) :
    i ∈ slots ↔ i < n := by
  have hs : slotMask slots = 2 ^ n - 1 := Nat.eq_of_beq_eq_true h
  rw [← slotMask_testBit, hs, Nat.testBit_two_pow_sub_one, decide_eq_true_eq]

private theorem mem_of_covers {cs : List (List ℕ)} (h : coversK cs = true) (i : ℕ) :
    i ∈ cs.flatten ↔ i < 9312 :=
  mem_of_mask h i

/-- The exact run solves every division equation at this update. -/
def FullTableAt (t : ℕ) : Prop :=
  ∃ s, run (fast 4 421) t = some s ∧ SolvesDivision s.weights

/-- Forward checks on a complete enumeration prove full-table recovery. -/
theorem reached_fullTable {t T st N p : ℕ} {S : Transformer.Rotate90.CapriNano.State} {net : Net}
    {cs : List (List ℕ)}
    (h : Reached t T st N p S) (hd : dataK p S.net = true) (hk : packedK p S.net net = true)
    (hc : coversK cs = true) (hh : ∀ c ∈ cs, ∃ ts, heldK p net c ts = true) :
    FullTableAt t := by
  obtain ⟨s, hrun, -, -, -, hS⟩ := h
  have hnet := packedK_spec (dataK_spec hS.weightNear hd) hk
  refine ⟨s, hrun, fun slot => ?_⟩
  obtain ⟨chunk, hchunk, hslot⟩ :=
    List.mem_flatten.mp ((mem_of_covers hc slot.val).2 slot.isLt)
  have hlt (x : ℕ) (hx : x ∈ chunk) : x < 9312 :=
    (mem_of_covers hc x).1 (List.mem_flatten.mpr ⟨chunk, hchunk, hx⟩)
  obtain ⟨targets, htargets⟩ := hh chunk hchunk
  rw [toSlot_val hlt] at htargets
  refine heldK_spec hnet (chunk.map toSlot) htargets slot (List.mem_map.2 ⟨slot.val, hslot, ?_⟩)
  apply Fin.ext
  change slot.val % 9312 = slot.val
  exact Nat.mod_eq_of_lt slot.isLt

/-- The full-table assembly at an already certified endpoint. -/
def addFullTable (t size : Nat) : CoreM Unit := do
  let p ← endpointPrecision t
  let net := ref s!"net{t}"
  let train := (← trainingChunks size).zipIdx.map fun (c, k) => (c, ref s!"train{k}")
  let held := (← heldChunks size).zipIdx.map fun (c, k) => (c, ref s!"held{k}")
  let (answers, cs) := (train ++ held).foldr (init := (app ``held_nil [p, net], l2 []))
    fun (c, checked) (proof, rest) =>
      let slots := l1 c
      (app ``held_cons [p, net, slots, l1 (c.map answer), rest, checked, proof],
        mkApp3 (mkConst ``List.cons [0]) (listTy natTy) slots rest)
  check "fullTableSlots" (app ``coversK [cs])
  let e := epochOf t
  prove "fullTableSolved" (app ``FullTableAt [n t]) <|
    app ``reached_fullTable [n t, ref "T", ref s!"st{e}", ref s!"N{e}", p, ref s!"S{t}", net, cs,
      ref s!"reached{t}", ref s!"data{t}", ref s!"packed{t}", ref "fullTableSlots", answers]

elab "capri_full_table " t:num size:num : command => liftCoreM (addFullTable t.getNat size.getNat)

end CapriNanoGrid
