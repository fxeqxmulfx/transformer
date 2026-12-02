import CapriNanoGrid.Commands

/-!
# Forward checks for the training half

The network and its bounds come from the existing endpoint module. Each
chunk uses the same kernel program as the held-out half.
-/

namespace CapriNanoGrid

open Lean Elab Command Transformer.Rotate90 Transformer.Rotate90.CapriNano

/-- The first half of the seeded table, in chunks of `size`. -/
def trainingChunks (size : Nat) : CoreM (List (List Nat)) := do
  let some table := Reference.firstShuffle 9312 0x73706C69747301A7 | throwError "split"
  let slots := (table.order.toList.map Fin.val).take 4656
  return (List.range ((4656 + size - 1) / size)).map fun k => (slots.drop (size * k)).take size

/-- Read the precision from the type of the endpoint's checked network data. -/
def endpointPrecision (t : Nat) : CoreM Expr := do
  let info ← getConstInfo (name s!"data{t}")
  let some data := info.type.getAppArgs[1]? | throwError "missing network data for state {t}"
  let some p := data.getAppArgs[0]? | throwError "missing precision for state {t}"
  return p

/-- Check the training chunks assigned to one module. -/
def addTraining (t size parts j : Nat) : CoreM Unit := do
  let p ← endpointPrecision t
  for (c, k) in (← trainingChunks size).zipIdx do
    if k % parts == j then check s!"train{k}" (app ``heldK [p, ref s!"net{t}", l1 c, l1 (c.map answer)])

elab "capri_train " t:num size:num parts:num j:num : command =>
  liftCoreM (addTraining t.getNat size.getNat parts.getNat j.getNat)

end CapriNanoGrid
