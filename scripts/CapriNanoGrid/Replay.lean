import CapriNanoGrid.Read

/-!
# The digits of the computed states, for the elaborator

The certificate stores a state's digits only at checkpoints, and for every state the small
numbers of `skel_t.bin`. The elaborator still needs the digits of each state's weights to write
its packed net. `digitsAt` computes them from the last checkpoint with the same arithmetic as
`nextS` in `CapriNanoGrid.Next`, which the kernel evaluates. The elaborator's digits enter only a
literal that the kernel compares with its own, so a disagreement makes a check fail.
-/

namespace CapriNanoGrid

/-- Newton's method for `⌊√n⌋` from `x ≥ ⌊√n⌋`. -/
partial def isqrtFrom (n x : Nat) : Nat :=
  let y := (x + n / x) / 2
  if y < x then isqrtFrom n y else x

/-- `⌊√n⌋`. -/
def isqrtN (n : Nat) : Nat := if n < 2 then n else isqrtFrom n (1 <<< (n.log2 / 2 + 1))

/-- The first moment's digit after the update, as `momentK` checks it. -/
def momentN (u : Step) (M g : Nat) : Nat :=
  (9 * u.batch * M + g + ((u.batch - u.chunks) <<< (u.q + u.s + 10))) / ((10 * u.batch) <<< u.s)

/-- The root of the second moment after the update, as `momentK` checks it. -/
def rootN (u : Step) (x g : Nat) : Nat :=
  let c := u.chunks <<< (u.q + u.s + 10)
  let gamma := (g - c) + (c - g)
  let b2 := u.batch * u.batch
  isqrtN ((49 * b2 * (x * x) + gamma * gamma) / ((50 * b2) <<< (2 * u.s)))

/-- The weight's digit after the update, as `weightK` checks it. -/
def weightN (u : Step) (W M' x' : Nat) : Nat :=
  let top := 2 ^ (u.q + 10)
  let q := ((u.a * u.k1 * ((M' - top) + (top - M'))) <<< u.q) / (100 * (u.k2 * x' + u.eps))
  let base := ((1000000 - u.a) * W + (u.a <<< (u.q + u.s + 10))) / (1000000 <<< u.s)
  if top ≤ M' then base - q else base + q

/-- The sum of matrices. -/
def sumMats : List (List (List Nat)) → List (List Nat)
  | [] => []
  | m :: ms => ms.foldl (fun acc x => List.zipWith (List.zipWith (· + ·)) acc x) m

/-- The state after the update `u` from `s`, with the small numbers of `k`. -/
def advance (s : StateDigits) (u : Step) (k : StateDigits) : StateDigits :=
  let groups := (s.groups.zip k.groups).zipIdx.map fun ((g, h), j) =>
    let grad := sumMats (u.grads.map fun c => if j < 97 then [c.table.getD j []] else c.layers.getD (j - 97) [])
    let m := List.zipWith (List.zipWith (momentN u)) g.m grad
    let x := List.zipWith (List.zipWith (rootN u)) g.x grad
    let w := List.zipWith (fun W (M, X) => List.zipWith (fun a (b, c) => weightN u a b c) W (M.zip X)) g.w (m.zip x)
    { h with w, m, x }
  { k with groups }

/-- The small numbers of a state: a state file without the digits. -/
def skel : Reader StateDigits := do
  let head ← rep 7 nat
  let mut groups := #[]
  for k in [0:101] do
    let r ← rep 3 nat
    let op ← if k < 97 then pure 0 else nat
    groups := groups.push ⟨r[0]!, r[1]!, r[2]!, op, [], [], []⟩
  return ⟨head[0]!, head[1]!, head[2]!, head[3]!, head[4]!, head[5]!, head[6]!, groups.toList⟩

/-- Whether the certificate stores the digits of the state after `t` updates. -/
def stored (t : Nat) : IO Bool := (dir / s!"state_{t}.bin").pathExists

/-- The digits of the state after `t` updates. -/
partial def digitsAt (t : Nat) : IO StateDigits := do
  if ← stored t then return ← load state s!"state_{t}.bin"
  if t == 0 then throw (IO.userError "no stored state")
  return advance (← digitsAt (t - 1)) (← load step s!"step_{t - 1}.bin") (← load skel s!"skel_{t}.bin")

/-- The precision of the state after `t` updates. -/
def precisionAt (t : Nat) : IO Nat := load nat s!"skel_{t}.bin"

end CapriNanoGrid
