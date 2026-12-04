import CapriNanoGrid.Replay
import CapriNanoGrid.Next

/-!
# The checks of the capri-nano run

Commands for the modules of the certificate. The kernel evaluates one program
for each shuffle, initial row, chunk of a batch, row of an update, and chunk
of the held-out half.
-/

namespace CapriNanoGrid

open Lean Meta Elab Command Transformer.Rotate90 Transformer.Rotate90.CapriNano

/-- The types of the generated constants. -/
def stateTy : Expr := mkConst ``Transformer.Rotate90.CapriNano.State
def netTy : Expr := mkConst ``Net
def dataTy : Expr := mkConst ``NetData
def gradTy : Expr := mkConst ``GradData
def hintTy : Expr := mkConst ``Transformer.Rotate90.CapriNano.Hint

/-- The epoch of the order in the state after `t` updates. -/
def epochOf (t : Nat) : Nat := (t - 1) / 10

/-- `Reached t`, for the state with `p` fractional bits. -/
def reachedE (t p : Nat) : Expr :=
  app ``Reached [n t, ref "T", ref s!"st{epochOf t}", ref s!"N{epochOf t}", n p, ref s!"S{t}"]

/-- A shuffled order in 16 bits for each position. -/
def packOrder {k : Nat} (o : Vector (Fin k) k) : Nat := pack 16 (o.toList.map Fin.val)

/-- The two shuffles of the start and `epochs - 1` further ones. -/
def addOrders (epochs : Nat) : CoreM Unit := do
  let some table := Reference.firstShuffle 9312 0x73706C69747301A7 | throwError "split"
  define "T" natTy (n (packOrder table.order))
  check "split" (app ``firstK [n 9312, n 0x73706C69747301A7, n table.state, ref "T"])
  define "stT" natTy (n table.state)
  let some first := Reference.firstShuffle 4656 0x62617463686572A6 | throwError "sampler"
  let mut s := first
  define "st0" natTy (n s.state)
  define "N0" natTy (n (packOrder s.order))
  check "epoch0" (app ``firstK [n 4656, n 0x62617463686572A6, ref "st0", ref "N0"])
  for e in [1:epochs] do
    let some next := Reference.shuffle s | throwError "sampler"
    s := next
    define s!"st{e}" natTy (n s.state)
    define s!"N{e}" natTy (n (packOrder s.order))
    check s!"epoch{e}" (app ``epochK [n (10 * e), ref s!"st{e - 1}", ref s!"N{e - 1}", ref s!"st{e}", ref s!"N{e}"])

/-- The small numbers of a state. -/
def skelE (s : StateDigits) : Expr :=
  app ``Skel.mk ([s.gain, s.gainUp, s.degree, s.scale, s.radius, s.size].map n ++
    [l1 (s.tokens.map (·.rw)), l1 (s.tokens.map (·.rm)), l1 (s.tokens.map (·.rs)), l1 (s.layers.map (·.rw)),
      l1 (s.layers.map (·.op)), l1 (s.layers.map (·.rm)), l1 (s.layers.map (·.rs))])

/-- The state after `t` updates: its stored digits at a checkpoint, else `nextS` at the state
before it. -/
def addState (t : Nat) : CoreM Unit := do
  if ← stored t then return ← define s!"S{t}" stateTy (stateE (← load state s!"state_{t}.bin"))
  let k ← load skel s!"skel_{t}.bin"
  define s!"S{t}" stateTy (app ``nextS [ref s!"C{t - 1}", ref s!"E{t - 1}", ref s!"Gs{t - 1}", skelE k, ref s!"S{t - 1}"])

/-- The gradients of the chunks of update `t` and its constants. -/
def addGrads (t : Nat) : CoreM Unit := do
  let u ← load step s!"step_{t}.bin"
  for (c, k) in u.grads.zipIdx do define s!"g{t}_{k}" gradTy (gradE c)
  define s!"cs{t}" (listTy (listTy natTy)) (l2 (u.grads.map (·.slots)))
  define s!"Gs{t}" (listTy gradTy) (listE gradTy ((List.range u.grads.length).map fun k => ref s!"g{t}_{k}"))
  define s!"C{t}" (mkConst ``AdamConst) (app ``AdamConst.mk ([u.q, u.s, u.a, u.batch, u.chunks, u.k1, u.k2].map n))
  define s!"E{t}" natTy (n u.eps)

/-- The initial state. -/
def addStart : CoreM Unit := do
  let s ← load state "state_0.bin"
  let (us, rs) ← load (do return (← rep 22 (rep 2 nat), ← rep 225 (rep 16 nat))) "start.bin"
  let p := n s.p
  let N := n s.degree
  let h := n s.scale
  define "units" (listTy (listTy natTy)) (l2 us)
  prove "seed" (app ``SeedData [p, N, h, ref "units"])
    (app ``seedK_spec [p, N, h, ref "units", evaluated (app ``seedK [p, N, h, ref "units"])])
  let blocks := s.tokens.map (fun g => g.w.headD []) :: s.layers.map (·.w)
  let mut mats := #[]
  let mut r := 0
  for (A, k) in blocks.zipIdx do
    let first := r
    let mut rows := #[]
    for v in A do
      let e := app ``rowStartK [p, N, h, ref "units", n r, l1 (rs.toArray[r]!), l1 v]
      prove s!"row{r}" (app ``SeedRow [p, n r, l1 v])
        (app ``rowStartK_spec [p, N, h, n r, ref "units", l1 (rs.toArray[r]!), l1 v, ref "seed", evaluated e])
      rows := rows.push v
      r := r + 1
    let mut proof := app ``SeedRows.nil [p, n r]
    let mut tail : List (List Nat) := []
    for (v, i) in (rows.toList.zipIdx first).reverse do
      proof := app ``SeedRows.cons [p, n i, l1 v, l2 tail, ref s!"row{i}", proof]
      tail := v :: tail
    prove s!"block{k}" (app ``SeedRows [p, n first, l2 A]) proof
    mats := mats.push A
  let S := ref "S0"
  let net := app ``Transformer.Rotate90.CapriNano.State.net [S]
  let eqs := (List.range 4).map fun l =>
    mkApp2 (mkConst ``Eq.refl [1]) (listTy (listTy natTy)) (app ``LayerData.mat [app ``layerAt [net, n l]])
  let hL := app ``layers_mats ([p, net] ++ ((List.range 4).map fun l => l2 mats[l + 1]!) ++
    ((List.range 4).map fun l => ref s!"block{l + 1}") ++ eqs)
  check "rest" (app ``restK [p, S])
  prove "reached0" (reachedE 0 s.p) (app ``Reached.zero [ref "T", ref "stT", ref "st0", ref "N0", p, S, ref "split",
    ref "epoch0", ref "block0", hL, ref "rest"])

/-- The packed net of the state after `t` updates, and its checks. -/
def addNet (t : Nat) (s : StateDigits) : CoreM Unit := do
  let d := app ``Transformer.Rotate90.CapriNano.State.net [ref s!"S{t}"]
  define s!"net{t}" netTy (packedE s)
  -- One declaration for both checks, so that the kernel computes a state's digits once.
  let (a, b) := (isTrue (app ``dataK [n s.p, d]), isTrue (app ``packedK [n s.p, d, ref s!"net{t}"]))
  prove s!"dp{t}" (mkApp2 (mkConst ``And) a b) (mkApp4 (mkConst ``And.intro) a b
    (evaluated (app ``dataK [n s.p, d])) (evaluated (app ``packedK [n s.p, d, ref s!"net{t}"])))
  prove s!"data{t}" a (mkApp3 (mkConst ``And.left) a b (ref s!"dp{t}"))
  prove s!"packed{t}" b (mkApp3 (mkConst ``And.right) a b (ref s!"dp{t}"))

/-- A conjunction over the indices below `k`. -/
def allE (f : Expr) (k : Nat) (proof : Nat → Expr) : Expr :=
  (List.range k).foldl (fun acc i => app ``allK_succ [f, n i, proof i, acc]) (app ``allK_zero [f])

/-- The update from the state after `t` updates. -/
def addStep (t : Nat) : CoreM Unit := do
  let s ← digitsAt t
  let u ← load step s!"step_{t}.bin"
  addNet t s
  let p := n s.p
  let net := ref s!"net{t}"
  let S := ref s!"S{t}"
  let S' := ref s!"S{t + 1}"
  let mut chunks := #[]
  for (c, k) in u.grads.zipIdx do
    let g := s!"g{t}_{k}"
    check s!"c{t}_{k}" (app ``chunkK [p, n 4, net, l1 c.slots, l1 c.answers, ref g])
    chunks := chunks.push (c.slots, c.answers, g, s!"c{t}_{k}")
  let C := ref s!"C{t}"
  let Gs := ref s!"Gs{t}"
  let E := ref s!"E{t}"
  define s!"Ht{t}" (listTy hintTy) (listE hintTy ((u.hints.take 97).map hintE))
  define s!"Hl{t}" (listTy hintTy) (listE hintTy ((u.hints.drop 97).map hintE))
  let Ht := ref s!"Ht{t}"
  let Hl := ref s!"Hl{t}"
  check s!"head{t}" (app ``updateHeadK [C, E, n t, Gs, S'])
  for q in [0:97] do check s!"token{t}_{q}" (app ``tokenK [C, E, Gs, Ht, S, S', n q])
  let hint (l : Nat) := mkApp4 (mkConst ``nth) hintTy (app ``Transformer.Rotate90.CapriNano.Hint.mk ((List.replicate 5 0).map n)) Hl (n l)
  for l in [0:4] do
    check s!"radii{t}_{l}" (app ``layerRadiiK [C, Gs, Hl, S, S', n l])
    for i in [0:32] do check s!"layer{t}_{l}_{i}" (app ``layerRowK [C, E, Gs, hint l, S, S', n l, n i])
  let tokens := allE (app ``tokenK [C, E, Gs, Ht, S, S']) 97 fun q => ref s!"token{t}_{q}"
  let layers := allE (app ``layerK [C, E, Gs, Hl, S, S']) 4 fun l => app ``layerK_intro [C, E, Gs, Hl, S, S', n l, ref s!"radii{t}_{l}",
    allE (app ``layerRowK [C, E, Gs, hint l, S, S', n l]) 32 fun i => ref s!"layer{t}_{l}_{i}"]
  prove s!"update{t}" (isTrue (app ``updateK [C, E, n t, Gs, Ht, Hl, S, S']))
    (app ``updateK_intro [C, E, n t, Gs, Ht, Hl, S, S', ref s!"head{t}", tokens, layers])
  let e := epochOf t
  let e' := epochOf (t + 1)
  let order := [ref s!"st{e}", ref s!"N{e}", ref s!"st{e'}", ref s!"N{e'}"]
  check s!"order{t}" (app ``epochK (n t :: order))
  check s!"batch{t}" (app ``batchK [ref "T", ref s!"N{e'}", n (t % 10), n u.batch, ref s!"cs{t}"])
  let empty := (app ``chunk_nil [p, net], ([] : List (List Nat)), ([] : List Expr))
  let (hg, _, _) := chunks.toList.foldr (init := empty) fun (slots, answers, g, c) (proof, cs, gs) =>
    (app ``chunk_cons [p, net, l1 slots, l1 answers, ref g, l2 cs, listE gradTy gs, ref c, proof], slots :: cs, ref g :: gs)
  let proof := app ``Reached.step ([n t, ref "T"] ++ order ++ [p, S, S', net, C, E, ref s!"cs{t}", Gs, Ht, Hl, .bvar 0, ref s!"order{t}",
    ref s!"batch{t}", ref s!"data{t}", ref s!"packed{t}", hg, ref s!"update{t}", mkApp2 (mkConst ``Eq.refl [1]) natTy p,
    mkApp2 (mkConst ``Eq.refl [1]) natTy (n u.a)])
  prove s!"step{t}" (.forallE `h (reachedE t s.p) (reachedE (t + 1) u.q) .default) (.lam `h (reachedE t s.p) proof .default)

/-- A wrong held-out row in the state after `t` updates. -/
def addWrong (t : Nat) : CoreM Unit := do
  let lines := (← IO.FS.readFile (dir / "wrong.txt")).splitOn "\n"
  let some line := lines.find? fun l => l.startsWith s!"{t} " | throwError "no wrong row"
  let [_, i, a, q] := (line.splitOn " ").map String.toNat! | throwError "wrong row"
  let p ← precisionAt t
  let args := [n p, ref "T", ref s!"net{t}", n i, n a, n q]
  check s!"rival{t}" (app ``wrongK args)
  let e := epochOf t
  let proof := app ``Reached.not_perfect [n t, ref "T", ref s!"st{e}", ref s!"N{e}", n p, ref s!"S{t}", ref s!"net{t}", n i, n a, n q,
    .bvar 0, ref s!"data{t}", ref s!"packed{t}", ref s!"rival{t}"]
  prove s!"wrong{t}" (.forallE `h (reachedE t p) (mkApp (mkConst ``Not) (app ``Solved [n t])) .default) (.lam `h (reachedE t p) proof .default)

/-- The held-out slots, in chunks of `size`. -/
def heldChunks (size : Nat) : CoreM (List (List Nat)) := do
  let some table := Reference.firstShuffle 9312 0x73706C69747301A7 | throwError "split"
  let slots := (table.order.toList.map Fin.val).drop 4656
  return (List.range ((4656 + size - 1) / size)).map fun k => (slots.drop (size * k)).take size

/-- The answer of a slot. -/
def answer (slot : Nat) : Nat := slot / 96 * (slot % 96 + 1) ^ 95 % 97

/-- The answers on the held-out chunks `k` with `k % parts = j` by the state after `t` updates. -/
def addHeld (t size parts j : Nat) : CoreM Unit := do
  let p ← precisionAt t
  for (c, k) in (← heldChunks size).zipIdx do
    if k % parts == j then check s!"held{k}" (app ``heldK [n p, ref s!"net{t}", l1 c, l1 (c.map answer)])

/-- The first perfect state is the one after `t` updates. -/
def addFinal (t size : Nat) : CoreM Unit := do
  let mut reached := ref "reached0"
  let mut none := app ``NonePerfect.zero []
  for k in [0:t] do
    none := app ``NonePerfect.succ [n k, none, app (name s!"wrong{k}") [reached]]
    if k % 8 == 7 then
      prove s!"none{k + 1}" (app ``NonePerfect [n (k + 1)]) none
      none := ref s!"none{k + 1}"
    let p ← precisionAt (k + 1)
    prove s!"reached{k + 1}" (reachedE (k + 1) p) (app (name s!"step{k}") [reached])
    reached := ref s!"reached{k + 1}"
  let p ← precisionAt t
  let net := ref s!"net{t}"
  let cs ← heldChunks size
  check "slots" (app ``slotsK [ref "T", l2 cs])
  let e := epochOf t
  let (held, _) := cs.zipIdx.foldr (init := (app ``held_nil [n p, net], ([] : List (List Nat)))) fun (c, k) (proof, rest) =>
    (app ``held_cons [n p, net, l1 c, l1 (c.map answer), l2 rest, ref s!"held{k}", proof], c :: rest)
  prove "solved" (app ``Solved [n t]) (app ``Reached.perfect [n t, ref "T", ref s!"st{e}", ref s!"N{e}", n p, ref s!"S{t}", net, l2 cs,
    reached, ref s!"data{t}", ref s!"packed{t}", ref "slots", held])
  prove "none" (app ``NonePerfect [n t]) none

elab "capri_orders " k:num : command => liftCoreM (addOrders k.getNat)
elab "capri_state " t:num : command => liftCoreM (addState t.getNat)
elab "capri_grads " t:num : command => liftCoreM (addGrads t.getNat)
elab "capri_start" : command => liftCoreM addStart
elab "capri_step " t:num : command => liftCoreM (addStep t.getNat)
elab "capri_wrong " t:num : command => liftCoreM (addWrong t.getNat)
elab "capri_net " t:num : command => liftCoreM do addNet t.getNat (← digitsAt t.getNat)
elab "capri_held " t:num size:num parts:num j:num : command => liftCoreM (addHeld t.getNat size.getNat parts.getNat j.getNat)
elab "capri_final " t:num size:num : command => liftCoreM (addFinal t.getNat size.getNat)

end CapriNanoGrid
