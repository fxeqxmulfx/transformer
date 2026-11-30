module

public import Transformer.Rotate90.CapriNano.AdamStep
public import Transformer.Rotate90.CapriNano.DataSound

/-!
# The program of one update

`updateK` adds the gradients of the chunks and checks the claimed digits
and radii of the state after an AdamW update.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- Digits and radii of the weights, the first moments and the roots of the second moments. -/
structure State where
  net : NetData
  tableM : List (List ℕ)
  tableX : List (List ℕ)
  tableRm : List ℕ
  tableRs : List ℕ
  layersM : List (List (List ℕ))
  layersX : List (List (List ℕ))
  layerRm : List ℕ
  layerRs : List ℕ

/-- Bounds of the denominators and of the updates in a group, with the multipliers of the errors. -/
structure Hint where
  dmin : ℕ
  qmax : ℕ
  dlow : ℕ
  j1 : ℕ
  j2 : ℕ

/-- Split a list. -/
def un (l : List ℕ) (k : ℕ → List ℕ → Bool) : Bool := List.rec (motive := fun _ => Bool) false (fun a t _ => k a t) l

/-- The coordinates of a row. -/
def coordsK (C : AdamConst) (E dmin qmax : ℕ) (Ws : List ℕ) :
    List ℕ → List ℕ → List ℕ → List ℕ → List ℕ → List ℕ → Bool :=
  List.rec (motive := fun _ => List ℕ → List ℕ → List ℕ → List ℕ → List ℕ → List ℕ → Bool) (fun _ _ _ _ _ _ => true)
    (fun W _ ih Ms Xs gs Ws' Ms' Xs' => un Ms fun M Ms => un Xs fun X Xs => un gs fun g gs =>
      un Ws' fun W' Ws' => un Ms' fun M' Ms' => un Xs' fun X' Xs' =>
      guard (momentK C M X g M' X') <| guard (weightK C E dmin qmax W M' X' W') <| ih Ms Xs gs Ws' Ms' Xs') Ws

/-- The sum of one row over the chunks. -/
def gsumK (n : ℕ) (f : GradData → List ℕ) (Gs : List GradData) : (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → Bool) → Bool) (fun k => k (zerosL n))
    (fun g _ ih k => ih fun acc => zipAddK (f g) acc k) Gs

/-- The sum of one radius over the chunks. -/
def radSum (f : GradData → ℕ) (Gs : List GradData) : ℕ :=
  List.rec (motive := fun _ => ℕ) 0 (fun g _ ih => Nat.add (f g) ih) Gs

/-- A check for each index below `n`. -/
def allK (f : ℕ → Bool) (n : ℕ) : Bool := Nat.rec (motive := fun _ => Bool) true (fun i ih => guard (f i) ih) n

/-- The checks of `RadiiOk`, for a root radius `Rs'` with the rounding `c` included. -/
def radiiK (C : AdamConst) (c : ℕ) (H : Hint) (Rw Rm Rs Rg Rw' Rm' Rs' : ℕ) : Bool :=
  force (Nat.pow 2 (AdamConst.s C)) fun T => force (Nat.pow 2 (AdamConst.q C)) fun Q =>
  force (AdamConst.batch C) fun B =>
  guard (Nat.ble c Rs') <|
  guard (Nat.ble (Nat.add (Nat.add (Nat.mul (Nat.mul 9 B) Rm) Rg) (Nat.mul (Nat.mul (Nat.mul 10 B) T) c))
    (Nat.mul (Nat.mul (Nat.mul 10 B) T) Rm')) <|
  guard (Nat.ble (Nat.add (Nat.mul (Nat.mul 49 (Nat.pow B 2)) (Nat.pow Rs 2)) (Nat.pow Rg 2))
    (Nat.mul (Nat.mul (Nat.mul 50 (Nat.pow B 2)) (Nat.pow 2 (Nat.mul 2 (AdamConst.s C)))) (Nat.pow (Nat.sub Rs' c) 2))) <|
  guard (Nat.ble (Nat.add (Nat.mul (Nat.sub 1000000 (AdamConst.a C)) Rw) (Nat.mul (Nat.mul 1000000 T)
      (Nat.add (Nat.add (mulUp (Nat.add Rm' (Nat.mul 1024 c)) (Hint.j1 H))
        (mulUp (Nat.add (Nat.add (Nat.sub Rs' c) c) (Nat.mul 1025 c)) (Hint.j2 H))) (Nat.mul 2 c))))
    (Nat.mul (Nat.mul 1000000 T) Rw')) <|
  guard (Nat.ble 1 (Hint.dlow H)) <|
  guard (Nat.ble (Nat.add (Hint.dlow H) (Nat.mul (Nat.add (Nat.mul 8 (Nat.add (Nat.sub Rs' c) c)) 2048) Q)) (Hint.dmin H)) <|
  guard (Nat.ble (Nat.mul (Nat.mul (Nat.mul (AdamConst.a C) (Nat.succ (AdamConst.k1 C))) Q) (Nat.pow 2 32))
    (Nat.mul (Hint.j1 H) (Nat.mul 100 (Hint.dlow H)))) <|
  Nat.ble (Nat.mul (Nat.mul (Nat.succ (Hint.qmax H)) (Nat.succ (AdamConst.k2 C))) (Nat.pow 2 32))
    (Nat.mul (Hint.j2 H) (Hint.dlow H))

/-- Row `q` of the table. -/
def tokenK (C : AdamConst) (E : ℕ) (Gs : List GradData) (Hs : List Hint) (S S' : State) (q : ℕ) : Bool :=
  gsumK 32 (fun g => nth [] (GradData.table g) q) Gs fun gs =>
  force (radSum (fun g => nth 0 (GradData.tableRadii g) q) Gs) fun Rg =>
  guard (radiiK C 6 (nth (Hint.mk 0 0 0 0 0) Hs q) (nth 0 (NetData.radii (State.net S)) q) (nth 0 (State.tableRm S) q)
    (nth 0 (State.tableRs S) q) Rg (nth 0 (NetData.radii (State.net S')) q) (nth 0 (State.tableRm S') q)
    (nth 0 (State.tableRs S') q)) <|
  coordsK C E (Hint.dmin (nth (Hint.mk 0 0 0 0 0) Hs q)) (Hint.qmax (nth (Hint.mk 0 0 0 0 0) Hs q))
    (nth [] (NetData.table (State.net S)) q) (nth [] (State.tableM S) q) (nth [] (State.tableX S) q) gs
    (nth [] (NetData.table (State.net S')) q) (nth [] (State.tableM S') q) (nth [] (State.tableX S') q)

/-- Layer `l` of a state. -/
abbrev layerAt (d : NetData) (l : ℕ) : LayerData := nth (LayerData.mk [] 0 0) (NetData.layers d) l

/-- Row `i` of layer `l`. -/
def layerRowK (C : AdamConst) (E : ℕ) (Gs : List GradData) (H : Hint) (S S' : State) (l i : ℕ) : Bool :=
  gsumK 32 (fun g => nth [] (nth [] (GradData.layers g) l) i) Gs fun gs =>
  coordsK C E (Hint.dmin H) (Hint.qmax H) (nth [] (LayerData.mat (layerAt (State.net S) l)) i)
    (nth [] (nth [] (State.layersM S) l) i) (nth [] (nth [] (State.layersX S) l) i) gs
    (nth [] (LayerData.mat (layerAt (State.net S') l)) i)
    (nth [] (nth [] (State.layersM S') l) i) (nth [] (nth [] (State.layersX S') l) i)

/-- Layer `l`. -/
def layerK (C : AdamConst) (E : ℕ) (Gs : List GradData) (Hs : List Hint) (S S' : State) (l : ℕ) : Bool :=
  force (radSum (fun g => nth 0 (GradData.layerRadii g) l) Gs) fun Rg =>
  guard (radiiK C 32 (nth (Hint.mk 0 0 0 0 0) Hs l) (LayerData.radius (layerAt (State.net S) l)) (nth 0 (State.layerRm S) l)
    (nth 0 (State.layerRs S) l) Rg (LayerData.radius (layerAt (State.net S') l)) (nth 0 (State.layerRm S') l)
    (nth 0 (State.layerRs S') l)) <|
  allK (layerRowK C E Gs (nth (Hint.mk 0 0 0 0 0) Hs l) S S' l) 32

/-- The rows have 32 entries below `2 ^ (p + 11)`. -/
def rowsOkK (p : ℕ) (A : List (List ℕ)) : Bool :=
  List.rec (motive := fun _ => Bool) true (fun r _ ih => guard (digitsOk 32 (Nat.pow 2 (Nat.add p 11)) r) ih) A

/-- The matrices have 32 rows of 32 entries. -/
def matsOkK (p : ℕ) (ls : List LayerData) : Bool :=
  List.rec (motive := fun _ => Bool) true (fun l _ ih => guard (Nat.beq
    (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) (LayerData.mat l)) 32) <|
    guard (rowsOkK p (LayerData.mat l)) ih) ls

/-- The shape of a state's weights. -/
def shapeK (p : ℕ) (d : NetData) : Bool :=
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) (NetData.table d)) 97) <|
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) (NetData.layers d)) 4) <|
  matsOkK p (NetData.layers d)

/-- The constants of update `T`. -/
def constK (C : AdamConst) (E T : ℕ) : Bool :=
  force (Nat.pow 10 T) fun t10 => force (Nat.pow 100 T) fun t100 =>
  force (Nat.sub t10 (Nat.pow 9 T)) fun d1 => force (Nat.sub t100 (Nat.pow 98 T)) fun d2 =>
  force (Nat.mul (Nat.pow 2 (Nat.mul 2 (AdamConst.q C))) t100) fun top =>
  guard (Nat.ble 1 T) <| guard (Nat.ble 1 (AdamConst.batch C)) <| guard (Nat.ble (AdamConst.chunks C) (AdamConst.batch C)) <|
  guard (Nat.ble (AdamConst.a C) 1000000) <|
  guard (Nat.beq (AdamConst.k1 C) (Nat.div (Nat.mul t10 (Nat.pow 2 (AdamConst.q C))) d1)) <|
  guard (Nat.ble (Nat.mul (Nat.mul (AdamConst.k2 C) (AdamConst.k2 C)) d2) top) <|
  guard (Nat.ble top (Nat.mul (Nat.mul (Nat.succ (AdamConst.k2 C)) (Nat.succ (AdamConst.k2 C))) d2)) <|
  guard (Nat.ble (Nat.mul E 100000000) (Nat.pow 2 (Nat.mul 2 (AdamConst.q C)))) <|
  Nat.ble (Nat.pow 2 (Nat.mul 2 (AdamConst.q C))) (Nat.mul (Nat.succ E) 100000000)

/-- The update from `S` to `S'` after `t` completed updates. -/
def updateK (C : AdamConst) (E t : ℕ) (Gs : List GradData) (Ht Hl : List Hint) (S S' : State) : Bool :=
  guard (constK C E (Nat.succ t)) <|
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) Gs) (AdamConst.chunks C)) <|
  guard (shapeK (AdamConst.q C) (State.net S')) <|
  guard (allK (tokenK C E Gs Ht S S') 97) <| allK (layerK C E Gs Hl S S') 4

end

end Transformer.Rotate90.CapriNano
