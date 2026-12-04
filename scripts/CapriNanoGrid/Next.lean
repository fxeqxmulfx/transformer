import Transformer.Rotate90.CapriNano.Assemble

/-!
# States that the kernel computes

The certificate stores the digits of a state only at checkpoints. Every other state is the
value of `nextS` at the state before it: the digits of the weights, the first moments and the
roots of the second moments after the AdamW update, computed from the old digits, the sum of
the chunks' gradients and the update's constants, as `momentK` and `weightK` check them. The
radii and the other small numbers of the new state come from the certificate (`Skel`).

Nothing here needs a proof. `updateK` checks every digit of the state after an update, whatever
term gives it, so a wrong digit only makes a check fail. The definitions build lists whose
entries the kernel evaluates when a check asks for them: a check of one row of an update
computes that row of each state back to the last checkpoint, and no other.
-/

namespace CapriNanoGrid

open Transformer.Rotate90.CapriNano

noncomputable section

/-- `n < 4 ^ b`. -/
def belowV (n b : ℕ) : Bool := Nat.beq (Nat.shiftRight n (Nat.mul 2 b)) 0

/-- The least `b` in `[lo, hi]` with `n < 4 ^ b`, by `k` halvings of the interval, for
`n < 4 ^ hi`. -/
def quarterV (n k : ℕ) : ℕ → ℕ → ℕ :=
  Nat.rec (motive := fun _ => ℕ → ℕ → ℕ) (fun _ hi => hi)
    (fun _ ih lo hi => Bool.rec (motive := fun _ => ℕ)
      (ih (Nat.succ (Nat.shiftRight (Nat.add lo hi) 1)) hi)
      (ih lo (Nat.shiftRight (Nat.add lo hi) 1))
      (belowV n (Nat.shiftRight (Nat.add lo hi) 1))) k

/-- Newton's step for `√n` from `x`. -/
def stepV (n x : ℕ) : ℕ := Nat.shiftRight (Nat.add x (Nat.div n x)) 1

/-- The step, unless it goes up. From `x ≥ ⌊√n⌋` it stays at least `⌊√n⌋`. -/
def downV (n x : ℕ) : ℕ := pick (Nat.ble x (stepV n x)) x (stepV n x)

/-- `k` such steps from `x`. -/
def downsV (n x k : ℕ) : ℕ := Nat.rec (motive := fun _ => ℕ) x (fun _ y => downV n y) k

/-- A root of `n` from above, for `4 ^ (b - 1) ≤ n < 4 ^ b`: one Newton step from the root of
the top half of `n`'s digits, at most `d` levels deep. Each level doubles the correct digits,
so the work is that of a few divisions of `n`. -/
def rootFrom (d : ℕ) : ℕ → ℕ → ℕ :=
  Nat.rec (motive := fun _ => ℕ → ℕ → ℕ) (fun n b => downsV n (Nat.shiftLeft 1 b) 12)
    (fun _ ih n b => pick (Nat.ble b 32) (downsV n (Nat.shiftLeft 1 b) 12)
      (stepV n (Nat.shiftLeft (Nat.succ (ih (Nat.shiftRight n (Nat.mul 2 (Nat.sub b (Nat.shiftRight b 1))))
        (Nat.shiftRight b 1))) (Nat.sub b (Nat.shiftRight b 1))))) d

/-- `⌊√n⌋` for `n < 4 ^ hi`. -/
def isqrtV (n hi : ℕ) : ℕ := downsV n (rootFrom 24 n (quarterV n 24 0 hi)) 3

/-- `|g - c 2^(q+s+10)|`, the distance of a summed gradient digit from its bias. -/
def gammaV (C : AdamConst) (g : ℕ) : ℕ :=
  Nat.add (Nat.sub g (Nat.shiftLeft (AdamConst.chunks C) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)))
    (Nat.sub (Nat.shiftLeft (AdamConst.chunks C) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)) g)

/-- The first moment's digit after the update, as `momentK` checks it. -/
def momentV (C : AdamConst) (M g : ℕ) : ℕ :=
  Nat.div (Nat.add (Nat.add (Nat.mul (Nat.mul 9 (AdamConst.batch C)) M) g)
    (Nat.shiftLeft (Nat.sub (AdamConst.batch C) (AdamConst.chunks C)) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)))
    (Nat.shiftLeft (Nat.mul 10 (AdamConst.batch C)) (AdamConst.s C))

/-- The root of the second moment after the update, `⌊√(L / K)⌋` as `momentK` checks it, below
`2 ^ (q + 11)`. -/
def rootV (C : AdamConst) (x g : ℕ) : ℕ :=
  isqrtV (Nat.div (Nat.add (Nat.mul (Nat.mul 49 (Nat.mul (AdamConst.batch C) (AdamConst.batch C))) (Nat.mul x x))
      (Nat.mul (gammaV C g) (gammaV C g)))
    (Nat.shiftLeft (Nat.mul 50 (Nat.mul (AdamConst.batch C) (AdamConst.batch C))) (Nat.mul 2 (AdamConst.s C))))
    (Nat.add (AdamConst.q C) 11)

/-- The weight's digit after the update, as `weightK` checks it, from its new moment `M'` and
root `x'`. -/
def weightV (C : AdamConst) (E W M' x' : ℕ) : ℕ :=
  pick (Nat.ble (Nat.pow 2 (Nat.add (AdamConst.q C) 10)) M')
    (Nat.sub (Nat.div (Nat.add (Nat.mul (Nat.sub 1000000 (AdamConst.a C)) W)
        (Nat.shiftLeft (AdamConst.a C) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)))
        (Nat.shiftLeft 1000000 (AdamConst.s C)))
      (Nat.div (Nat.shiftLeft (Nat.mul (Nat.mul (AdamConst.a C) (AdamConst.k1 C))
          (Nat.add (Nat.sub M' (Nat.pow 2 (Nat.add (AdamConst.q C) 10))) (Nat.sub (Nat.pow 2 (Nat.add (AdamConst.q C) 10)) M')))
        (AdamConst.q C)) (Nat.mul 100 (Nat.add (Nat.mul (AdamConst.k2 C) x') E))))
    (Nat.add (Nat.div (Nat.add (Nat.mul (Nat.sub 1000000 (AdamConst.a C)) W)
        (Nat.shiftLeft (AdamConst.a C) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)))
        (Nat.shiftLeft 1000000 (AdamConst.s C)))
      (Nat.div (Nat.shiftLeft (Nat.mul (Nat.mul (AdamConst.a C) (AdamConst.k1 C))
          (Nat.add (Nat.sub M' (Nat.pow 2 (Nat.add (AdamConst.q C) 10))) (Nat.sub (Nat.pow 2 (Nat.add (AdamConst.q C) 10)) M')))
        (AdamConst.q C)) (Nat.mul 100 (Nat.add (Nat.mul (AdamConst.k2 C) x') E))))

/-- `f` on the entries of two lists, as long as both last. -/
def zipV (f : ℕ → ℕ → ℕ) (as : List ℕ) : List ℕ → List ℕ :=
  List.rec (motive := fun _ => List ℕ → List ℕ) (fun _ => [])
    (fun a _ ih bs => List.rec (motive := fun _ => List ℕ) [] (fun b bt _ => List.cons (f a b) (ih bt)) bs) as

/-- `f` on the entries of three lists. -/
def zip3V (f : ℕ → ℕ → ℕ → ℕ) (as : List ℕ) : List ℕ → List ℕ → List ℕ :=
  List.rec (motive := fun _ => List ℕ → List ℕ → List ℕ) (fun _ _ => [])
    (fun a _ ih bs cs => List.rec (motive := fun _ => List ℕ) []
      (fun b bt _ => List.rec (motive := fun _ => List ℕ) [] (fun c ct _ => List.cons (f a b c) (ih bt ct)) cs) bs) as

/-- `f` on the rows of two matrices. -/
def zipLV (f : List ℕ → List ℕ → List ℕ) (as : List (List ℕ)) : List (List ℕ) → List (List ℕ) :=
  List.rec (motive := fun _ => List (List ℕ) → List (List ℕ)) (fun _ => [])
    (fun a _ ih bs => List.rec (motive := fun _ => List (List ℕ)) [] (fun b bt _ => List.cons (f a b) (ih bt)) bs) as

/-- The sum over the chunks of a gradient's matrix of `n` rows, which `f` takes from a chunk. -/
def gsumLV (n : ℕ) (f : GradData → List (List ℕ)) (Gs : List GradData) : List (List ℕ) :=
  List.rec (motive := fun _ => List (List ℕ))
    (Nat.rec (motive := fun _ => List (List ℕ)) [] (fun _ ih => List.cons (zerosL 32) ih) n)
    (fun g _ ih => zipLV (zipV Nat.add) (f g) ih) Gs

/-- The first moments after the update, row by row, from the old ones and the summed gradient. -/
def mRowsV (C : AdamConst) (Ms Gr : List (List ℕ)) : List (List ℕ) := zipLV (zipV (momentV C)) Ms Gr

/-- The roots of the second moments after the update. -/
def xRowsV (C : AdamConst) (Xs Gr : List (List ℕ)) : List (List ℕ) := zipLV (zipV (rootV C)) Xs Gr

/-- `f` on the rows of four matrices. -/
def zipL4V (f : List ℕ → List ℕ → List ℕ → List ℕ → List ℕ) (as : List (List ℕ)) :
    List (List ℕ) → List (List ℕ) → List (List ℕ) → List (List ℕ) :=
  List.rec (motive := fun _ => List (List ℕ) → List (List ℕ) → List (List ℕ) → List (List ℕ)) (fun _ _ _ => [])
    (fun a _ ih bs cs ds => List.rec (motive := fun _ => List (List ℕ)) []
      (fun b bt _ => List.rec (motive := fun _ => List (List ℕ)) []
        (fun c ct _ => List.rec (motive := fun _ => List (List ℕ)) []
          (fun d dt _ => List.cons (f a b c d) (ih bt ct dt)) ds) cs) bs) as

/-- The weights after the update, from the rows of the old weights, moments and roots and the
summed gradient. -/
def wRowsV (C : AdamConst) (E : ℕ) (Ws Ms Xs Gr : List (List ℕ)) : List (List ℕ) :=
  zipL4V (fun W M X g => zip3V (weightV C E) W (zipV (momentV C) M g) (zipV (rootV C) X g)) Ws Ms Xs Gr

/-- The small numbers of a state, which the certificate stores for every state. -/
structure Skel where
  gainGrid : ℕ
  gainUp : ℕ
  degree : ℕ
  scale : ℕ
  radius : ℕ
  size : ℕ
  radii : List ℕ
  tableRm : List ℕ
  tableRs : List ℕ
  layerRadius : List ℕ
  layerOp : List ℕ
  layerRm : List ℕ
  layerRs : List ℕ

/-- The summed gradient of layer `l`. -/
def layerGradV (Gs : List GradData) (l : ℕ) : List (List ℕ) := gsumLV 32 (fun g => nth [] (GradData.layers g) l) Gs

/-- Layer `l` after the update. -/
def layerV (C : AdamConst) (E : ℕ) (Gs : List GradData) (K : Skel) (S : State) (l : ℕ) : LayerData :=
  LayerData.mk (wRowsV C E (LayerData.mat (layerAt (State.net S) l)) (nth [] (State.layersM S) l)
    (nth [] (State.layersX S) l) (layerGradV Gs l)) (nth 0 (Skel.layerRadius K) l) (nth 0 (Skel.layerOp K) l)

/-- The state after the update from `S` with the constants `C` and `E` and the chunks' gradients
`Gs`, with the small numbers `K`. -/
def nextS (C : AdamConst) (E : ℕ) (Gs : List GradData) (K : Skel) (S : State) : State :=
  State.mk
    (NetData.mk (Skel.gainGrid K) (Skel.gainUp K) (Skel.degree K) (Skel.scale K)
      (wRowsV C E (NetData.table (State.net S)) (State.tableM S) (State.tableX S) (gsumLV 97 GradData.table Gs))
      (Skel.radii K) (Skel.radius K) (Skel.size K)
      [layerV C E Gs K S 0, layerV C E Gs K S 1, layerV C E Gs K S 2, layerV C E Gs K S 3])
    (mRowsV C (State.tableM S) (gsumLV 97 GradData.table Gs))
    (xRowsV C (State.tableX S) (gsumLV 97 GradData.table Gs))
    (Skel.tableRm K) (Skel.tableRs K)
    [mRowsV C (nth [] (State.layersM S) 0) (layerGradV Gs 0), mRowsV C (nth [] (State.layersM S) 1) (layerGradV Gs 1),
      mRowsV C (nth [] (State.layersM S) 2) (layerGradV Gs 2), mRowsV C (nth [] (State.layersM S) 3) (layerGradV Gs 3)]
    [xRowsV C (nth [] (State.layersX S) 0) (layerGradV Gs 0), xRowsV C (nth [] (State.layersX S) 1) (layerGradV Gs 1),
      xRowsV C (nth [] (State.layersX S) 2) (layerGradV Gs 2), xRowsV C (nth [] (State.layersX S) 3) (layerGradV Gs 3)]
    (Skel.layerRm K) (Skel.layerRs K)

end

end CapriNanoGrid
