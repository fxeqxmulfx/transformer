/-!
# Capri-micro's block-Jacobian radius bound as a kernel program

A timing benchmark, not a proof. `jacobian.rs` in `experiments/capri_micro_endpoints` bounds,
for each row of a batch, how far the gradient of each group of weights can move when the
weights move within their radii. Here the same bound is a program on natural numbers that
Lean's kernel evaluates. It is written as the capri-nano certificate writes its programs
(`Transformer.Rotate90.CapriNano.Force`): in continuation-passing style, with recursors for
loops and `force` to evaluate each number once.

Numbers are fixed point with `f` fractional bits. A signed value `x` is the digit
`x 2^f + 2^e`. A matrix is the list of its rows, each packed into one number with a slot of
`b` bits for each of its 16 entries. A left factor is a list of rows of digits. An absent
matrix, an error source that has not reached this point, is the empty list.

The program checks its results against the binary64 values of `jacobian.rs`, within 1/64.
It leaves out the bookkeeping that would make it sound: radii for its own rounding and the
direction of rounding in the products.
-/

namespace CapriMicroBound

noncomputable section

/-- Evaluate `x`, then continue (as `Transformer.Rotate90.CapriNano.force`). -/
def force (x : Nat) (k : Nat → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool) false (k x) (Nat.ble 0 x)

/-- Continue only if `c` holds. -/
def guard (c k : Bool) : Bool := Bool.rec (motive := fun _ => Bool) false k c

/-- `a` if `c`, else `b`. -/
def pick (c : Bool) (a b : Nat) : Nat := Bool.rec (motive := fun _ => Nat) b a c

/-- Both. -/
def andB (x y : Bool) : Bool := Bool.rec (motive := fun _ => Bool) false y x

/-- `∑ a_k X_k`. -/
def dotP (as : List Nat) : List Nat → Nat :=
  List.rec (motive := fun _ => List Nat → Nat) (fun _ => 0)
    (fun a _ ih Xs => List.rec (motive := fun _ => Nat) 0 (fun X Xt _ => Nat.add (Nat.mul a X) (ih Xt)) Xs) as

/-- `∑ a_k`. -/
def sumL (as : List Nat) : Nat := List.rec (motive := fun _ => Nat) 0 (fun a _ ih => Nat.add a ih) as

/-- The length of a list. -/
def lenL {α : Type} (as : List α) : Nat := List.rec (motive := fun _ => Nat) 0 (fun _ _ ih => Nat.succ ih) as

/-- Entry `i`, or `d`. -/
def nth {α : Type} (d : α) (l : List α) : Nat → α :=
  List.rec (motive := fun _ => Nat → α) (fun _ => d)
    (fun x _ ih i => Nat.rec (motive := fun _ => α) x (fun j _ => ih j) i) l

/-- The list in reverse order. -/
def revL {α : Type} (l : List α) : List α :=
  List.rec (motive := fun _ => List α → List α) (fun acc => acc) (fun x _ ih acc => ih (List.cons x acc)) l []

/-- The head and tail of a nonempty list. -/
def headK {α : Type} (l : List α) (k : α → List α → Bool) : Bool :=
  List.rec (motive := fun _ => Bool) false (fun x xs _ => k x xs) l

/-- The constants of the number format. -/
structure Ctx where
  /-- The bias exponent: a digit is `x 2^f + 2^e`. -/
  e : Nat
  /-- Fractional bits. -/
  f : Nat
  /-- Bits of a slot. -/
  b : Nat
  /-- Entries of a packed row. -/
  n : Nat
  /-- `2^e`. -/
  bias : Nat
  /-- One in each slot. -/
  ones : Nat
  /-- A row of zeros: `2^e` in each slot. -/
  zero : Nat
  /-- `2^b − 1`. -/
  slot : Nat
  /-- `2^(e+1) − 1` in each slot. -/
  mask : Nat
  /-- The bits from `e + 1` to `b − f` of each slot. -/
  high : Nat
  /-- The bits from `e + 1` to `b` of each slot. -/
  full : Nat
  /-- `2^(2e)`. -/
  bias2 : Nat
  /-- `2^(e+f)`. -/
  c0 : Nat
  /-- `2^f − 1`. -/
  round : Nat
  /-- The binary logarithm, in units, of the largest entry after a normalization. -/
  target : Nat
  /-- The packed identity. -/
  eye : List Nat
  /-- `⌈2^(r/128 + 32)⌉` for `r < 128`. -/
  table : List Nat
  /-- The shifts of a binary search for the logarithm: 128, 64, …, 1. -/
  steps : List Nat

/-! ## Unsigned scalars -/

/-- `⌈a b 2^-f⌉`. -/
def mulUp (c : Ctx) (a b : Nat) : Nat := Nat.shiftRight (Nat.add (Nat.mul a b) c.round) c.f

/-- `|x|` in units of a digit. -/
def absD (c : Ctx) (v : Nat) : Nat := pick (Nat.ble c.bias v) (Nat.sub v c.bias) (Nat.sub c.bias v)

/-- `⌊log₂ n⌋` for `0 < n < 2^256`, by a binary search over `c.steps` (the kernel has no
native `Nat.log2`). -/
def log2K (c : Ctx) (n : Nat) (k : Nat → Bool) : Bool :=
  List.rec (motive := fun _ => Nat → Nat → (Nat → Bool) → Bool) (fun _ r k => k r)
    (fun s _ ih n r k => force (Nat.shiftRight n s) fun t =>
      Bool.rec (motive := fun _ => Bool) (force (Nat.add r s) fun r => ih t r k) (ih n r k) (Nat.beq t 0)) c.steps n 0 k

/-- Integer Newton steps for `√n` from above. -/
def newtonK (n count : Nat) : Nat → (Nat → Bool) → Bool :=
  Nat.rec (motive := fun _ => Nat → (Nat → Bool) → Bool) (fun s k => k s)
    (fun _ ih s k => force (Nat.shiftRight (Nat.add s (Nat.div n s)) 1) fun s => ih s k) count

/-- An integer at least `√n`. -/
def sqrtUpK (c : Ctx) (n : Nat) (k : Nat → Bool) : Bool :=
  log2K c n fun l => newtonK n 8 (Nat.shiftLeft 1 (Nat.add (Nat.shiftRight l 1) 1)) fun s =>
    force (pick (Nat.ble n (Nat.mul s s)) s (Nat.add s 1)) k

/-! ## Packed matrices -/

/-- One row `∑ a_k M_k`, rescaled by `2^-f`. `cs` packs the column sums of `M` and
`k0 = (len M · 2^(2e) + 2^(e+f))` in each slot: the biases cancel. -/
def oneK (c : Ctx) (M : List Nat) (cs k0 : Nat) (a : List Nat) (k : Nat → Bool) : Bool :=
  force (Nat.sub (Nat.add (dotP a M) k0) (Nat.shiftLeft (Nat.add cs (Nat.mul (sumL a) c.ones)) c.e)) fun t =>
  force (Nat.shiftRight t c.f) fun t =>
  guard (Nat.beq (Nat.land t c.high) 0) <| force (Nat.land t c.mask) k

/-- The rows `∑_k a_k M_k` for the rows `a` of a left factor. -/
def rowsK (c : Ctx) (M : List Nat) (cs k0 : Nat) : List (List Nat) → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => (List Nat → Bool) → Bool) (fun k => k [])
    (fun a _ ih k => oneK c M cs k0 a fun r => ih fun rs => k (List.cons r rs))

/-- The bias term `k0` for `len` summands. -/
def biasK (c : Ctx) (len : Nat) : Nat := Nat.mul (Nat.add (Nat.mul len c.bias2) c.c0) c.ones

/-- `A M` for a left factor `A` and packed `M`; absent if `M` is. -/
def lmulK (c : Ctx) (A : List (List Nat)) (M : List Nat) (k : List Nat → Bool) : Bool :=
  List.rec (motive := fun _ => Bool) (k [])
    (fun _ _ _ => force (sumL M) fun cs => force (biasK c (lenL M)) fun k0 => rowsK c M cs k0 A k) M

/-- Row by row sums of two present matrices. -/
def zipK (c : Ctx) : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun x _ ih N k => headK N fun y ys =>
      force (Nat.sub (Nat.add x y) c.zero) fun r =>
      guard (Nat.beq (Nat.land r c.full) 0) <| ih ys fun rs => k (List.cons r rs))

/-- `M + N`, where an absent matrix counts as zero. -/
def addK (c : Ctx) (M N : List Nat) (k : List Nat → Bool) : Bool :=
  List.rec (motive := fun _ => Bool) (k N)
    (fun _ _ _ => List.rec (motive := fun _ => Bool) (k M) (fun _ _ _ => zipK c M N k) N) M

/-- The rows whose entry of `keep` is not 1 set to zero. -/
def maskK (c : Ctx) (keep : List Nat) (M : List Nat) (k : List Nat → Bool) : Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun r _ ih ks k => headK ks fun kp ks =>
      force (pick (Nat.beq kp 1) r c.zero) fun r => ih ks fun rs => k (List.cons r rs)) M keep k

/-! ## Digits -/

/-- The `n` digits of a packed row. -/
def unpackK (c : Ctx) (count : Nat) : Nat → (List Nat → Bool) → Bool :=
  Nat.rec (motive := fun _ => Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun _ ih X k => force (Nat.land X c.slot) fun v => force (Nat.shiftRight X c.b) fun X =>
      ih X fun l => k (List.cons v l)) count

/-- The digits of a packed matrix. -/
def unpackMK (c : Ctx) (M : List Nat) (k : List (List Nat) → Bool) : Bool :=
  List.rec (motive := fun _ => (List (List Nat) → Bool) → Bool) (fun k => k [])
    (fun r _ ih k => unpackK c c.n r fun d => ih fun ds => k (List.cons d ds)) M k

/-- The largest `|x|` of a row of digits, from `m`. -/
def maxRowK (c : Ctx) : List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → (Nat → Bool) → Bool) (fun m k => k m)
    (fun v _ ih m k => force (absD c v) fun a => force (pick (Nat.ble a m) m a) fun m => ih m k)

/-- The largest `|x|` of a matrix of digits. -/
def maxMK (c : Ctx) : List (List Nat) → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → (Nat → Bool) → Bool) (fun m k => k m)
    (fun r _ ih m k => maxRowK c r m fun m => ih m k)

/-- `∑ x²` of a row of digits, in units of `2^(-2f)`, from `s`. -/
def sqRowK (c : Ctx) : List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → (Nat → Bool) → Bool) (fun s k => k s)
    (fun v _ ih s k => force (absD c v) fun a => force (Nat.add s (Nat.mul a a)) fun s => ih s k)

/-- `∑ x²` of a matrix of digits. -/
def sqMK (c : Ctx) : List (List Nat) → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → (Nat → Bool) → Bool) (fun s k => k s)
    (fun r _ ih s k => sqRowK c r s fun s => ih s k)

/-- The Euclidean norm of a packed row, rounded up, in units. -/
def rowNormK (c : Ctx) (r : Nat) (k : Nat → Bool) : Bool :=
  unpackK c c.n r fun d => sqRowK c d 0 fun s => sqrtUpK c s k

/-- A digit times `2^-s` if `down`, else times `2^s`. -/
def shiftD (c : Ctx) (down : Bool) (s v : Nat) : Nat :=
  Bool.rec (motive := fun _ => Nat) (Nat.sub (Nat.shiftLeft v s) (Nat.sub (Nat.shiftLeft c.bias s) c.bias))
    (Nat.add (Nat.shiftRight v s) (Nat.sub c.bias (Nat.shiftRight c.bias s))) down

/-- A packed row times `2^-s` if `down`, else times `2^s`. -/
def shiftP (c : Ctx) (down : Bool) (s r : Nat) : Nat :=
  Bool.rec (motive := fun _ => Nat)
    (Nat.sub (Nat.shiftLeft r s) (Nat.mul (Nat.sub (Nat.shiftLeft c.bias s) c.bias) c.ones))
    (Nat.add (Nat.land (Nat.shiftRight r s) (Nat.mul (Nat.sub (Nat.shiftLeft 1 (Nat.sub c.b s)) 1) c.ones))
      (Nat.mul (Nat.sub c.bias (Nat.shiftRight c.bias s)) c.ones)) down

/-- Every entry of a list mapped by `g` and forced. -/
def mapK (g : Nat → Nat) : List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => (List Nat → Bool) → Bool) (fun k => k [])
    (fun x _ ih k => force (g x) fun y => ih fun ys => k (List.cons y ys))

/-- Every row of a matrix of digits mapped by `g`. -/
def mapMK (g : Nat → Nat) : List (List Nat) → (List (List Nat) → Bool) → Bool :=
  List.rec (motive := fun _ => (List (List Nat) → Bool) → Bool) (fun k => k [])
    (fun r _ ih k => mapK g r fun r => ih fun rs => k (List.cons r rs))

/-- The first entries of the rows, and the rest of each row (as `CapriNano.headsK`). -/
def headsK (A : List (List Nat)) : (List Nat → List (List Nat) → Bool) → Bool :=
  List.rec (motive := fun _ => (List Nat → List (List Nat) → Bool) → Bool) (fun k => k [] [])
    (fun r _ ih k => List.rec (motive := fun _ => Bool) false
      (fun h t _ => ih fun hs ts => k (List.cons h hs) (List.cons t ts)) r) A

/-- The first `n` columns (as `CapriNano.columnsK`). -/
def columnsK (n : Nat) : List (List Nat) → (List (List Nat) → Bool) → Bool :=
  Nat.rec (motive := fun _ => List (List Nat) → (List (List Nat) → Bool) → Bool) (fun _ k => k [])
    (fun _ ih A k => headsK A fun hs ts => ih ts fun cols => k (List.cons hs cols)) n

/-! ## Norm bounds -/

/-- Scale a packed matrix so that its largest entry lies near `2^target` units. Gives the
scaled matrix, its digits and the binary logarithm `u` of the largest entry before. -/
def stageK (c : Ctx) (P : List Nat) (k : List Nat → List (List Nat) → Nat → Bool) : Bool :=
  unpackMK c P fun D => maxMK c D 0 fun m => log2K c m fun u =>
  Bool.rec (motive := fun _ => Bool)
    (force (Nat.sub c.target u) fun s =>
      mapK (shiftP c false s) P fun P => mapMK (shiftD c false s) D fun D => k P D u)
    (force (Nat.sub u c.target) fun s =>
      mapK (shiftP c true s) P fun P => mapMK (shiftD c true s) D fun D => k P D u)
    (Nat.ble c.target u)

/-- `count` squarings, each after a normalization; `acc` gathers `w u` with `w` halving. -/
def squaresK (c : Ctx) (count : Nat) : List Nat → Nat → Nat → (List Nat → Nat → Bool) → Bool :=
  Nat.rec (motive := fun _ => List Nat → Nat → Nat → (List Nat → Nat → Bool) → Bool) (fun P _ acc k => k P acc)
    (fun _ ih P w acc k => stageK c P fun P D u => lmulK c D P fun Q =>
      force (Nat.add acc (Nat.mul w u)) fun acc => ih Q (Nat.shiftRight w 1) acc k) count

/-- An upper bound, in units, on the largest singular value of a packed square matrix:
`λ_max(MᵀM) ≤ ‖(MᵀM)^32‖_F^(1/32)`, with every normalization by a power of two counted. -/
def normK (c : Ctx) (M : List Nat) (k : Nat → Bool) : Bool :=
  List.rec (motive := fun _ => Bool) (k 0)
    (fun _ _ _ => stageK c M fun M D u0 => columnsK c.n D fun DT => lmulK c DT M fun P =>
      squaresK c 5 P 64 (Nat.mul 128 u0) fun P acc => unpackMK c P fun D => sqMK c D 0 fun fs => log2K c fs fun lfs =>
      force (Nat.sub (Nat.add (Nat.add (Nat.mul 126 c.f) 1) (Nat.add acc lfs)) (Nat.mul 252 c.target))
        fun W => force (Nat.add (Nat.shiftRight (Nat.shiftLeft (nth 0 c.table (Nat.mod W 128)) (Nat.div W 128)) 32) 1) k)
    M

/-! ## One row -/

/-- A layer's shared matrices: `Up` and `Down` as left factors, their transposes, and radii. -/
structure Weights where
  up : List (List Nat)
  upT : List (List Nat)
  down : List (List Nat)
  downT : List (List Nat)
  rUp : Nat
  rDown : Nat

/-- What all rows share: the layers, the packed readout rows `R`, `Rᵀ`, the rotation and the
radii of the normalized rows. -/
structure Shared where
  weights : List Weights
  r : List Nat
  rT : List (List Nat)
  rot : List Nat
  rho : List Nat
  /-- The error sources, each as `16 kind + layer`. -/
  sources : List Nat

/-- A row's layer: the ReLU mask, `J_t`, `gJ_τ`, the curvatures of `t` and `τ`, and the norms
of `x`, `n`, `dd` and `du`. -/
structure Layer where
  keep : List Nat
  jt : List (List Nat)
  gjtau : List (List Nat)
  qt : List (List Nat)
  qtau : List (List Nat)
  nx : Nat
  nn : Nat
  ndd : Nat
  ndu : Nat

/-- A row: its operands, the last stream norm, the softmax, `|p − e_y|`, its layers, and the
8 + 97 contributions that `jacobian.rs` found. -/
structure Row where
  a : Nat
  b : Nat
  nx : Nat
  p : List Nat
  res : List Nat
  layers : List Layer
  claims : List Nat

/-- What the backward pass of a source needs from its forward pass at a layer. -/
structure Fwd where
  nfx : Nat
  nfn : Nat
  fh : List Nat
  fd : List Nat

/-- The readout's precomputed parts: the digits of `SR` and of `RᵀSR`, the radius bound of the
readout source, and `ζ_q`. -/
structure Readout where
  srd : List (List Nat)
  kd : List (List Nat)
  bound : Nat
  zeta : List Nat

/-- Rows `p_q (R_q − v)` of `SR`, where `S = diag p − ppᵀ` and `v = pᵀR`. -/
def srK (c : Ctx) (v : Nat) : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun pq _ ih R k => headK R fun rq rs => force (Nat.sub (Nat.add rq c.zero) v) fun d =>
      oneK c [d] d (biasK c 1) [pq] fun out => ih rs fun rows => k (List.cons out rows))

/-- The row norms of a packed matrix. -/
def rowNormsK (c : Ctx) : List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => (List Nat → Bool) → Bool) (fun k => k [])
    (fun r _ ih k => rowNormK c r fun s => ih fun ss => k (List.cons s ss))

/-- `∑_q ⌈(⌈rn_q nx⌉ + res_q) ρ_q⌉`. -/
def roBoundK (c : Ctx) (nx : Nat) : List Nat → List Nat → List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → List Nat → Nat → (Nat → Bool) → Bool) (fun _ _ s k => k s)
    (fun rn _ ih res rho s k => headK res fun r res => headK rho fun ρ rho =>
      force (Nat.add s (mulUp c (Nat.add (mulUp c rn nx) r) ρ)) fun s => ih res rho s k)

/-- `∑_k ⌈p_k ρ_k⌉`. -/
def pRhoK (c : Ctx) : List Nat → List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → Nat → (Nat → Bool) → Bool) (fun _ s k => k s)
    (fun p _ ih rho s k => headK rho fun ρ rho => force (Nat.add s (mulUp c (Nat.sub p c.bias) ρ)) fun s => ih rho s k)

/-- `ζ_q = nx² p_q (P − p_q ρ_q + (1 − p_q) ρ_q)`, where `P = ∑ p_k ρ_k`. -/
def zetaK (c : Ctx) (nx2 P : Nat) : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun p _ ih rho k => headK rho fun ρ rho => force (Nat.sub p c.bias) fun pu =>
      force (mulUp c nx2 (mulUp c pu (Nat.add (Nat.sub P (Nat.shiftRight (Nat.mul pu ρ) c.f))
        (mulUp c (Nat.sub (Nat.shiftLeft 1 c.f) pu) ρ)))) fun z => ih rho fun zs => k (List.cons z zs))

/-- The parts of the readout that every source shares. -/
def readoutK (c : Ctx) (s : Shared) (r : Row) (k : Readout → Bool) : Bool :=
  lmulK c [r.p] s.r fun vs => headK vs fun v _ =>
  srK c v r.p s.r fun SR => unpackMK c SR fun srd => rowNormsK c SR fun rn =>
  lmulK c s.rT SR fun K => unpackMK c K fun kd =>
  roBoundK c r.nx rn r.res s.rho 0 fun bound =>
  pRhoK c r.p s.rho 0 fun P => force (mulUp c r.nx r.nx) fun nx2 =>
  zetaK c nx2 P r.p s.rho fun zeta => k (Readout.mk srd kd bound zeta)

/-- The start of a source: the identity for `δr_a`, the rotation for `δr_b`, else absent. -/
def startL (c : Ctx) (s : Shared) (kind : Nat) : List Nat :=
  Bool.rec (motive := fun _ => List Nat) (Bool.rec (motive := fun _ => List Nat) [] s.rot (Nat.beq kind 1)) c.eye
    (Nat.beq kind 0)

/-- The end of a layer of the forward pass: the new image `fx + gJ_τ fd` and the record. -/
def fwdEnd (c : Ctx) (L : Layer) (fx fh fn fd : List Nat) (k : Fwd → List Nat → Bool) : Bool :=
  lmulK c L.gjtau fd fun gd => addK c fx gd fun next =>
  normK c fx fun nfx => normK c fn fun nfn => k (Fwd.mk nfx nfn fh fd) next

/-- A layer of the forward pass after `fh`: `fn = J_t fh`, then `fd = Downᵀ fn` or, for the
source `δDownᵀn` of this layer, the identity. -/
def fwdRest (c : Ctx) (kind lay : Nat) (L : Layer) (w : Weights) (i : Nat) (fx fh : List Nat)
    (k : Fwd → List Nat → Bool) : Bool :=
  lmulK c L.jt fh fun fn =>
  Bool.rec (motive := fun _ => Bool) (lmulK c w.downT fn fun fd => fwdEnd c L fx fh fn fd k) (fwdEnd c L fx fh fn c.eye k)
    (andB (Nat.beq kind 3) (Nat.beq i lay))

/-- A source's forward pass from layer `i`: its records, last first, and its last image. -/
def fwdK (c : Ctx) (kind lay : Nat) : List Layer → List Weights → Nat → List Nat → List Fwd →
    (List Fwd → List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Weights → Nat → List Nat → List Fwd → (List Fwd → List Nat → Bool) → Bool)
    (fun _ _ fx recs k => k recs fx)
    (fun L _ ih W i fx recs k => headK W fun w W =>
      Bool.rec (motive := fun _ => Bool)
        (lmulK c w.upT fx fun u => maskK c L.keep u fun fh =>
          fwdRest c kind lay L w i fx fh fun r next => ih W (Nat.succ i) next (List.cons r recs) k)
        (maskK c L.keep c.eye fun fh =>
          fwdRest c kind lay L w i fx fh fun r next => ih W (Nat.succ i) next (List.cons r recs) k)
        (andB (Nat.beq kind 2) (Nat.beq i lay)))

/-- `nx ‖row_q(SR fx)‖ + |res_q| ‖fx‖` for every `q`. -/
def contribK (c : Ctx) (nx fxn : Nat) : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun row _ ih res k => headK res fun rq res => rowNormK c row fun rn =>
      force (Nat.add (mulUp c nx rn) (mulUp c rq fxn)) fun v => ih res fun vs => k (List.cons v vs))

/-- A source at the readout: its contributions to the normalized rows and the start `bx` of
its backward pass (`RᵀSR fx`, or the identity for the readout's own source). -/
def readoutSrcK (c : Ctx) (ro : Readout) (r : Row) (kind : Nat) (fx : List Nat)
    (k : List Nat → List Nat → Bool) : Bool :=
  List.rec (motive := fun _ => Bool) (k [] (Bool.rec (motive := fun _ => List Nat) [] c.eye (Nat.beq kind 6)))
    (fun _ _ _ => normK c fx fun fxn => lmulK c ro.srd fx fun srx => contribK c r.nx fxn srx r.res fun cs =>
      lmulK c ro.kd fx fun bx => k cs bx) fx

/-- The end of a layer of the backward pass: `bu`, the coefficients of `Up` and `Down`, and
`bx + Up bu` (plus the identity for the source `δUp du` of this layer). -/
def bwdRest (c : Ctx) (kind lay : Nat) (F : Fwd) (L : Layer) (w : Weights) (i : Nat) (bx bd bn : List Nat)
    (k : Nat → Nat → List Nat → Bool) : Bool :=
  lmulK c L.jt bn fun t => lmulK c L.qt F.fh fun t' => addK c t t' fun t => maskK c L.keep t fun bu =>
  normK c bd fun nbd => normK c bu fun nbu =>
  force (Nat.add (mulUp c F.nfn L.ndd) (mulUp c L.nn nbd)) fun cd =>
  force (Nat.add (mulUp c F.nfx L.ndu) (mulUp c L.nx nbu)) fun cu =>
  lmulK c w.up bu fun t => addK c bx t fun bx =>
  Bool.rec (motive := fun _ => Bool) (k cu cd bx) (addK c bx c.eye fun bx => k cu cd bx)
    (andB (Nat.beq kind 4) (Nat.beq i lay))

/-- A source's backward pass from the last layer down; gives the coefficients
`[up₀, down₀, up₁, …]` and the last `bx`. -/
def bwdK (c : Ctx) (kind lay : Nat) : List Fwd → List Layer → List Weights → Nat → List Nat → List Nat →
    (List Nat → List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Layer → List Weights → Nat → List Nat → List Nat → (List Nat → List Nat → Bool) → Bool)
    (fun _ _ _ bx out k => k out bx)
    (fun F _ ih Ls W i bx out k => headK Ls fun L Ls => headK W fun w W =>
      lmulK c L.gjtau bx fun t => lmulK c L.qtau F.fd fun t' => addK c t t' fun bd =>
      Bool.rec (motive := fun _ => Bool)
        (lmulK c w.down bd fun bn => bwdRest c kind lay F L w i bx bd bn fun cu cd bx =>
          ih Ls W (Nat.sub i 1) bx (List.cons cu (List.cons cd out)) k)
        (bwdRest c kind lay F L w i bx bd c.eye fun cu cd bx =>
          ih Ls W (Nat.sub i 1) bx (List.cons cu (List.cons cd out)) k)
        (andB (Nat.beq kind 5) (Nat.beq i lay)))

/-- `acc + ⌈x β⌉` over the entries of `xs`; the rest of `acc` unchanged. -/
def accK (c : Ctx) (beta : Nat) : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun a as ih xs k => List.rec (motive := fun _ => Bool) (k (List.cons a as))
      (fun x xs _ => force (Nat.add a (mulUp c x beta)) fun a => ih xs fun rest => k (List.cons a rest)) xs)

/-- `v` added to entry `i`. -/
def addAtK (v : Nat) : List Nat → Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun a as ih i k => Nat.rec (motive := fun _ => Bool) (force (Nat.add a v) fun a => k (List.cons a as))
      (fun j _ => ih j fun rest => k (List.cons a rest)) i)

/-- The bound `β` of a source. -/
def betaOf (c : Ctx) (s : Shared) (r : Row) (ro : Readout) (kind lay : Nat) : Nat :=
  pick (Nat.beq kind 0) (nth 0 s.rho r.a) <| pick (Nat.beq kind 1) (nth 0 s.rho r.b) <|
  pick (Nat.beq kind 6) ro.bound <|
  pick (Nat.beq kind 2) (mulUp c (nth 0 (s.weights.map Weights.rUp) lay) (nth 0 (r.layers.map Layer.nx) lay)) <|
  pick (Nat.beq kind 3) (mulUp c (nth 0 (s.weights.map Weights.rDown) lay) (nth 0 (r.layers.map Layer.nn) lay)) <|
  pick (Nat.beq kind 4) (mulUp c (nth 0 (s.weights.map Weights.rUp) lay) (nth 0 (r.layers.map Layer.ndu) lay))
    (mulUp c (nth 0 (s.weights.map Weights.rDown) lay) (nth 0 (r.layers.map Layer.ndd) lay))

/-- One source: its forward and backward passes, weighted by its bound and added to the
accumulators of the matrices and the normalized rows. -/
def sourceK (c : Ctx) (s : Shared) (r : Row) (ro : Readout) (Ls : List Layer) (W : List Weights)
    (kind lay : Nat) (accM accR : List Nat) (k : List Nat → List Nat → Bool) : Bool :=
  fwdK c kind lay r.layers s.weights 0 (startL c s kind) [] fun recs fx =>
  readoutSrcK c ro r kind fx fun cs bx =>
  bwdK c kind lay recs Ls W (Nat.sub (lenL Ls) 1) bx [] fun out bx => normK c bx fun nb =>
  force (betaOf c s r ro kind lay) fun beta =>
  accK c beta accM out fun accM => accK c beta accR cs fun accR =>
  force (mulUp c nb beta) fun v => addAtK v accR r.a fun accR => addAtK v accR r.b fun accR => k accM accR

/-- All sources, each coded as `16 kind + layer`. -/
def sourcesK (c : Ctx) (s : Shared) (r : Row) (ro : Readout) (Ls : List Layer) (W : List Weights) :
    List Nat → List Nat → List Nat → (List Nat → List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → List Nat → (List Nat → List Nat → Bool) → Bool)
    (fun accM accR k => k accM accR)
    (fun code _ ih accM accR k =>
      sourceK c s r ro Ls W (Nat.div code 16) (Nat.mod code 16) accM accR fun accM accR => ih accM accR k)

/-- `n` zeros. -/
def zerosL (n : Nat) : List Nat := Nat.rec (motive := fun _ => List Nat) [] (fun _ ih => List.cons 0 ih) n

/-- Within 1/64 of each other, or within `2^-16`. Fixed point keeps few bits of the smallest
softmax entries, and the results that scale with them are below `10^-5`. -/
def closeB (x y : Nat) : Bool :=
  andB (Nat.ble (Nat.mul x 64) (Nat.add (Nat.mul y 65) (Nat.shiftLeft 64 16)))
    (Nat.ble (Nat.mul y 64) (Nat.add (Nat.mul x 65) (Nat.shiftLeft 64 16)))

/-- Every entry close to the next claim; continue with the claims left. -/
def checkK : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun cl k => k cl)
    (fun x _ ih cl k => headK cl fun y cl => guard (closeB x y) (ih cl k))

/-- One row's block-Jacobian bound, checked against the values of `jacobian.rs`. -/
def rowK (c : Ctx) (s : Shared) (r : Row) : Bool :=
  readoutK c s r fun ro =>
  sourcesK c s r ro (revL r.layers) (revL s.weights) s.sources (zerosL (Nat.mul 2 (lenL s.weights)))
      (zerosL (lenL s.rho)) fun accM accR =>
  accK c (Nat.shiftLeft 1 c.f) accR ro.zeta fun accR =>
  checkK accM r.claims fun rest => checkK accR rest fun _ => true

end

end CapriMicroBound

namespace CapriMicroBound

noncomputable section

/-- Parts of row 0 against the intermediates of `jacobian.rs` (`BOUND_DEBUG`). Part 0: the
readout source's bound and `ζ`; 1: the row norms of `SR`; 2: the sources' bounds; `3 + j`: the
row coefficients of source `j`. -/
def partK (c : Ctx) (s : Shared) (r : Row) (claims : List Nat) (part : Nat) : Bool :=
  readoutK c s r fun ro =>
  Nat.rec (motive := fun _ => Bool) (checkK (List.cons ro.bound ro.zeta) claims fun _ => true)
    (fun p _ => Nat.rec (motive := fun _ => Bool)
      (lmulK c [r.p] s.r fun vs => headK vs fun v _ => srK c v r.p s.r fun SR => rowNormsK c SR fun rn =>
        checkK rn claims fun _ => true)
      (fun p _ => Nat.rec (motive := fun _ => Bool)
        (mapK (fun code => betaOf c s r ro (Nat.div code 16) (Nat.mod code 16)) s.sources fun bs =>
          checkK bs claims fun _ => true)
        (fun j _ => force (nth 0 s.sources j) fun code => force (Nat.div code 16) fun kind =>
          force (Nat.mod code 16) fun lay =>
          fwdK c kind lay r.layers s.weights 0 (startL c s kind) [] fun recs fx =>
          readoutSrcK c ro r kind fx fun cs bx =>
          bwdK c kind lay recs (revL r.layers) (revL s.weights) 3 bx [] fun _ bx => normK c bx fun nb =>
          accK c (Nat.shiftLeft 1 c.f) (zerosL 97) cs fun acc => addAtK nb acc r.a fun acc =>
          addAtK nb acc r.b fun acc => checkK acc claims fun _ => true) p) p) part

end

end CapriMicroBound
