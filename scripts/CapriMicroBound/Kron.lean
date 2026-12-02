import CapriMicroBound.Program

/-!
# Products and norm certificates by Kronecker substitution

The primitives of the second version of the benchmark. A matrix with 16 columns is one
number, its compact form: the digit `x 2^f + 2^e` of entry `(i, j)` in slot `16 i + j`, a slot
of `b` bits. Multiplying numbers multiplies the polynomials in `Y = 2^b` that they pack, so one
multiplication of the kernel's big numbers does many multiply-adds at once.

* A product `A X` is the sum over `k` of the outer products of column `k` of `A` and row `k`
  of `X`. Column `k` is given as a polynomial with entry `i` in slot `16 i`; its product with
  row `k` puts `a_ik x_kj` in slot `16 i + j`. One multiplication for each column of `A` does
  the multiply-adds of all its entries with that row.
* In `KronCert.lean`, the Gram matrix `XᵀX` is the sum over the rows `r` of `spread(r) r`,
  where `spread(r)` moves entry `j` of `r` from slot `j` to slot `16 j`: one multiplication by
  `∑_m Y^(15 m)` and a mask. No transpose is needed.
* There, a norm bound `‖M‖ ≤ s` is checked against a certificate `W` from the generator:
  `(s² − t) I − MᵀM − WᵀW` must lie within `t/16` of zero in every entry. Then
  `s² I − MᵀM ⪰ WᵀW + t I − (t/16)·16 I ⪰ 0`, whatever `W` is, since `WᵀW` is positive
  semidefinite and the error matrix has row sums at most `t`.

The biases of the digits are removed by correction terms: an extra row of the left factor
gives the column sums of `X`, and the sum of the rows gives those of a Gram matrix.
-/

namespace CapriMicroBound.Kron

noncomputable section

/-- A matrix with 16 columns: its compact form, 0 if it is absent, and its rows. -/
structure Mat where
  c : Nat
  rows : List Nat

/-- The constants of a left factor with `n` rows and `m` columns; its row `n` is the bias row. -/
structure Shape where
  /-- `16 n b`: where row `n` starts. -/
  rowN : Nat
  /-- One in the slots `16 i` for `i ≤ n`. -/
  spN : Nat
  /-- All ones in the slots `16 i` for `i < n`. -/
  colMask : Nat
  /-- `2^(e+1) − 1` in each of the `16 n` slots: the bits of a digit. -/
  val : Nat
  /-- The bits from `e + 1` to `b − f` of each of the `16 n` slots. -/
  high : Nat
  /-- `2^(e+f) + m 2^(2e)` in each of the `16 n` slots. -/
  base : Nat
  /-- `Y^(16 (n+1))`, which keeps `κ` positive. -/
  top : Nat

/-- The constants of the compact format. -/
structure Fmt where
  b : Nat
  f : Nat
  e : Nat
  /-- `2^e`. -/
  bias : Nat
  /-- `2^f − 1`. -/
  round : Nat
  /-- `2^b − 1`. -/
  slot : Nat
  /-- All ones in slots `0..15`. -/
  mask16 : Nat
  /-- `16 b`. -/
  rowShift : Nat
  /-- `16 b i` for `i = 15, …, 0`: the shifts that bring row `i` to slot 0. -/
  shifts : List Nat
  /-- `b j` for `j = 0, …, 15`: the shifts that bring column `j` to slot 0. -/
  colShifts : List Nat
  /-- Left factors of 16 rows and 16 columns, of 16 rows and 97 columns (`Rᵀ`), of 97 rows and
  16 columns (`R̄`), and of one row and 97 columns (`pᵀ`). -/
  s16 : Shape
  s16w : Shape
  s97 : Shape
  s1 : Shape
  /-- One in slots `0..15`. -/
  one16 : Nat
  /-- `2^e`, `2^(e+f)` and `2^(e+1) − 1` in slots `0..15`. -/
  bias16 : Nat
  biasF16 : Nat
  val16 : Nat
  /-- `2^e` in each of the 256 slots: the zero matrix. -/
  zero256 : Nat
  /-- The bits from `e + 1` to `b` of each of the 256 slots. -/
  full256 : Nat
  /-- All ones in slot 256, the bias row of a column. -/
  slotY256 : Nat
  /-- `2^e` in slot 16, and in slot 256. -/
  biasY16 : Nat
  biasY256 : Nat
  /-- One, and `2^e`, in the slots `16 q` for `q < 97`. -/
  sp97 : Nat
  bias97 : Nat
  /-- One in the slots `16 i` for `i < 16`, and all ones there. -/
  sp : Nat
  maskSp : Nat
  /-- One in the slots `15 m` for `m < 16`: moves slot `j` to `16 j`, among others. -/
  pat : Nat
  /-- One in each of the 256 slots. -/
  one256 : Nat
  /-- One in the diagonal slots `17 i`. -/
  ipoly : Nat
  /-- `32 · 2^(2e)` in each of the 256 slots. -/
  bb32 : Nat
  /-- One in the slots `255 − 17 m`: gathers the diagonal into slot 255. -/
  diag : Nat
  /-- One in the slots `15 − m`: gathers a row into slot 15. -/
  gath : Nat
  /-- The bits from `e + 1` to `b` of slots `0..15`. -/
  rowHigh : Nat
  /-- The identity and the pair rotation. -/
  eye : Mat
  rot : Mat
  /-- Left factors of 16 rows and one or two columns, and of one row and one or two columns,
  for the outer products of `KronJac.lean`. -/
  s16x1 : Shape
  s16x2 : Shape
  s1x1 : Shape
  s1x2 : Shape
  /-- `255 b`: the shift that brings slot 255 to slot 0. -/
  at255 : Nat
  /-- `15·2^e`, `2·2^e`, `2^(e+f)` and `2^(e+f+4)`. -/
  bias15 : Nat
  bias2 : Nat
  biasF : Nat
  biasF4 : Nat
  /-- `2^e` in the diagonal slots `17 i`. -/
  biasDiag : Nat
  /-- `2·2^e` in each of the 256 slots. -/
  zero2 : Nat

/-- `⌈a b 2^-f⌉`. -/
def mulUpK (c : Fmt) (a b : Nat) : Nat := Nat.shiftRight (Nat.add (Nat.mul a b) c.round) c.f

/-- The rows of a compact 16×16 matrix, each in slots `0..15`. -/
def rowsK (c : Fmt) (X : Nat) (k : List Nat → Bool) : Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun acc k => k acc)
    (fun s _ ih acc k => force (Nat.land (Nat.shiftRight X s) c.mask16) fun r => ih (List.cons r acc) k)
    c.shifts [] k

/-- The matrix of a compact form. -/
def matK (c : Fmt) (X : Nat) (k : Mat → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool) (rowsK c X fun rs => k ⟨X, rs⟩) (k ⟨0, []⟩) (Nat.beq X 0)

/-- A left factor: its columns `â_k = ∑_i (a_ik 2^f + 2^e) Y^(16 i) + 2^e Y^(16 n)`, and the
constant that removes the biases. -/
structure Left where
  cols : List Nat
  kappa : Nat

/-- `acc + ∑ xs`. -/
def sumK : List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → (Nat → Bool) → Bool) (fun acc k => k acc)
    (fun x _ ih acc k => force (Nat.add acc x) fun acc => ih acc k)

/-- The left factor with columns `cols`. Slot `16 i` of their sum `C` is `ρ_i + m 2^e`, with
`ρ_i` the sum of row `i`; `κ` holds `2^(e+f) − 2^e ρ_i` in the slots of row `i`. -/
def leftK (c : Fmt) (sh : Shape) (cols : List Nat) (k : Left → Bool) : Bool :=
  sumK cols 0 fun C =>
  force (Nat.sub (Nat.add sh.top sh.base) (Nat.shiftLeft (Nat.mul (Nat.land C sh.colMask) c.one16) c.e)) fun kappa =>
  k ⟨cols, kappa⟩

/-- `acc + ∑_k â_k x_k`. -/
def outerK : List Nat → List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → Nat → (Nat → Bool) → Bool) (fun _ acc k => k acc)
    (fun a _ ih xs acc k => headK xs fun x xs => force (Nat.add acc (Nat.mul a x)) fun acc => ih xs acc k)

/-- `A X` from the rows of `X`, rounded down. Slot `(i, j)` of the sum is
`(AX)_ij + 2^e ρ_i + 2^e ∑_k x_kj + m 2^(2e)`, and its row `n` is `2^e ∑_k x_kj + m 2^(2e)`:
subtracting that row from every row and adding `κ` leaves `(AX)_ij + 2^(e+f)`. -/
def mulRowsK (c : Fmt) (sh : Shape) (A : Left) (xs : List Nat) (k : Nat → Bool) : Bool :=
  outerK A.cols xs A.kappa fun acc =>
  force (Nat.land (Nat.shiftRight acc sh.rowN) c.mask16) fun rn =>
  force (Nat.shiftRight (Nat.sub acc (Nat.mul rn sh.spN)) c.f) fun t =>
  guard (Nat.beq (Nat.land t sh.high) 0) (force (Nat.land t sh.val) k)

/-- `A X` for a 16×16 left factor, compact; absent if `X` is. -/
def mulC (c : Fmt) (A : Left) (X : Mat) (k : Nat → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool) (mulRowsK c c.s16 A X.rows k) (k 0) (Nat.beq X.c 0)

/-- `X + Y` for two present compact matrices. -/
def sumC (c : Fmt) (X Y : Nat) (k : Mat → Bool) : Bool :=
  force (Nat.sub (Nat.add X Y) c.zero256) fun Z => guard (Nat.beq (Nat.land Z c.full256) 0) (matK c Z k)

/-- `X + Y`, where an absent matrix counts as zero; the rows of `X` are kept if `Y` is absent. -/
def addM (c : Fmt) (X : Mat) (Y : Nat) (k : Mat → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool)
    (Bool.rec (motive := fun _ => Bool) (sumC c X.c Y k) (matK c Y k) (Nat.beq X.c 0)) (k X) (Nat.beq Y 0)

/-- `X + Y` of two compact forms, where an absent matrix counts as zero. -/
def addCK (c : Fmt) (X Y : Nat) (k : Mat → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool)
    (Bool.rec (motive := fun _ => Bool) (sumC c X Y k) (matK c X k) (Nat.beq Y 0)) (matK c Y k) (Nat.beq X 0)

/-- A mask's numbers: `ks` with all ones in the slots `16 i` of the kept rows and in the bias
row, `fill` with `2^e` in those of the dropped rows. `pos` is `Y^(16 i)` for the next row. -/
def keepK (c : Fmt) : List Nat → Nat → Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → Nat → Nat → (Nat → Nat → Bool) → Bool) (fun _ ks fill k => k ks fill)
    (fun kp _ ih pos ks fill k => force (Nat.shiftLeft pos c.rowShift) fun next =>
      Bool.rec (motive := fun _ => Bool)
        (force (Nat.add fill (Nat.mul c.bias pos)) fun fill => ih next ks fill k)
        (force (Nat.add ks (Nat.mul c.slot pos)) fun ks => ih next ks fill k) (Nat.beq kp 1))

/-- The columns of `diag(keep) A` from those of `A`. -/
def maskColsK (ks fill : Nat) : List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => (List Nat → Bool) → Bool) (fun k => k [])
    (fun col _ ih k => force (Nat.add (Nat.land col ks) fill) fun col => ih fun cols => k (List.cons col cols))

/-- `diag(keep)`. -/
def keepEyeK (c : Fmt) (ks fill : Nat) (k : Mat → Bool) : Bool :=
  force (Nat.add (Nat.land c.eye.c (Nat.mul ks c.one16)) (Nat.mul fill c.one16)) fun E => matK c E k

end

end CapriMicroBound.Kron
