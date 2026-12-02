import CapriMicroBound.KronCert

/-!
# A layer's normalization matrices

Each normalization `s ↦ s/σ(s)` gives the row program two matrices at `s = σy`: its Jacobian
`(I − y yᵀ/16)/σ`, times the gain `g` for the second normalization of a layer, and its
curvature against the cotangent `v`, `(3c y yᵀ/16 − v yᵀ − y vᵀ − c I)/(16 σ²)` with
`c = y·v`. Both are a multiple of the identity plus a few outer products, and an outer product
`u wᵀ` is one product of the 16×1 left factor `u` with the row `w`. So a row brings `y`, `v`
and `1/σ` in place of 512 digits, and the kernel computes:
* `c`, the trace of `y vᵀ`, gathered from its diagonal by one multiplication;
* with `γ = 1/(16σ²)`, the rows `(a/16) y`, `−γ y` and `−γ v + (3γc/16) y`, each from a
  one-row product;
* `J = a I − y ((a/16) y)ᵀ` and `Q = v (−γ y)ᵀ + y (−γ v + (3γc/16) y)ᵀ − γ c I`;
* their columns, as left factors.
-/

namespace CapriMicroBound.Kron

noncomputable section

/-- The columns of a compact 16×16 matrix as a left factor. -/
def colsK (c : Fmt) (K : Nat) : List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => (List Nat → Bool) → Bool) (fun k => k [])
    (fun s _ ih k => force (Nat.add (Nat.land (Nat.shiftRight K s) c.s16.colMask) c.biasY256) fun col =>
      ih fun cols => k (List.cons col cols))

/-- The columns of a one-row left factor from its digits. -/
def pColsK (c : Fmt) : List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => (List Nat → Bool) → Bool) (fun k => k [])
    (fun p _ ih k => force (Nat.add p c.biasY16) fun col => ih fun cols => k (List.cons col cols))

/-- A row as the one column of a 16×1 left factor: entry `j` moves to slot `16 j`, and the bias
row gets `2^e`. -/
def spreadK (c : Fmt) (r : Nat) (k : Nat → Bool) : Bool :=
  force (Nat.add (Nat.land (Nat.mul r c.pat) c.maskSp) c.biasY256) k

/-- `∑_k a_k x_k` for the digits `as` of the `a_k` and the rows `xs`, rounded down. -/
def combK (c : Fmt) (sh : Shape) (as xs : List Nat) (k : Nat → Bool) : Bool :=
  pColsK c as fun cols => leftK c sh cols fun L => mulRowsK c sh L xs k

/-- For the rows `y`, `v` and the unsigned digits `a` and `b`, the compact
`J = a (I − y yᵀ/16)` and `Q = b² (3c y yᵀ/16 − v yᵀ − y vᵀ − c I)/16`, with `c = y·v`. -/
def normK (c : Fmt) (y v a b : Nat) (k : Nat → Nat → Bool) : Bool :=
  spreadK c y fun yc => spreadK c v fun vc =>
  leftK c c.s16x1 [yc] fun Ly =>
  mulRowsK c c.s16x1 Ly [v] fun P =>
  -- The diagonal of `y vᵀ` holds `y_i v_i + 2^e`, so its sum less `15·2^e` is `c + 2^e`.
  force (Nat.sub (Nat.land (Nat.shiftRight (Nat.mul P c.diag) c.at255) c.slot) c.bias15) fun cb =>
  force (Nat.shiftRight (Nat.mul b b) (Nat.add c.f 4)) fun γ =>
  force (Nat.mul 3 γ) fun γ3 =>
  force (Nat.shiftRight (Nat.sub (Nat.add (Nat.mul γ3 cb) c.biasF4) (Nat.mul γ3 c.bias)) (Nat.add c.f 4)) fun s =>
  force (Nat.sub c.bias2 (Nat.shiftRight (Nat.sub (Nat.add (Nat.mul γ cb) c.biasF) (Nat.mul γ c.bias)) c.f)) fun d =>
  force (Nat.sub c.bias γ) fun mγ =>
  combK c c.s1x1 [Nat.add (Nat.shiftRight a 4) c.bias] [y] fun w =>
  combK c c.s1x1 [mγ] [y] fun r1 =>
  combK c c.s1x2 [mγ, s] [v, y] fun r2 =>
  mulRowsK c c.s16x1 Ly [w] fun PJ =>
  force (Nat.sub (Nat.add (Nat.mul a c.ipoly) c.zero2) PJ) fun J =>
  leftK c c.s16x2 [vc, yc] fun L2 => mulRowsK c c.s16x2 L2 [r1, r2] fun PQ =>
  force (Nat.sub (Nat.add PQ (Nat.mul d c.ipoly)) c.biasDiag) fun Q =>
  guard (andB (Nat.beq (Nat.land J c.full256) 0) (Nat.beq (Nat.land Q c.full256) 0)) (k J Q)

/-- A layer's `J_t`, `Q_t`, `gJ_τ` and `Q_τ` as columns of left factors, from `n`, `dn`, `1/t`,
`y`, `dy`, `1/τ` and the gain `g`. -/
def matsK (c : Fmt) (g n dn invT y dy invTau : Nat) (k : List Nat → List Nat → List Nat → List Nat → Bool) :
    Bool :=
  normK c n dn invT invT fun Jt Qt => normK c y dy (mulUpK c g invTau) invTau fun Jτ Qτ =>
  colsK c Jt c.colShifts fun jt => colsK c Qt c.colShifts fun qt =>
  colsK c Jτ c.colShifts fun gjtau => colsK c Qτ c.colShifts fun qtau => k jt qt gjtau qtau

end

end CapriMicroBound.Kron
