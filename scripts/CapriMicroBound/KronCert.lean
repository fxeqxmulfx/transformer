import CapriMicroBound.Kron

/-!
# Norm certificates

`certK` checks `‖M‖ ≤ s 2^-f` against the rows of a matrix `W` that `certify.rs` in
`experiments/capri_micro_endpoints` computes, a factor of `(s² − t) I − MᵀM`. `rowCertB`
checks `‖r‖ ≤ v 2^-f` for a row of 16 digits directly: its squares and its sum come out of two
products.
-/

namespace CapriMicroBound.Kron

noncomputable section

/-- `acc + ∑ spread(r) r` and `sum + ∑ r` over the rows `r`. -/
def gramK (c : Fmt) : List Nat → Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → Nat → (Nat → Nat → Bool) → Bool) (fun acc sum k => k acc sum)
    (fun r _ ih acc sum k => force (Nat.land (Nat.mul r c.pat) c.maskSp) fun s =>
      force (Nat.add acc (Nat.mul s r)) fun acc => force (Nat.add sum r) fun sum => ih acc sum k)

/-- Every row a row of 16 digits. -/
def digitsB (c : Fmt) : List Nat → Bool :=
  List.rec (motive := fun _ => Bool) true
    (fun r _ ih => andB (andB (Nat.ble r c.mask16) (Nat.beq (Nat.land r c.rowHigh) 0)) ih)

/-- `‖M‖ ≤ s 2^-f` for the rows `ms` of `M`, certified by the rows `ws` of `W` and the
tolerance `2^k'` in units of `2^(-2f)`, with `t = 2^(k'+4)`: every entry of
`(s² − t) I − MᵀM − WᵀW` lies in `(−2^k', 2^k']`. In the sum `acc` of both Gram matrices with
biased digits, entry `(i, j)` carries `2^e (u_i + u_j) + 32·2^(2e)`, where `u` is the sum of
all 32 rows; `sum` holds `u + 32·2^e`, from which the correction `2^e (sum_i + sum_j)` is
built. -/
def certK (c : Fmt) (ms ws : List Nat) (s k' : Nat) : Bool :=
  guard (digitsB c ws) <|
  gramK c ms 0 0 fun acc sum => gramK c ws acc sum fun acc sum =>
  force (Nat.land (Nat.mul sum c.pat) c.maskSp) fun ssp =>
  force (Nat.shiftLeft (Nat.add (Nat.mul ssp c.one16) (Nat.mul c.sp sum)) c.e) fun corr =>
  force (Nat.mul s s) fun s2 => force (Nat.shiftLeft 1 (Nat.add k' 4)) fun t =>
  guard (Nat.ble t s2) <|
  force (Nat.add (Nat.add acc c.bb32) (Nat.shiftLeft c.one256 k')) fun P =>
  force (Nat.add corr (Nat.mul (Nat.sub s2 t) c.ipoly)) fun Q =>
  guard (Nat.ble Q P) <|
  force (Nat.sub P Q) fun F =>
  Nat.beq (Nat.land F (Nat.sub (Nat.shiftLeft c.one256 (Nat.add k' 1)) c.one256)) F

/-- `∑_j x_j² ≤ v²` for a row `r` of 16 digits and `v` in units of `2^-f`: the diagonal of
`spread(r) r` holds `(x_j + 2^e)²`, and `r` itself `x_j + 2^e`. -/
def rowCertB (c : Fmt) (r v : Nat) : Bool :=
  Nat.ble
    (Nat.sub (Nat.add (Nat.land (Nat.shiftRight (Nat.mul (Nat.mul (Nat.land (Nat.mul r c.pat) c.maskSp) r) c.diag)
        (Nat.mul 255 c.b)) c.slot) (Nat.shiftLeft 16 (Nat.mul 2 c.e)))
      (Nat.shiftLeft (Nat.land (Nat.shiftRight (Nat.mul r c.gath) (Nat.mul 15 c.b)) c.slot) (Nat.add c.e 1)))
    (Nat.mul v v)

/-- A norm certificate: `s`, `k'` and the rows of `W`. -/
structure Cert where
  s : Nat
  k : Nat
  w : List Nat

/-- The certified norm of `M`, taking the next certificate; 0 for an absent matrix, which
takes none. -/
def normC (c : Fmt) (M : Mat) (cs : List Cert) (k : Nat → List Cert → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool)
    (headK cs fun ct cs => guard (certK c M.rows ct.w ct.s ct.k) (k ct.s cs)) (k 0 cs) (Nat.beq M.c 0)

end

end CapriMicroBound.Kron
