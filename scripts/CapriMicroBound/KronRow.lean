import CapriMicroBound.KronPrep

/-!
# Capri-micro's block-Jacobian radius bound, second version

The program of `Program.lean` with the primitives of `Kron.lean`: products by Kronecker
substitution, and norms checked against certificates instead of bounded by repeated squaring.
Like the first version it is a timing benchmark, not a proof; it checks its 8 + 97 results
against those of `jacobian.rs`, now computed with the certified norms.

The readout's rows change form. Row `q` of `SR fx` is `p_q` times row `q` of `R̄ fx`, so the
program checks a bound on each row of `R̄ fx` and multiplies it by `p_q`. The contributions to
the normalized rows are gathered by source as `∑ β · bound_q`, `∑ β ‖fx‖` and `∑ β ‖bx‖`, and
combined with `nx p_q` and `|res_q|` once at the end.
-/

namespace CapriMicroBound.Kron

noncomputable section

/-- What the backward pass of a source needs from its forward pass at a layer. -/
structure FwdR where
  nfx : Nat
  nfn : Nat
  fh : Mat
  fd : Mat

/-- The start of a source: the identity for `δr_a`, the rotation for `δr_b`, else absent. -/
def startM (c : Fmt) (kind : Nat) : Mat :=
  Bool.rec (motive := fun _ => Mat) (Bool.rec (motive := fun _ => Mat) ⟨0, []⟩ c.rot (Nat.beq kind 1)) c.eye
    (Nat.beq kind 0)

/-- The end of a layer of the forward pass: the next image `fx + gJ_τ fd`, the norms of `fx`
and `fn`, and the record. -/
def fwdEnd (c : Fmt) (L : LayerL) (fx fh fn fd : Mat) (cs : List Cert) (k : FwdR → Mat → List Cert → Bool) :
    Bool :=
  mulC c L.gjtau fd fun gd => addM c fx gd fun next =>
  normC c fx cs fun nfx cs => normC c fn cs fun nfn cs => k ⟨nfx, nfn, fh, fd⟩ next cs

/-- A layer of the forward pass after `fh`: `fn = J_t fh`, then `fd = Downᵀ fn` or, for the
source `δDownᵀn` of this layer, the identity. -/
def fwdRest (c : Fmt) (kind lay : Nat) (L : LayerL) (i : Nat) (fx fh : Mat) (cs : List Cert)
    (k : FwdR → Mat → List Cert → Bool) : Bool :=
  mulC c L.jt fh fun t => matK c t fun fn =>
  Bool.rec (motive := fun _ => Bool) (mulC c L.downT fn fun t => matK c t fun fd => fwdEnd c L fx fh fn fd cs k)
    (fwdEnd c L fx fh fn c.eye cs k) (andB (Nat.beq kind 3) (Nat.beq i lay))

/-- A source's forward pass from layer `i`: its records, last first, and its last image. -/
def fwdK (c : Fmt) (kind lay : Nat) : List LayerL → Nat → Mat → List FwdR → List Cert →
    (List FwdR → Mat → List Cert → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → Mat → List FwdR → List Cert → (List FwdR → Mat → List Cert → Bool) → Bool)
    (fun _ fx recs cs k => k recs fx cs)
    (fun L _ ih i fx recs cs k =>
      Bool.rec (motive := fun _ => Bool)
        (mulC c L.keepUpT fx fun t => matK c t fun fh =>
          fwdRest c kind lay L i fx fh cs fun r next cs => ih (Nat.succ i) next (List.cons r recs) cs k)
        (fwdRest c kind lay L i fx L.keepEye cs fun r next cs => ih (Nat.succ i) next (List.cons r recs) cs k)
        (andB (Nat.beq kind 2) (Nat.beq i lay)))

/-- `acc_q + ⌈bound_q β⌉` for every row `q` of the compact `Z`, each row checked against its
bound. -/
def rowsAccK (c : Fmt) (beta : Nat) : List Nat → Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → List Nat → (List Nat → Bool) → Bool) (fun _ _ k => k [])
    (fun a _ ih Z bs k => headK bs fun bd bs =>
      force (Nat.land Z c.mask16) fun row => guard (rowCertB c row bd) <|
      force (Nat.shiftRight Z c.rowShift) fun Z => force (Nat.add a (mulUpK c bd beta)) fun a =>
      ih Z bs fun rest => k (List.cons a rest))

/-- A source at the readout: `‖fx‖`, the bounds of the rows of `R̄ fx` gathered with `β`, and
the start `bx` of its backward pass (`K fx`, or the identity for the readout's own source). -/
def roSrcK (c : Fmt) (P : Prep) (kind beta : Nat) (fx : Mat) (cs : List Cert) (bs accA : List Nat)
    (k : Nat → Mat → List Cert → List Nat → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool)
    (normC c fx cs fun fxn cs => mulRowsK c c.s97 P.rbar fx.rows fun Z => rowsAccK c beta accA Z bs fun accA =>
      mulC c P.K fx fun t => matK c t fun bx => k fxn bx cs accA)
    (k 0 (Bool.rec (motive := fun _ => Mat) ⟨0, []⟩ c.eye (Nat.beq kind 6)) cs accA) (Nat.beq fx.c 0)

/-- The end of a layer of the backward pass: `bu`, the norms of `bd` and `bu`, the coefficients
of `Up` and `Down`, and `bx + Up bu` (plus the identity for the source `δUp du` of this
layer). -/
def bwdRest (c : Fmt) (kind lay : Nat) (F : FwdR) (L : LayerL) (i : Nat) (bx bd bn : Mat) (cs : List Cert)
    (k : Nat → Nat → Mat → List Cert → Bool) : Bool :=
  mulC c L.keepJt bn fun t => mulC c L.keepQt F.fh fun t' => addCK c t t' fun bu =>
  normC c bd cs fun nbd cs => normC c bu cs fun nbu cs =>
  force (Nat.add (mulUpK c F.nfn L.ndd) (mulUpK c L.nn nbd)) fun cd =>
  force (Nat.add (mulUpK c F.nfx L.ndu) (mulUpK c L.nx nbu)) fun cu =>
  mulC c L.up bu fun t => addM c bx t fun bx =>
  Bool.rec (motive := fun _ => Bool) (k cu cd bx cs) (addM c bx c.eye.c fun bx => k cu cd bx cs)
    (andB (Nat.beq kind 4) (Nat.beq i lay))

/-- A source's backward pass from the last layer down; gives the coefficients
`[up₀, down₀, up₁, …]` and the last `bx`. -/
def bwdK (c : Fmt) (kind lay : Nat) : List FwdR → List LayerL → Nat → Mat → List Nat → List Cert →
    (List Nat → Mat → List Cert → Bool) → Bool :=
  List.rec (motive := fun _ => List LayerL → Nat → Mat → List Nat → List Cert → (List Nat → Mat → List Cert → Bool) → Bool)
    (fun _ _ bx out cs k => k out bx cs)
    (fun F _ ih Ls i bx out cs k => headK Ls fun L Ls =>
      mulC c L.gjtau bx fun t => mulC c L.qtau F.fd fun t' => addCK c t t' fun bd =>
      Bool.rec (motive := fun _ => Bool)
        (mulC c L.down bd fun t => matK c t fun bn => bwdRest c kind lay F L i bx bd bn cs fun cu cd bx cs =>
          ih Ls (Nat.sub i 1) bx (List.cons cu (List.cons cd out)) cs k)
        (bwdRest c kind lay F L i bx bd c.eye cs fun cu cd bx cs =>
          ih Ls (Nat.sub i 1) bx (List.cons cu (List.cons cd out)) cs k)
        (andB (Nat.beq kind 5) (Nat.beq i lay)))

/-- `acc + ⌈x β⌉` over the entries of `xs`; the rest of `acc` unchanged. -/
def accK (c : Fmt) (beta : Nat) : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun a as ih xs k => List.rec (motive := fun _ => Bool) (k (List.cons a as))
      (fun x xs _ => force (Nat.add a (mulUpK c x beta)) fun a => ih xs fun rest => k (List.cons a rest)) xs)

/-- The bound `β` of a source. -/
def betaOf (c : Fmt) (s : SharedD) (r : RowD) (P : Prep) (kind lay : Nat) : Nat :=
  pick (Nat.beq kind 0) (nth 0 s.rho r.a) <| pick (Nat.beq kind 1) (nth 0 s.rho r.b) <|
  pick (Nat.beq kind 6) P.bound <|
  pick (Nat.beq kind 2) (mulUpK c (nth 0 (s.weights.map WeightsD.rUp) lay) (nth 0 (r.layers.map LayerD.nx) lay)) <|
  pick (Nat.beq kind 3) (mulUpK c (nth 0 (s.weights.map WeightsD.rDown) lay) (nth 0 (r.layers.map LayerD.nn) lay)) <|
  pick (Nat.beq kind 4) (mulUpK c (nth 0 (s.weights.map WeightsD.rUp) lay) (nth 0 (r.layers.map LayerD.ndu) lay))
    (mulUpK c (nth 0 (s.weights.map WeightsD.rDown) lay) (nth 0 (r.layers.map LayerD.ndd) lay))

/-- One source: its forward and backward passes, weighted by its bound `β` and added to the
accumulators: of the matrices, of `β bound_q`, of `β ‖fx‖` and of `β ‖bx‖`. -/
def sourceK (c : Fmt) (s : SharedD) (r : RowD) (P : Prep) (Ls : List LayerL) (kind lay : Nat) (src : Src)
    (accM accA : List Nat) (accF accN : Nat) (k : List Nat → List Nat → Nat → Nat → Bool) : Bool :=
  force (betaOf c s r P kind lay) fun beta =>
  fwdK c kind lay P.layers 0 (startM c kind) [] src.certs fun recs fx cs =>
  roSrcK c P kind beta fx cs src.bounds accA fun fxn bx cs accA =>
  bwdK c kind lay recs Ls (Nat.sub (lenL Ls) 1) bx [] cs fun out bx cs =>
  normC c bx cs fun nb _ =>
  accK c beta accM out fun accM =>
  force (Nat.add accF (mulUpK c fxn beta)) fun accF =>
  force (Nat.add accN (mulUpK c nb beta)) fun accN => k accM accA accF accN

/-- All sources, each coded as `16 kind + layer`, with their certificates. -/
def sourcesK (c : Fmt) (s : SharedD) (r : RowD) (P : Prep) (Ls : List LayerL) :
    List Nat → List Src → List Nat → List Nat → Nat → Nat → (List Nat → List Nat → Nat → Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Src → List Nat → List Nat → Nat → Nat → (List Nat → List Nat → Nat → Nat → Bool) → Bool)
    (fun _ accM accA accF accN k => k accM accA accF accN)
    (fun code _ ih srcs accM accA accF accN k => headK srcs fun src srcs =>
      sourceK c s r P Ls (Nat.div code 16) (Nat.mod code 16) src accM accA accF accN fun accM accA accF accN =>
        ih srcs accM accA accF accN k)

/-- The contributions to the normalized rows: `⌈nx ⌈p_q a_q⌉⌉ + ⌈res_q F⌉ + ζ_q`. -/
def finishK (c : Fmt) (nx accF : Nat) : List Nat → List Nat → List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → List Nat → List Nat → (List Nat → Bool) → Bool) (fun _ _ _ k => k [])
    (fun a _ ih ps res zs k => headK ps fun pd ps => headK res fun rq res => headK zs fun z zs =>
      force (Nat.add (Nat.add (mulUpK c nx (mulUpK c (Nat.sub pd c.bias) a)) (mulUpK c rq accF)) z) fun v =>
        ih ps res zs fun vs => k (List.cons v vs))

/-- One row's block-Jacobian bound, checked against the values of `jacobian.rs`. -/
def rowK (c : Fmt) (s : SharedD) (r : RowD) : Bool :=
  prepK c s r fun P =>
  sourcesK c s r P (revL P.layers) s.sources r.srcs (zerosL (Nat.mul 2 (lenL s.weights))) (zerosL (lenL s.rho)) 0 0
    fun accM accA accF accN =>
  finishK c r.nx accF accA r.p r.res P.zeta fun accR =>
  addAtK accN accR r.a fun accR => addAtK accN accR r.b fun accR =>
  checkK accM r.claims fun rest => checkK accR rest fun _ => true

end

end CapriMicroBound.Kron
