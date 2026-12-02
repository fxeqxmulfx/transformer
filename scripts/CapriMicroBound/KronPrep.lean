import CapriMicroBound.KronJac

/-!
# A row's left factors

The second version of the row program (`KronRow.lean`) multiplies by left factors only. Before
its sources, a row makes them all from its data:
* for each layer, `J_t`, `gJ_τ` and the two curvatures, computed from the row's vectors as
  `KronJac.lean` describes; `Up`, `Down`, `Downᵀ`; and the masked `diag(keep) Upᵀ`,
  `diag(keep) J_t` and `diag(keep) Q_t`;
* for the readout, `R̄ = R − 1vᵀ` with `v = pᵀR`, so that `SR = diag(p) R̄`, and
  `K = Rᵀ diag(p) R̄ = RᵀSR`.

The rows of `R̄` are checked against their bounds from the generator; with `p` they give the
radius bound of the readout's own source, as `readoutK` of the first version does.
-/

namespace CapriMicroBound.Kron

noncomputable section

/-- A layer's shared matrices as columns of left factors: `Up`, `Upᵀ`, `Down`, `Downᵀ`; and
the radii. -/
structure WeightsD where
  up : List Nat
  upT : List Nat
  down : List Nat
  downT : List Nat
  rUp : Nat
  rDown : Nat

/-- What all rows share: the layers, the columns of `R` (97 rows), its rows, the columns of
`Rᵀ`, the radii of the normalized rows, the sources, each as `16 kind + layer`, and the gain
`g`. -/
structure SharedD where
  weights : List WeightsD
  rCols : List Nat
  rRows : List Nat
  rTCols : List Nat
  rho : List Nat
  sources : List Nat
  gain : Nat

/-- A row's layer: the ReLU mask; the rows `n`, `y`, `dn` and `dy`; `1/t` and `1/τ`; the norms
of `x`, `n`, `dd` and `du`. -/
structure LayerD where
  keep : List Nat
  n : Nat
  y : Nat
  dn : Nat
  dy : Nat
  invT : Nat
  invTau : Nat
  nx : Nat
  nn : Nat
  ndd : Nat
  ndu : Nat

/-- A source's certificates: its norm certificates in the order of use, and the bounds on the
rows of `R̄ fx`. -/
structure Src where
  certs : List Cert
  bounds : List Nat

/-- A row: its operands, the last stream norm, the softmax, `|p − e_y|`, its layers, the bounds
on the rows of `R̄`, its sources' certificates, and the 8 + 97 contributions of `jacobian.rs`. -/
structure RowD where
  a : Nat
  b : Nat
  nx : Nat
  p : List Nat
  res : List Nat
  layers : List LayerD
  rbar : List Nat
  srcs : List Src
  claims : List Nat

/-- A layer's left factors for one row. -/
structure LayerL where
  keepUpT : Left
  jt : Left
  keepJt : Left
  gjtau : Left
  keepQt : Left
  qtau : Left
  up : Left
  down : Left
  downT : Left
  keepEye : Mat
  nx : Nat
  nn : Nat
  ndd : Nat
  ndu : Nat

/-- A layer's left factors. -/
def layerK (c : Fmt) (g : Nat) (L : LayerD) (w : WeightsD) (k : LayerL → Bool) : Bool :=
  matsK c g L.n L.dn L.invT L.y L.dy L.invTau fun jtc qtc gjtauc qtauc =>
  keepK c L.keep 1 c.slotY256 0 fun ks fill =>
  maskColsK ks fill w.upT fun cols => leftK c c.s16 cols fun keepUpT =>
  leftK c c.s16 jtc fun jt => maskColsK ks fill jtc fun cols => leftK c c.s16 cols fun keepJt =>
  leftK c c.s16 gjtauc fun gjtau => maskColsK ks fill qtc fun cols => leftK c c.s16 cols fun keepQt =>
  leftK c c.s16 qtauc fun qtau => leftK c c.s16 w.up fun up => leftK c c.s16 w.down fun down =>
  leftK c c.s16 w.downT fun downT => keepEyeK c ks fill fun keepEye =>
  k ⟨keepUpT, jt, keepJt, gjtau, keepQt, qtau, up, down, downT, keepEye, L.nx, L.nn, L.ndd, L.ndu⟩

/-- Every layer's left factors. -/
def layersK (c : Fmt) (g : Nat) : List LayerD → List WeightsD → (List LayerL → Bool) → Bool :=
  List.rec (motive := fun _ => List WeightsD → (List LayerL → Bool) → Bool) (fun _ k => k [])
    (fun L _ ih W k => headK W fun w W => layerK c g L w fun l => ih W fun ls => k (List.cons l ls))

/-- The columns of `R̄ = R − 1vᵀ` from those of `R` and the row `v`. -/
def rbarColsK (c : Fmt) : List Nat → Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun col _ ih v k => force (Nat.land v c.slot) fun vd =>
      force (Nat.sub (Nat.add col c.bias97) (Nat.mul vd c.sp97)) fun col =>
      force (Nat.shiftRight v c.b) fun v => ih v fun cols => k (List.cons col cols))

/-- For each row `R_q`: the row `R̄_q` checked against its bound `β_q`, `⌈p_q β_q⌉`, a bound on
row `q` of `SR`, and the row `p_q R̄_q`, rounded down. -/
def rbarRowsK (c : Fmt) (v : Nat) : List Nat → List Nat → List Nat → (List Nat → List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → List Nat → (List Nat → List Nat → Bool) → Bool) (fun _ _ k => k [] [])
    (fun rr _ ih ps bs k => headK ps fun pd ps => headK bs fun bd bs =>
      force (Nat.sub (Nat.add rr c.bias16) v) fun row => guard (rowCertB c row bd) <|
      force (Nat.sub pd c.bias) fun P =>
      force (Nat.land (Nat.shiftRight (Nat.sub (Nat.add (Nat.mul row P) c.biasF16) (Nat.mul P c.bias16)) c.f) c.val16)
        fun pr => force (mulUpK c P bd) fun rn => ih ps bs fun rns prs => k (List.cons rn rns) (List.cons pr prs))

/-- `∑_q ⌈(⌈rn_q nx⌉ + res_q) ρ_q⌉`. -/
def roBoundK (c : Fmt) (nx : Nat) : List Nat → List Nat → List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → List Nat → Nat → (Nat → Bool) → Bool) (fun _ _ s k => k s)
    (fun rn _ ih res rho s k => headK res fun r res => headK rho fun ρ rho =>
      force (Nat.add s (mulUpK c (Nat.add (mulUpK c rn nx) r) ρ)) fun s => ih res rho s k)

/-- `∑_k ⌈p_k ρ_k⌉`. -/
def pRhoK (c : Fmt) : List Nat → List Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → Nat → (Nat → Bool) → Bool) (fun _ s k => k s)
    (fun p _ ih rho s k => headK rho fun ρ rho => force (Nat.add s (mulUpK c (Nat.sub p c.bias) ρ)) fun s => ih rho s k)

/-- `ζ_q = nx² p_q (P − p_q ρ_q + (1 − p_q) ρ_q)`, where `P = ∑ p_k ρ_k`. -/
def zetaK (c : Fmt) (nx2 P : Nat) : List Nat → List Nat → (List Nat → Bool) → Bool :=
  List.rec (motive := fun _ => List Nat → (List Nat → Bool) → Bool) (fun _ k => k [])
    (fun p _ ih rho k => headK rho fun ρ rho => force (Nat.sub p c.bias) fun pu =>
      force (mulUpK c nx2 (mulUpK c pu (Nat.add (Nat.sub P (Nat.shiftRight (Nat.mul pu ρ) c.f))
        (mulUpK c (Nat.sub (Nat.shiftLeft 1 c.f) pu) ρ)))) fun z => ih rho fun zs => k (List.cons z zs))

/-- A row's left factors and readout constants. -/
structure Prep where
  layers : List LayerL
  rbar : Left
  K : Left
  bound : Nat
  zeta : List Nat

/-- A row's set-up. -/
def prepK (c : Fmt) (s : SharedD) (r : RowD) (k : Prep → Bool) : Bool :=
  layersK c s.gain r.layers s.weights fun Ls =>
  pColsK c r.p fun pc => leftK c c.s1 pc fun pL => mulRowsK c c.s1 pL s.rRows fun v =>
  rbarColsK c s.rCols v fun rc => leftK c c.s97 rc fun rbar =>
  rbarRowsK c v s.rRows r.p r.rbar fun rns prs =>
  leftK c c.s16w s.rTCols fun RT => mulRowsK c c.s16w RT prs fun K =>
  colsK c K c.colShifts fun kc => leftK c c.s16 kc fun KL =>
  roBoundK c r.nx rns r.res s.rho 0 fun bound =>
  pRhoK c r.p s.rho 0 fun P => force (mulUpK c r.nx r.nx) fun nx2 =>
  zetaK c nx2 P r.p s.rho fun zeta => k ⟨Ls, rbar, KL, bound, zeta⟩

end

end CapriMicroBound.Kron
