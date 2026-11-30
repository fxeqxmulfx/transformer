module

public import Transformer.Capri.Defs

/-!
# Attention and the mask-92 ReLU block

Sources: `experiments/capri/src/engine{.rs,/attention.rs,/ssmax.rs,/relative.rs}`.
SSMax is applied over visible keys only. The optional Inkling bias is
added after the content gain. The value path uses its projected coordinates.
-/

@[expose] public section

namespace Transformer.Capri

variable {s : Shape} {A : Type} [AddCommGroup A]

/-- Normalize each projected Q or K head, then rotate its two halves. -/
noncomputable def positionedHead (op : Ops A) (mode : Position) (w : Weights s A)
    (t : ℕ) (x : HeadChannel s → A) : HeadChannel s → A :=
  let n := rms op qkEps x
  match mode with
  | .noPe | .inklingBias => n
  | _ => fun (side, j) =>
      let angle := op.mul (op.constant (mode.bandCoordinate t j)) (frequency op mode w j)
      let c := op.cos angle
      let sn := op.sin angle
      if side.val = 0 then op.mul c (n (0, j)) - op.mul sn (n (1, j))
      else op.mul sn (n (0, j)) + op.mul c (n (1, j))

/-- A query-dependent projection, learned channel scales and an L2 cap.
The distance bank is shared by the heads of this layer. -/
noncomputable def relativeQuery (op : Ops A) (w : Weights s A) (l : Layer s)
    (x : Row s A) (h : Head s) : RelativeChannel → A :=
  let r := fun j =>
    op.mul (project op x (fun i k => w (.relativeProjection l i h k)) j)
      (w (.relativeScale l h j))
  let divisor := op.sqrt (dot op r r) + op.constant (1 / 1000000)
  let clip := op.capOne (op.div (op.constant 8) divisor)
  fun j => op.mul clip (r j)

noncomputable def distanceBias (op : Ops A) (w : Weights s A) (l : Layer s)
    (r : RelativeChannel → A) (lag : ℕ) : A :=
  if fits : lag < s.extent then dot op r (fun j => w (.distance l j ⟨lag, fits⟩)) else 0

/-- One causal head's pre-softmax scores on the query position and its prefix. -/
noncomputable def headScores (op : Ops A) (mode : Position) (w : Weights s A)
    (l : Layer s) (h : Head s) (t : ℕ) (query : Row s A)
    (visible : Fin (t + 1) → Row s A) : Fin (t + 1) → A :=
  let q := positionedHead op mode w t
    (project op query (fun i j => w (.matrix l 0 i (h, j))))
  let gain := op.div (op.mul (w (.scoreScale l h)) (op.constant (Real.log (t + 1))))
    (op.constant (Real.sqrt s.headWidth))
  let relative := relativeQuery op w l query h
  fun u =>
    let k := positionedHead op mode w u.val
      (project op (visible u) (fun i j => w (.matrix l 1 i (h, j))))
    let score := op.mul gain (dot op q k)
    if mode = .inklingBias then score + distanceBias op w l relative (t - u.val)
    else score

/-- Sum the causal value vectors with SSMax's normalized probabilities and
apply the learned multi-head output projection. -/
noncomputable def attention (op : Ops A) (mode : Position) (w : Weights s A) (l : Layer s)
    (t : ℕ) (query : Row s A) (visible : Fin (t + 1) → Row s A) : Row s A :=
  let weights (h : Head s) (u : Fin (t + 1)) :=
    op.exp (headScores op mode w l h t query visible u)
  let attended : Row s A := fun (h, j) =>
    let total := ∑ u, weights h u
    ∑ u, op.mul (op.div (weights h u) total)
      (project op (visible u) (fun i k => w (.matrix l 2 i (h, k))) j)
  project op attended (fun i j => w (.matrix l 3 i j))

/-- With one visible key, SSMax in the Capri README's “Block” section
assigns it weight one in every head. The attention branch composes the
value and output projections, as in the point-read N-Hop specialization. -/
theorem attention_one_visible (mode : Position) (w : Weights s) (l : Layer s)
    (query value : Row s ℝ) :
    attention realOps mode w l 0 query (fun _ => value) =
      project realOps (project realOps value (fun i j => w (.matrix l 2 i j)))
        (fun i j => w (.matrix l 3 i j)) := by
  simp only [attention]
  apply congrArg (fun attended : Row s ℝ =>
    project realOps attended (fun i j => w (.matrix l 3 i j)))
  funext channel
  obtain ⟨head, channel⟩ := channel
  let e : Fin 1 → ℝ :=
    fun u => Real.exp (headScores realOps mode w l head 0 query (fun _ => value) u)
  let v := project realOps value (fun i j => w (.matrix l 2 i j)) (head, channel)
  change (∑ u : Fin 1, (e u / ∑ k : Fin 1, e k) * v) = v
  have he : e 0 ≠ 0 := Real.exp_ne_zero _
  rw [Fin.sum_univ_one, Fin.sum_univ_one, div_self he, one_mul]

/-- At a fixed query in the Capri position-read experiment, NoPE attention
is invariant under reordering the visible rows. Q/K RMSNorm and SSMax use
the same row functions and the same prefix length after reindexing. -/
theorem attention_noPe_reindex (w : Weights s) (l : Layer s) (t : ℕ)
    (query : Row s ℝ) (visible : Fin (t + 1) → Row s ℝ) (π : Equiv.Perm (Fin (t + 1))) :
    attention realOps .noPe w l t query (fun u => visible (π u)) =
      attention realOps .noPe w l t query visible := by
  let probability (rows : Fin (t + 1) → Row s ℝ) (h : Head s) (u : Fin (t + 1)) :=
    Real.exp (headScores realOps .noPe w l h t query rows u)
  have reindex (h : Head s) (u : Fin (t + 1)) :
      probability (fun i => visible (π i)) h u = probability visible h (π u) := by
    rfl
  have denominator (h : Head s) :
      (∑ u, probability (fun i => visible (π i)) h u) = ∑ u, probability visible h u := by
    simp only [reindex]
    exact Equiv.sum_comp π (probability visible h)
  simp only [attention]
  apply congrArg (fun attended : Row s ℝ =>
    project realOps attended (fun i j => w (.matrix l 3 i j)))
  funext channel
  obtain ⟨h, j⟩ := channel
  let value (u : Fin (t + 1)) :=
    project realOps (visible u) (fun i k => w (.matrix l 2 i (h, k))) j
  change (∑ u, (probability (fun i => visible (π i)) h u /
    ∑ k, probability (fun i => visible (π i)) h k) * value (π u)) =
      ∑ u, (probability visible h u / ∑ k, probability visible h k) * value u
  rw [denominator]
  simp only [reindex]
  exact Equiv.sum_comp π (fun u =>
    (probability visible h u / ∑ k, probability visible h k) * value u)

def addWrite (op : Ops A) (γ : ℝ) (x y : Row s A) : Row s A :=
  fun j => x j + op.mul (op.constant γ) (y j)

/-- The projected FFN from capri-mini uses RMSNorm and ReLU on the inner
coordinates. The square FFN writes its activated row directly. -/
noncomputable def ffnWrite (op : Ops A) (w : Weights s A) (l : Layer s) (n : Row s A) :
    Row s A :=
  match s.ffnWidth with
  | none =>
    let z := rms op rowEps (project op n (fun i j => w (.matrix l 4 i j)))
    fun j => op.relu (z j)
  | some _ =>
    let z := rms op rowEps (project op n (fun i j => w (.ffnUp l i j)))
    project op (fun j => op.relu (z j)) (fun i j => w (.ffnDown l i j))

/-- Mask 92 shares the normalized post-attention row with the FFN skip. -/
noncomputable def blockRow (op : Ops A) (mode : Position) (w : Weights s A) (l : Layer s)
    (t : ℕ) (query : Row s A) (visible : Fin (t + 1) → Row s A) : Row s A :=
  let n := rms op rowEps
    (addWrite op (gain s) query (attention op mode w l t query visible))
  addWrite op (gain s) n (ffnWrite op w l n)

/-- A swapped prefix with the same query row gives the same NoPE block
output. This applies to the last position of a one-layer Capri decoder. -/
theorem blockRow_noPe_reindex (w : Weights s) (l : Layer s) (t : ℕ)
    (query : Row s ℝ) (visible : Fin (t + 1) → Row s ℝ) (π : Equiv.Perm (Fin (t + 1))) :
    blockRow realOps .noPe w l t query (fun u => visible (π u)) =
      blockRow realOps .noPe w l t query visible := by
  unfold blockRow
  rw [attention_noPe_reindex w l t query visible π]

noncomputable def block (op : Ops A) (mode : Position)
    (w : Weights s A) (l : Layer s) (x : Stream s A) : Stream s A :=
  fun t => blockRow op mode w l t (x t) (fun u => x u.val)

end Transformer.Capri
