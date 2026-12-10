module

public import Transformer.CapriMilli.V1
public import Mathlib.Analysis.Calculus.FDeriv.Pi

/-!
# Differentiable Milli v1 stacks with axial positions

Field Notes “Capri-Milli v1”, forward and backward bounds. Coordinates are
fixed data. Input rows may depend on the shared checkpoint, as happens when
Centi passes an encoded block to a planner and then to a decoder.
-/

@[expose] public section

namespace Transformer.CapriMilli.V1

open Capri (Shape Weights Row Layer Head HeadChannel Channel addWrite realOps rowEps qkEps project dot gain)
open Landscape.Neural (meanSquare rmsNorm rmsNorm_radicand_pos silu)

variable {s : Shape} {document : ℕ+}

private theorem weight_diff (i : Capri.Coordinate s) :
    Differentiable ℝ (fun w : Weights s => w i) :=
  differentiable_apply i

private theorem div_diff {f g : Weights s → ℝ} (hf : Differentiable ℝ f)
    (hg : Differentiable ℝ g) (h : ∀ w, g w ≠ 0) :
    Differentiable ℝ (fun w => f w / g w) := by
  intro w
  have hi := (hasDerivAt_inv (h w)).differentiableAt.comp w (hg w)
  simp only [div_eq_mul_inv]
  change DifferentiableAt ℝ (f * ((fun y : ℝ => y⁻¹) ∘ g)) w
  exact (hf w).mul hi

/-- Milli v1 RMSNorm is differentiable along differentiable input rows at positive epsilon. -/
theorem rmsNorm_differentiable {ι : Type*} [Fintype ι] {eps : ℝ} (heps : 0 < eps)
    {x : Weights s → ι → ℝ} (hx : ∀ j, Differentiable ℝ (fun w => x w j)) (j : ι) :
    Differentiable ℝ (fun w => rmsNorm eps (x w) j) := by
  have hm : Differentiable ℝ (fun w => eps + meanSquare (x w)) := by
    unfold meanSquare
    fun_prop
  have hpos (w : Weights s) := rmsNorm_radicand_pos heps (x w)
  exact div_diff (hx j) (hm.sqrt fun w => (hpos w).ne')
    (fun w => (Real.sqrt_pos.mpr (hpos w)).ne')

private theorem rowEps_pos : 0 < rowEps := by norm_num [rowEps]

/-- The normalized tied row in Milli v1 is differentiable at every checkpoint. -/
theorem embeddingRow_differentiable (u : Capri.Token s) (j : Channel s) :
    Differentiable ℝ (fun w : Weights s => embeddingRow w u j) :=
  rmsNorm_differentiable rowEps_pos (fun i => weight_diff (.embedding u i)) j

private theorem project_diff {ι κ : Type} [Fintype ι]
    {x : Weights s → ι → ℝ} {wgt : Weights s → ι → κ → ℝ}
    (hx : ∀ i, Differentiable ℝ (fun w => x w i))
    (hm : ∀ i j, Differentiable ℝ (fun w => wgt w i j)) (j : κ) :
    Differentiable ℝ (fun w => project realOps (x w) (wgt w) j) := by
  unfold project realOps
  fun_prop

private theorem rotate_diff (base position : Capri.Band s → ℝ) {x : Weights s → HeadChannel s → ℝ}
    (hx : ∀ j, Differentiable ℝ (fun w => x w j)) (i : HeadChannel s) :
    Differentiable ℝ (fun w => rotateHeadAt base w position (x w) i) := by
  rcases i with ⟨side, j⟩
  have hw := weight_diff (.frequency (s := s) j)
  unfold rotateHeadAt
  by_cases h : side = 0
  · simp only [h, ite_true]
    fun_prop
  · simp only [h, ite_false]
    fun_prop

private theorem queryKey_diff (base : Capri.Band s → ℝ) {qkε : ℝ} (hqk : 0 < qkε) (l : Layer s) (h : Head s) (position : Capri.Band s → ℝ)
    {x : Weights s → Row s ℝ} (hx : ∀ j, Differentiable ℝ (fun w => x w j)) (i : HeadChannel s) :
    Differentiable ℝ (fun w => (queryKeyAtWith base qkε w l h position (x w)).1 i) ∧
      Differentiable ℝ (fun w => (queryKeyAtWith base qkε w l h position (x w)).2 i) := by
  let part (r : Capri.MatrixRole) (w : Weights s) :=
    project realOps (x w) (fun j k => w (.matrix l r j (h, k)))
  let energy (w : Weights s) :=
    (dot realOps (part 0 w) (part 0 w) + dot realOps (part 1 w) (part 1 w)) /
      (2 * (s.headWidth : ℝ)) + qkε
  have dp (r) (j) : Differentiable ℝ (fun w => part r w j) :=
    project_diff hx (fun j k => weight_diff (.matrix l r j (h, k))) j
  have de : Differentiable ℝ energy := by
    unfold energy dot realOps
    fun_prop
  have hp (w) : 0 < energy w := by
    have hq : 0 ≤ dot realOps (part 0 w) (part 0 w) :=
      Finset.sum_nonneg fun _ _ => mul_self_nonneg _
    have hk : 0 ≤ dot realOps (part 1 w) (part 1 w) :=
      Finset.sum_nonneg fun _ _ => mul_self_nonneg _
    unfold energy
    positivity
  have dn (r) (j) : Differentiable ℝ (fun w => part r w j / Real.sqrt (energy w)) :=
    div_diff (dp r j) (de.sqrt fun w => (hp w).ne') (fun w => (Real.sqrt_pos.mpr (hp w)).ne')
  exact ⟨rotate_diff base position (dn 0) i, rotate_diff base position (dn 1) i⟩

/-- Milli v1 attention write, differentiable along a differentiable query row and visible rows;
Centi v2 reuses it under its own feed-forward. -/
theorem attentionWriteAtWith_differentiable (base : Capri.Band s → ℝ) {qkε scoreε : ℝ} (hqk : 0 < qkε) (hscore : 0 < scoreε) (l : Layer s) (t : ℕ) (position : Fin (t + 1) → Capri.Band s → ℝ)
    {x : Weights s → Row s ℝ} {v : Weights s → Fin (t + 1) → Row s ℝ}
    (hx : ∀ i, Differentiable ℝ (fun w => x w i))
    (hv : ∀ u i, Differentiable ℝ (fun w => v w u i)) (j : Channel s) :
    Differentiable ℝ (fun w => attentionWriteAtWith base qkε scoreε w l t position (x w) (v w) j) := by
  let scores (h : Head s) (w : Weights s) (u : Fin (t + 1)) :=
    dot realOps (queryKeyAtWith base qkε w l h (position (Fin.last t)) (x w)).1 (queryKeyAtWith base qkε w l h (position u) (v w u)).2
  have ds (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ (fun w => scores h w u) := by
    unfold scores dot realOps
    exact Differentiable.fun_sum (fun i _ =>
      (queryKey_diff base hqk l h (position (Fin.last t)) hx i).1.fun_mul (queryKey_diff base hqk l h (position u) (hv u) i).2)
  let logits (h : Head s) (w : Weights s) (u : Fin (t + 1)) :=
    w (.scoreScale l h) * Capri.ssmaxRowLog t * rmsNorm scoreε (scores h w) u
  have dl (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ (fun w => logits h w u) := by
    have hf := weight_diff (.scoreScale l h)
    have hr := rmsNorm_differentiable hscore (ds h) u
    unfold logits
    exact (hf.fun_mul (differentiable_const _)).fun_mul hr
  have dm (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ
      (fun w => beforeSSMaxWeights scoreε (w (.scoreScale l h)) (scores h w) u) := by
    change Differentiable ℝ (fun w => Real.exp (logits h w u) / ∑ i, Real.exp (logits h w i))
    have hn (i) := (dl h i).exp
    have hd : Differentiable ℝ (fun w => ∑ i, Real.exp (logits h w i)) := by fun_prop
    exact div_diff (hn u) hd (fun w => (Finset.sum_pos (fun i _ => Real.exp_pos (logits h w i))
      Finset.univ_nonempty).ne')
  have dv (u) (i : Channel s) : Differentiable ℝ
      (fun w => project realOps (v w u) (fun a b => w (.matrix l 2 a b)) i) :=
    project_diff (hv u) (fun a b => weight_diff (.matrix l 2 a b)) i
  unfold attentionWriteAtWith
  apply rmsNorm_differentiable rowEps_pos _ j
  intro i
  apply project_diff _ (fun a b => weight_diff (.matrix l 3 a b))
  intro k
  change Differentiable ℝ (fun w => ∑ u,
    beforeSSMaxWeights scoreε (w (.scoreScale l k.1)) (scores k.1 w) u *
      project realOps (v w u) (fun a b => w (.matrix l 2 a b)) k)
  exact Differentiable.fun_sum (fun u _ => (dm k.1 u).mul (dv u k))

private theorem ffn_diff (l : Layer s) {x : Weights s → Row s ℝ}
    (hx : ∀ i, Differentiable ℝ (fun w => x w i)) (j : Channel s) :
    Differentiable ℝ (fun w => ffnWrite w l (x w) j) := by
  have hu (i) := project_diff hx (fun a b => weight_diff (.ffnUp l a b)) i
  have hs : Differentiable ℝ silu :=
    fun u => (Landscape.Neural.analyticAt_silu u).differentiableAt
  unfold ffnWrite
  exact rmsNorm_differentiable rowEps_pos (project_diff (fun j => rmsNorm_differentiable rowEps_pos
    (fun i => hs.comp (hu i)) j) (fun a b => weight_diff (.ffnDown l a b))) j

/-- Capri-Milli v1, attention and feed-forward residual writes. Each block is differentiable
for a weight-dependent input residual and any fixed stack gain. -/
theorem blockAtWith_differentiable (base : Capri.Band s → ℝ) {qkε scoreε : ℝ} (hqk : 0 < qkε) (hscore : 0 < scoreε)
    (position : Fin (document : ℕ) → Capri.Band s → ℝ) (l : Layer s)
    {x : Weights s → Fin (document : ℕ) → Row s ℝ}
    (hx : ∀ t j, Differentiable ℝ (fun w => x w t j)) (t : Fin (document : ℕ)) (j : Channel s) (γ : ℝ := gain s) :
    Differentiable ℝ (fun w => blockAtWithGain γ base qkε scoreε position w l (x w) t j) := by
  have ha (i) := attentionWriteAtWith_differentiable base hqk hscore l t.val (fun u => position (u.castLE t.isLt)) (hx t) (fun u => hx (u.castLE t.isLt)) i
  let y := fun w i => x w t i + γ * attentionWriteAtWith base qkε scoreε w l t.val (fun u => position (u.castLE t.isLt)) (x w t)
    (fun u => x w (u.castLE t.isLt)) i
  have hy (i) : Differentiable ℝ (fun w => y w i) := (hx t i).add ((ha i).const_mul _)
  exact (hy j).add ((ffn_diff l hy j).const_mul _)

theorem blockAt_differentiable (position : Fin (document : ℕ) → Capri.Band s → ℝ) (l : Layer s)
    {x : Weights s → Fin (document : ℕ) → Row s ℝ}
    (hx : ∀ t j, Differentiable ℝ (fun w => x w t j)) (t : Fin (document : ℕ)) (j : Channel s) :
    Differentiable ℝ (fun w => blockAt position w l (x w) t j) :=
  blockAtWith_differentiable (Capri.baseFrequency s) (by norm_num [qkEps]) (by norm_num) position l hx t j

example (position : Fin (document : ℕ) → Capri.Band s → ℝ) (l : Layer s)
    (tokens : Fin (document : ℕ) → Capri.Token s) (t : Fin (document : ℕ)) (j : Channel s) :
    Differentiable ℝ (fun w => blockAt position w l (fun i => embeddingRow w (tokens i)) t j) :=
  blockAt_differentiable position l (fun i c => embeddingRow_differentiable (tokens i) c) t j

private theorem middle_diff (position : Fin (document : ℕ) → Capri.Band s → ℝ) (ls : List (Layer s))
    (x : Weights s → Fin (document : ℕ) → Row s ℝ)
    (m : Weights s → Fin (document : ℕ) → Option (Row s ℝ))
    (hx : ∀ t j, Differentiable ℝ (fun w => x w t j))
    (hm : ∀ t j, Differentiable ℝ (fun w => (m w t).elim 0 (fun row => row j))) :
    ∀ t j, Differentiable ℝ (fun w => ls.foldl (fun a l =>
      blockAt position w l (Capri.addMessage realOps a (m w))) (x w) t j) := by
  induction ls generalizing x with
  | nil => exact hx
  | cons l ls ih =>
    intro t j
    simp only [List.foldl_cons]
    apply ih
    intro u i
    apply blockAt_differentiable
    intro v k
    have he : (fun w => Capri.addMessage realOps (x w) (m w) v k) =
        (fun w => x w v k + gain s * (m w v).elim 0 (fun row => row k)) := by
      funext w
      cases h : m w v <;> simp [Capri.addMessage, h, addWrite, realOps]
    rw [he]
    exact (hx v k).add ((hm v k).const_mul _)

/-- Milli v1, repeated middle stack. At fixed rotary coordinates, a stack on
differentiable input rows is differentiable through every weight and input use. -/
theorem stackAt_differentiable (position : Fin (document : ℕ) → Capri.Band s → ℝ)
    (input : Weights s → Fin (document : ℕ) → Row s ℝ)
    (hinput : ∀ u k, Differentiable ℝ (fun w => input w u k))
    (passes : Capri.MiddlePasses) (t : Fin (document : ℕ)) (j : Channel s) :
    Differentiable ℝ (fun w : Weights s =>
      Capri.runStack realOps (blockAt position w) id passes (input w) t j) := by
  let start := fun w : Weights s => blockAt position w (Capri.firstLayer s) (input w)
  have hstart (u i) := blockAt_differentiable position (Capri.firstLayer s) hinput u i
  have hloop (n : ℕ) (u : Fin (document : ℕ)) (i : Channel s) :
      Differentiable ℝ (fun w => InklingLoop.passes (Capri.middleWith realOps (blockAt position w))
        id (start w) n u i) := by
    induction n generalizing u i with
    | zero => exact middle_diff position _ start (fun _ _ => none) hstart (by intro; fun_prop) u i
    | succ n ih =>
      exact middle_diff position _ start
        (fun w v => some (InklingLoop.passes (Capri.middleWith realOps (blockAt position w)) id (start w) n v))
        hstart (fun v k => ih v k) u i
  unfold Capri.runStack
  by_cases h : (s.layers : ℕ) = 1
  · simp only [ite_eq_left h]; exact hstart t j
  simp only [ite_eq_right h]
  by_cases hm : 2 < (s.layers : ℕ)
  · simp only [ite_eq_left hm]; exact blockAt_differentiable position _ (hloop _) t j
  · simp only [ite_eq_right hm]; exact blockAt_differentiable position _ hstart t j

end Transformer.CapriMilli.V1
