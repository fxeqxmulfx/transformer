module

public import Transformer.CapriMilli.V1.BackwardBounds
public import Mathlib.Analysis.Calculus.FDeriv.Pi
public import Mathlib.Analysis.InnerProductSpace.Adjoint

/-!
# The v1 readout is differentiable in its weights

Field Notes “Capri-Milli v1”, forward and backward bounds. Every score row
has at least one visible key, and the actual RMSNorm denominators have
positive epsilon. The zero checkpoint cancels both factors of the tied dot
product, including their first-order contributions.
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

private theorem rms_diff {ι : Type*} [Fintype ι] {eps : ℝ} (heps : 0 < eps)
    {x : Weights s → ι → ℝ} (hx : ∀ j, Differentiable ℝ (fun w => x w j)) (j : ι) :
    Differentiable ℝ (fun w => rmsNorm eps (x w) j) := by
  have hm : Differentiable ℝ (fun w => eps + meanSquare (x w)) := by
    unfold meanSquare
    fun_prop
  have hpos (w : Weights s) := rmsNorm_radicand_pos heps (x w)
  exact div_diff (hx j) (hm.sqrt fun w => (hpos w).ne')
    (fun w => (Real.sqrt_pos.mpr (hpos w)).ne')

private theorem rowEps_pos : 0 < rowEps := by norm_num [rowEps]

private theorem embedding_diff (u : Capri.Token s) (j : Channel s) :
    Differentiable ℝ (fun w : Weights s => embeddingRow w u j) :=
  rms_diff rowEps_pos (fun i => weight_diff (.embedding u i)) j

private theorem project_diff {ι κ : Type} [Fintype ι]
    {x : Weights s → ι → ℝ} {wgt : Weights s → ι → κ → ℝ}
    (hx : ∀ i, Differentiable ℝ (fun w => x w i))
    (hm : ∀ i j, Differentiable ℝ (fun w => wgt w i j)) (j : κ) :
    Differentiable ℝ (fun w => project realOps (x w) (wgt w) j) := by
  unfold project realOps
  fun_prop

private theorem rotate_diff (t : ℕ) {x : Weights s → HeadChannel s → ℝ}
    (hx : ∀ j, Differentiable ℝ (fun w => x w j)) (i : HeadChannel s) :
    Differentiable ℝ (fun w => rotateHead w t (x w) i) := by
  rcases i with ⟨side, j⟩
  have hw := weight_diff (.frequency (s := s) j)
  unfold rotateHead rotateHeadAt
  by_cases h : side = 0
  · simp only [h, ite_true]
    fun_prop
  · simp only [h, ite_false]
    fun_prop

private theorem queryKey_diff (l : Layer s) (h : Head s) (t : ℕ)
    {x : Weights s → Row s ℝ} (hx : ∀ j, Differentiable ℝ (fun w => x w j)) (i : HeadChannel s) :
    Differentiable ℝ (fun w => (queryKey w l h t (x w)).1 i) ∧
      Differentiable ℝ (fun w => (queryKey w l h t (x w)).2 i) := by
  let part (r : Capri.MatrixRole) (w : Weights s) :=
    project realOps (x w) (fun j k => w (.matrix l r j (h, k)))
  let energy (w : Weights s) :=
    (dot realOps (part 0 w) (part 0 w) + dot realOps (part 1 w) (part 1 w)) /
      (2 * (s.headWidth : ℝ)) + qkEps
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
    have he : 0 < qkEps := by norm_num [qkEps]
    unfold energy
    positivity
  have dn (r) (j) : Differentiable ℝ (fun w => part r w j / Real.sqrt (energy w)) :=
    div_diff (dp r j) (de.sqrt fun w => (hp w).ne') (fun w => (Real.sqrt_pos.mpr (hp w)).ne')
  exact ⟨rotate_diff t (dn 0) i, rotate_diff t (dn 1) i⟩

private theorem attention_diff (l : Layer s) (t : ℕ)
    {x : Weights s → Row s ℝ} {v : Weights s → Fin (t + 1) → Row s ℝ}
    (hx : ∀ i, Differentiable ℝ (fun w => x w i))
    (hv : ∀ u i, Differentiable ℝ (fun w => v w u i)) (j : Channel s) :
    Differentiable ℝ (fun w => attentionWrite w l t (x w) (v w) j) := by
  let scores (h : Head s) (w : Weights s) (u : Fin (t + 1)) :=
    dot realOps (queryKey w l h t (x w)).1 (queryKey w l h u.val (v w u)).2
  have ds (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ (fun w => scores h w u) := by
    unfold scores dot realOps
    exact Differentiable.fun_sum (fun i _ =>
      (queryKey_diff l h t hx i).1.fun_mul (queryKey_diff l h u.val (hv u) i).2)
  let logits (h : Head s) (w : Weights s) (u : Fin (t + 1)) :=
    w (.scoreScale l h) * Capri.ssmaxRowLog t * rmsNorm (1 / 100000000) (scores h w) u
  have dl (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ (fun w => logits h w u) := by
    have hf := weight_diff (.scoreScale l h)
    have hr := rms_diff (by norm_num : (0 : ℝ) < 1 / 100000000) (ds h) u
    unfold logits
    exact (hf.fun_mul (differentiable_const _)).fun_mul hr
  have dm (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ
      (fun w => beforeSSMaxWeights (1 / 100000000) (w (.scoreScale l h)) (scores h w) u) := by
    change Differentiable ℝ (fun w => Real.exp (logits h w u) / ∑ i, Real.exp (logits h w i))
    have hn (i) := (dl h i).exp
    have hd : Differentiable ℝ (fun w => ∑ i, Real.exp (logits h w i)) := by fun_prop
    exact div_diff (hn u) hd (fun w => (Finset.sum_pos (fun i _ => Real.exp_pos (logits h w i))
      Finset.univ_nonempty).ne')
  have dv (u) (i : Channel s) : Differentiable ℝ
      (fun w => project realOps (v w u) (fun a b => w (.matrix l 2 a b)) i) :=
    project_diff (hv u) (fun a b => weight_diff (.matrix l 2 a b)) i
  unfold attentionWrite attentionWriteAt
  apply rms_diff rowEps_pos _ j
  intro i
  apply project_diff _ (fun a b => weight_diff (.matrix l 3 a b))
  intro k
  change Differentiable ℝ (fun w => ∑ u,
    beforeSSMaxWeights (1 / 100000000) (w (.scoreScale l k.1)) (scores k.1 w) u *
      project realOps (v w u) (fun a b => w (.matrix l 2 a b)) k)
  exact Differentiable.fun_sum (fun u _ => (dm k.1 u).mul (dv u k))

private theorem ffn_diff (l : Layer s) {x : Weights s → Row s ℝ}
    (hx : ∀ i, Differentiable ℝ (fun w => x w i)) (j : Channel s) :
    Differentiable ℝ (fun w => ffnWrite w l (x w) j) := by
  have hu (i) := project_diff hx (fun a b => weight_diff (.ffnUp l a b)) i
  have hs : Differentiable ℝ silu :=
    fun u => (Landscape.Neural.analyticAt_silu u).differentiableAt
  unfold ffnWrite
  exact rms_diff rowEps_pos (project_diff (fun j => rms_diff rowEps_pos
    (fun i => hs.comp (hu i)) j) (fun a b => weight_diff (.ffnDown l a b))) j

private theorem block_diff (l : Layer s)
    {x : Weights s → Fin (document : ℕ) → Row s ℝ}
    (hx : ∀ t j, Differentiable ℝ (fun w => x w t j)) (t : Fin (document : ℕ)) (j : Channel s) :
    Differentiable ℝ (fun w => block w l (x w) t j) := by
  have ha (i) := attention_diff l t.val (hx t) (fun u => hx (u.castLE t.isLt)) i
  let y := fun w i => x w t i + gain s * attentionWrite w l t.val (x w t)
    (fun u => x w (u.castLE t.isLt)) i
  have hy (i) : Differentiable ℝ (fun w => y w i) := (hx t i).add ((ha i).const_mul _)
  exact (hy j).add ((ffn_diff l hy j).const_mul _)

private theorem middle_diff (ls : List (Layer s))
    (x : Weights s → Fin (document : ℕ) → Row s ℝ)
    (m : Weights s → Fin (document : ℕ) → Option (Row s ℝ))
    (hx : ∀ t j, Differentiable ℝ (fun w => x w t j))
    (hm : ∀ t j, Differentiable ℝ (fun w => (m w t).elim 0 (fun row => row j))) :
    ∀ t j, Differentiable ℝ (fun w => ls.foldl (fun a l =>
      block w l (Capri.addMessage realOps a (m w))) (x w) t j) := by
  induction ls generalizing x with
  | nil => exact hx
  | cons l ls ih =>
    intro t j
    simp only [List.foldl_cons]
    apply ih
    intro u i
    apply block_diff
    intro v k
    have he : (fun w => Capri.addMessage realOps (x w) (m w) v k) =
        (fun w => x w v k + gain s * (m w v).elim 0 (fun row => row k)) := by
      funext w
      cases h : m w v <;> simp [Capri.addMessage, h, addWrite, realOps]
    rw [he]
    exact (hx v k).add ((hm v k).const_mul _)

private theorem stack_diff (tokens : Fin (document : ℕ) → Capri.Token s)
    (passes : Capri.MiddlePasses) (t : Fin (document : ℕ)) (j : Channel s) :
    Differentiable ℝ (fun w : Weights s =>
      Capri.runStack realOps (block w) id passes (fun i => embeddingRow w (tokens i)) t j) := by
  let start := fun w : Weights s => block w (Capri.firstLayer s) (fun i => embeddingRow w (tokens i))
  have hstart (u i) := block_diff (Capri.firstLayer s) (fun v => embedding_diff (tokens v)) u i
  have hloop (n : ℕ) (u : Fin (document : ℕ)) (i : Channel s) :
      Differentiable ℝ (fun w => InklingLoop.passes (Capri.middleWith realOps (block w))
        id (start w) n u i) := by
    induction n generalizing u i with
    | zero => exact middle_diff _ start (fun _ _ => none) hstart (by intro; fun_prop) u i
    | succ n ih =>
      exact middle_diff _ start
        (fun w v => some (InklingLoop.passes (Capri.middleWith realOps (block w)) id (start w) n v))
        hstart (fun v k => ih v k) u i
  unfold Capri.runStack
  by_cases h : (s.layers : ℕ) = 1
  · simp only [ite_eq_left h]; exact hstart t j
  simp only [ite_eq_right h]
  by_cases hm : 2 < (s.layers : ℕ)
  · simp only [ite_eq_left hm]; exact block_diff _ (hloop _) t j
  · simp only [ite_eq_right hm]; exact block_diff _ hstart t j

/-- Every tied v1 logit is differentiable in the full weight tensor. -/
theorem forward_differentiable (passes : Capri.MiddlePasses)
    (tokens : Fin (document : ℕ) → Capri.Token s) (t : Fin (document : ℕ)) (q : Capri.Token s) :
    Differentiable ℝ (fun w : Weights s => forward passes w tokens t q) := by
  unfold forward forwardAt dot realOps
  dsimp only
  exact Differentiable.fun_sum (fun i _ => (stack_diff tokens passes t i).mul (embedding_diff q i))

private theorem zero_embedding (u : Capri.Token s) (i : Channel s) :
    embeddingRow (0 : Weights s) u i = 0 := by
  simp [embeddingRow, Capri.embedRow, rmsNorm]

private theorem zero_stack (passes : Capri.MiddlePasses) (tokens : Fin (document : ℕ) → Capri.Token s) :
    Capri.runStack realOps (block (0 : Weights s)) id passes
      (fun i => embeddingRow 0 (tokens i)) = fun _ _ => 0 := by
  let z : Fin (document : ℕ) → Row s ℝ := fun _ _ => 0
  have he : (fun i => embeddingRow (0 : Weights s) (tokens i)) = z :=
    funext (fun i => funext (zero_embedding (tokens i)))
  have hb (l : Layer s) (x : Fin (document : ℕ) → Row s ℝ) :
      block (0 : Weights s) l x = x := by
    funext t i
    simp [block, blockAt, attentionWriteAt, ffnWrite, project, realOps, rmsNorm, addWrite]
  have hf (ls : List (Layer s)) (m : Fin (document : ℕ) → Option (Row s ℝ))
      (hm : Capri.addMessage realOps z m = z) :
      ls.foldl (fun x l => block (0 : Weights s) l (Capri.addMessage realOps x m)) z = z := by
    induction ls with
    | nil => rfl
    | cons l ls ih => rw [List.foldl_cons, hb, hm, ih]
  have hlo (n : ℕ) :
      InklingLoop.passes (Capri.middleWith realOps (block (0 : Weights s))) id z n = z := by
    induction n with
    | zero => exact hf _ _ rfl
    | succ n ih =>
      rw [InklingLoop.passes, ih]
      exact hf _ _ (by funext i j; simp [z, Capri.addMessage, addWrite, realOps])
  rw [he]
  simp only [Capri.runStack, hb, hlo, ite_self, z]

/-- At the all-zero checkpoint every weight derivative of a full tied logit
is zero. Both factors of each readout product vanish. -/
theorem forward_hasFDerivAt_zero (passes : Capri.MiddlePasses)
    (tokens : Fin (document : ℕ) → Capri.Token s) (t : Fin (document : ℕ)) (q : Capri.Token s) :
    HasFDerivAt (fun w : Weights s => forward passes w tokens t q) (0 : Weights s →L[ℝ] ℝ) 0 := by
  let term (i : Channel s) (w : Weights s) :=
    Capri.runStack realOps (block w) id passes (fun j => embeddingRow w (tokens j)) t i *
      embeddingRow w q i
  have ht (i : Channel s) : HasFDerivAt (term i) (0 : Weights s →L[ℝ] ℝ) 0 := by
    have hx := (stack_diff tokens passes t i (0 : Weights s)).hasFDerivAt
    have hy := (embedding_diff q i (0 : Weights s)).hasFDerivAt
    have hp := hx.mul hy
    change HasFDerivAt (term i) _ _ at hp
    simpa only [zero_stack passes tokens, zero_embedding, zero_smul, add_zero] using hp
  change HasFDerivAt (fun w => ∑ i, term i w) _ _
  simpa only [Finset.sum_const_zero] using HasFDerivAt.fun_sum (fun i _ => ht i)

/-- The greatest possible gradient norm is unbounded even at the fixed
division width and depth, with exactly one pass through the middle stack. -/
theorem division_backward_unbounded (B : ℝ) :
    ∃ w : DivisionWeightSpace, B < ‖fderiv ℝ divisionReadout w‖ := by
  by_contra! h
  apply no_uniform_backward_bound
  refine ⟨B, fun w => ⟨_, ?_, h w⟩⟩
  have hcoord : Differentiable ℝ (WithLp.ofLp : DivisionWeightSpace → Weights divisionShape) :=
    differentiable_pi.mpr (fun i =>
      (PiLp.proj 2 (𝕜 := ℝ) (fun _ : Capri.Coordinate divisionShape => ℝ) i).differentiable)
  have hd : Differentiable ℝ divisionReadout :=
    (forward_differentiable (document := 2) 1 (fun _ => 0) 0 0).comp hcoord
  exact (hd w).hasFDerivAt

/-- Reverse mode uses the adjoint, whose operator norm has the same
unbounded supremum over division checkpoints. -/
theorem division_backward_adjoint_unbounded (B : ℝ) :
    ∃ w : DivisionWeightSpace, B < ‖ContinuousLinearMap.adjoint (fderiv ℝ divisionReadout w)‖ := by
  obtain ⟨w, hw⟩ := division_backward_unbounded B
  exact ⟨w, by rw [ContinuousLinearMap.adjoint.norm_map]; exact hw⟩

end Transformer.CapriMilli.V1
