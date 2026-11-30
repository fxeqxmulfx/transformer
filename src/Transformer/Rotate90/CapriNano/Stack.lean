module

public import Transformer.Rotate90.CapriNano.BlockBack
public import Transformer.Rotate90.CapriMini.StackAdjoint

/-!
# The forward and backward pass through a list of blocks

`stackK` is the recursion of `stackAdjoint`: it runs a block forward, then
the rest of the stack with its own backward pass, and last the block's
adjoint.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- What the readout leaves for the gradient of the tied table: the digits
of the normalized state and of the logit cotangent, upper bounds of the
cotangent's sizes, and a radius for each unit of those sizes. -/
structure Top where
  hidden : List ℕ
  cotangent : List ℕ
  sizes : List ℕ
  scale : ℕ

/-- Forward and backward through the blocks; `fin` maps the last state to its cotangent. -/
def stackK (p gn gj : ℕ) (fin : ℕ → List ℕ → (Top → ℕ → List ℕ → Bool) → Bool) (ls : List Layer) :
    ℕ → List ℕ → (Top → ℕ → List ℕ → List Outer → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → List ℕ → (Top → ℕ → List ℕ → List Outer → Bool) → Bool)
    (fun ρ x k => fin ρ x fun T ρu u => k T ρu u [])
    (fun l _ ih ρ x k => blockK p gn gj l ρ x fun I j ρn N I' j' ρy Y ρ' x' =>
      ih ρ' x' fun T ρu u gs => blockBackK p gn gj l I j ρn N I' j' ρy Y ρu u fun ρ'' out g =>
        k T ρ'' out (List.cons g gs)) ls

variable {I : Type*} [DecidableEq I]

/-- The kept factors, one for each layer in order, give the matrix cotangents. -/
inductive GradList (p : ℕ) : List Outer → List I → (I → Channel → Channel → ℝ) → Prop
  | nil : GradList p [] [] fun _ _ _ => 0
  | cons {g gs l ls m} {n z : Channel → ℝ} (h : OuterNear p g n z) (rest : GradList p gs ls m) :
    GradList p (g :: gs) (l :: ls) fun t i j => m t i j + if t = l then n i * z j else 0

theorem GradList.length {p : ℕ} {gs : List Outer} {ls : List I} {m : I → Channel → Channel → ℝ}
    (h : GradList p gs ls m) : gs.length = ls.length := by
  induction h with
  | nil => rfl
  | cons _ _ ih => exact congrArg Nat.succ ih

private theorem GradList.eq_zero {p : ℕ} {gs : List Outer} {ls : List I} {m : I → Channel → Channel → ℝ}
    (h : GradList p gs ls m) {t : I} (ht : t ∉ ls) : ∀ i j, m t i j = 0 := by
  induction h with
  | nil => exact fun _ _ => rfl
  | cons _ _ ih =>
    intro i j
    rw [List.mem_cons, not_or] at ht
    dsimp only
    rw [ih ht.2, ite_eq_right ht.1, add_zero]

/-- The factors of a layer. -/
theorem GradList.get {p : ℕ} {gs : List Outer} {ls : List I} {m : I → Channel → Channel → ℝ}
    (h : GradList p gs ls m) (hnd : ls.Nodup) (k : ℕ) (hk : k < ls.length) (hk' : k < gs.length) :
    ∃ n z : Channel → ℝ, OuterNear p gs[k] n z ∧ ∀ i j, m ls[k] i j = n i * z j := by
  induction h generalizing k with
  | nil => exact absurd hk (Nat.not_lt_zero k)
  | @cons g gs l ls m n z hg rest ih =>
    rw [List.nodup_cons] at hnd
    cases k with
    | zero =>
      refine ⟨n, z, hg, fun i j => ?_⟩
      change m l i j + _ = _
      rw [rest.eq_zero hnd.1, List.getElem_cons_zero, ite_eq_left rfl, zero_add]
    | succ k =>
      have hk₁ : k < ls.length := by simpa using hk
      have hk₂ : k < gs.length := by simpa using hk'
      obtain ⟨n', z', hg', hm⟩ := ih hnd.2 k hk₁ hk₂
      refine ⟨n', z', hg', fun i j => ?_⟩
      have hne : ls[k] ≠ l := fun e => hnd.1 (e ▸ List.getElem_mem hk₁)
      change m ls[k] i j + _ = _
      rw [hm, List.getElem_cons_succ, ite_eq_right hne, add_zero]

theorem stackK_spec {p gn gj : ℕ} {gain : ℝ} (hp : 32 ≤ p) (hg : GainNear p gn gj gain)
    {A : I → Channel → Channel → ℝ} {finish : (Channel → ℝ) → Channel → ℝ}
    {fin : ℕ → List ℕ → (Top → ℕ → List ℕ → Bool) → Bool} {Q : Top → (Channel → ℝ) → Prop}
    (hfin : ∀ {ρ X x} {ku : Top → ℕ → List ℕ → Bool}, Near p ρ X x → fin ρ X ku = true →
      ∃ T ρu u, Q T x ∧ Near p ρu u (finish x) ∧ ku T ρu u = true) {ls : List Layer} {layers : List I}
    (hls : List.Forall₂ (fun l t => LayerNear p l (A t)) ls layers) :
    ∀ {ρ X x} {k : Top → ℕ → List ℕ → List Outer → Bool}, Near p ρ X x → stackK p gn gj fin ls ρ X k = true →
    ∃ T ρ' out gs, Q T (Scale.stack epsilon gain (layers.map A) x) ∧
      Near p ρ' out (stackAdjoint gain A finish layers x).input ∧
      GradList p gs layers (stackAdjoint gain A finish layers x).matrices ∧ k T ρ' out gs = true := by
  induction hls with
  | nil =>
    intro ρ X x k hx h
    obtain ⟨T, ρu, u, hQ, hu, hk⟩ := hfin hx h
    exact ⟨T, ρu, u, [], hQ, hu, GradList.nil, hk⟩
  | @cons l t ls layers hl _ ih =>
    intro ρ X x k hx h
    obtain ⟨I, j, ρn, N, I', j', ρy, Y, ρ', X', hs, hs', hsign, hX', h⟩ := blockK_spec hg hl hx h
    obtain ⟨T, ρu, u, gs, hQ, hu, hgs, h⟩ := ih hX' h
    obtain ⟨ρ'', out, g, hout, hgo, hk⟩ := blockBackK_spec hp hg hl hs hs' hsign hu h
    exact ⟨T, ρ'', out, g :: gs, hQ, hout, GradList.cons hgo hgs, hk⟩

end

end Transformer.Rotate90.CapriNano
