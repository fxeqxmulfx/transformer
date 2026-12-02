module

public import Transformer.Rotate90.CapriNano.SmallUpdate

/-!
# Closed instances on a whole update

At zero weights every gradient vanishes. The first update of the zero state
with a batch of one row goes from 44 to 40 fractional bits.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW

noncomputable section

/-! ## The gradient at zero -/

private theorem rmsNorm_zero : rmsNorm epsilon (fun _ : Channel => (0 : ℝ)) = fun _ => 0 := by
  funext i
  simp [rmsNorm]

private theorem rmsTangent_zero (x : Channel → ℝ) : rmsTangent x (fun _ => 0) = fun _ => 0 := by
  funext i
  simp [rmsTangent]

private theorem block_zero (gain : ℝ) : Scale.block epsilon gain (fun _ _ : Channel => (0 : ℝ)) (fun _ => 0) = fun _ => 0 := by
  have hd (v : Channel → ℝ) : dense (fun _ _ : Channel => (0 : ℝ)) v = fun _ => 0 := by
    funext i
    simp [dense]
  funext i
  simp only [Scale.block, Scale.branch, hd, rmsNorm_zero]
  simp

private theorem stack_zero (gain : ℝ) (layers : List (Channel → Channel → ℝ)) (h : ∀ A ∈ layers, A = fun _ _ => 0) :
    Scale.stack epsilon gain layers (fun _ => 0) = fun _ => 0 := by
  induction layers with
  | nil => rfl
  | cons A layers ih =>
    have hA := h A List.mem_cons_self
    subst hA
    change Scale.stack epsilon gain layers (Scale.block epsilon gain _ fun _ => 0) = _
    rw [block_zero]
    exact ih fun A hA => h A (List.mem_cons_of_mem _ hA)

private theorem stackAdjoint_zero {I : Type*} [DecidableEq I] (gain : ℝ) (layers : List I) (x : Channel → ℝ) :
    (stackAdjoint gain (fun _ _ _ => 0) (fun _ _ => 0) layers x).input = (fun _ => 0) ∧
      ∀ t i j, (stackAdjoint gain (fun _ _ _ => 0) (fun _ _ => 0) layers x).matrices t i j = 0 := by
  induction layers generalizing x with
  | nil => exact ⟨rfl, fun _ _ _ => rfl⟩
  | cons l layers ih =>
    obtain ⟨h₁, h₂⟩ := ih (Scale.block epsilon gain (fun _ _ => 0) x)
    have e (y : Channel → ℝ) : (fun i => reluTangent (y i) 0) = fun _ => 0 := by
      funext i
      simp [reluTangent]
    simp only [stackAdjoint, blockAdjoint, h₁, h₂, mul_zero, e, rmsTangent_zero, denseAdjoint, sum_const_zero, add_zero, ite_self, implies_true,
      and_self]

theorem rowGradient_zero (a b : Token) (k : Paired.Coordinate 16 4) : rowGradient (fun _ => 0) a b k = 0 := by
  have hi : tiedInput (embedding fun _ : Paired.Coordinate 16 4 => (0 : ℝ)) a b = fun _ => 0 := by
    funext i
    change (0 : ℝ) + rotate90 (fun _ => 0) i = 0
    simp [rotate90]
  have hh : Paired.hidden (fun _ : Paired.Coordinate 16 4 => (0 : ℝ)) a b = fun _ => 0 := by
    rw [Paired.hidden, hi, stack_zero, rmsNorm_zero]
    intro A hA
    rw [List.mem_ofFn] at hA
    obtain ⟨l, rfl⟩ := hA
    rfl
  have hf (d : Token → ℝ) : (fun x : Channel → ℝ => rmsTangent x (readoutAdjoint (embedding fun _ : Paired.Coordinate 16 4 => (0 : ℝ)) d)) =
      fun _ _ => 0 := by
    funext x i
    have e : readoutAdjoint (embedding fun _ : Paired.Coordinate 16 4 => (0 : ℝ)) d = fun _ => 0 := by
      funext i
      simp [readoutAdjoint, denseAdjoint, Paired.embedding]
    rw [e, rmsTangent_zero]
  have hm : blockMatrix (fun _ : Paired.Coordinate 16 4 => (0 : ℝ)) = fun _ _ _ => 0 := rfl
  rw [rowGradient, rowAdjoint]
  simp only [hh, hf, hm]
  rcases k with ⟨q, i⟩ | ⟨l, i, j⟩
  · change 0 * _ + inputAdjoint a b q _ i = 0
    rw [(stackAdjoint_zero _ _ _).1]
    simp [inputAdjoint, rotate90]
  · exact (stackAdjoint_zero _ _ _).2 l i j

/-! ## The update -/

/-- The zero state with `p` fractional bits, and radii for rows and layers. -/
def zeroState (p rw rm rs lw lm ls : ℕ) : State :=
  ⟨⟨0, 0, 0, 0, List.replicate 97 (List.replicate 32 (2 ^ (p + 10))), List.replicate 97 rw, rw, 0,
      List.replicate 4 ⟨List.replicate 32 (List.replicate 32 (2 ^ (p + 10))), lw, 0⟩⟩,
    List.replicate 97 (List.replicate 32 (2 ^ (p + 10))), List.replicate 97 (List.replicate 32 0), List.replicate 97 rm, List.replicate 97 rs,
    List.replicate 4 (List.replicate 32 (List.replicate 32 (2 ^ (p + 10)))), List.replicate 4 (List.replicate 32 (List.replicate 32 0)),
    List.replicate 4 lm, List.replicate 4 ls⟩

/-- The zero gradient with 44 fractional bits. -/
def zeroGrad : GradData :=
  ⟨List.replicate 97 (List.replicate 32 (2 ^ 54)), List.replicate 97 0, List.replicate 4 (List.replicate 32 (List.replicate 32 (2 ^ 54))),
    List.replicate 4 0⟩

private theorem at_table (q : Token) (i : Channel) : at' (row (zeroState 44 0 0 0 0 0 0).net.table q.val) (idx i) = 2 ^ 54 ∧
    at' (row (zeroState 44 0 0 0 0 0 0).tableM q.val) (idx i) = 2 ^ 54 ∧ at' (row (zeroState 44 0 0 0 0 0 0).tableX q.val) (idx i) = 0 ∧
      at' (row zeroGrad.table q.val) (idx i) = 2 ^ 54 := by
  have h : ∀ q : Fin 97, ∀ i : Fin 32, at' (row (zeroState 44 0 0 0 0 0 0).net.table q.val) i.val = 2 ^ 54 ∧
      at' (row (zeroState 44 0 0 0 0 0 0).tableM q.val) i.val = 2 ^ 54 ∧ at' (row (zeroState 44 0 0 0 0 0 0).tableX q.val) i.val = 0 ∧
        at' (row zeroGrad.table q.val) i.val = 2 ^ 54 := by decide +kernel
  exact h q ⟨idx i, idx_lt i⟩

private theorem at_layers (l : Fin (4 : ℕ+)) (i j : Channel) :
    at' (row (layerAt (zeroState 44 0 0 0 0 0 0).net l.val).mat (idx i)) (idx j) = 2 ^ 54 ∧
    at' (row (nth [] (zeroState 44 0 0 0 0 0 0).layersM l.val) (idx i)) (idx j) = 2 ^ 54 ∧
      at' (row (nth [] (zeroState 44 0 0 0 0 0 0).layersX l.val) (idx i)) (idx j) = 0 ∧
        at' (row (nth [] zeroGrad.layers l.val) (idx i)) (idx j) = 2 ^ 54 := by
  have h : ∀ l : Fin 4, ∀ i j : Fin 32, at' (row (layerAt (zeroState 44 0 0 0 0 0 0).net l.val).mat i.val) j.val = 2 ^ 54 ∧
      at' (row (nth [] (zeroState 44 0 0 0 0 0 0).layersM l.val) i.val) j.val = 2 ^ 54 ∧
        at' (row (nth [] (zeroState 44 0 0 0 0 0 0).layersX l.val) i.val) j.val = 0 ∧
          at' (row (nth [] zeroGrad.layers l.val) i.val) j.val = 2 ^ 54 := by decide +kernel
  exact h l ⟨idx i, idx_lt i⟩ ⟨idx j, idx_lt j⟩

private theorem group_zero {ι : Type*} [Fintype ι] {W M X : ι → ℕ} (hW : ∀ i, W i = 2 ^ 54) (hM : ∀ i, M i = 2 ^ 54) (hX : ∀ i, X i = 0)
    (a b c : ℕ) : GroupNear 44 a b c W M X (fun _ => 0) (fun _ => 0) fun _ => 0 := by
  have hu := ulp_pos 44
  have hz : dec 44 (44 + 10) (2 ^ 54) = 0 := dec_bias 44 54
  refine ⟨fun _ => le_rfl, ?_, ?_, ?_⟩
  · simp only [hW, hz, sub_zero, zero_nrm]
    positivity
  · simp only [hM, hz, sub_zero, zero_nrm]
    positivity
  · simp only [hX, Real.sqrt_zero, Nat.cast_zero, zero_mul, sub_zero, zero_nrm]
    positivity

theorem zero_stateNear : StateNear 44 (zeroState 44 0 0 0 0 0 0) 0 fun _ => seededScalarState 0 :=
  ⟨fun _ => rfl, fun q => group_zero (fun i => (at_table q i).1) (fun i => (at_table q i).2.1) (fun i => (at_table q i).2.2.1) _ _ _,
    fun l => group_zero (ι := Channel × Channel) (fun k => (at_layers l k.1 k.2).1) (fun k => (at_layers l k.1 k.2).2.1)
      (fun k => (at_layers l k.1 k.2).2.2.1) _ _ _,
    by decide +kernel, by decide +kernel, (shapeK_spec (p := 44) (d := (zeroState 44 0 0 0 0 0 0).net) (by decide +kernel)).2.2⟩

theorem zero_gradNear : GradNear 44 zeroGrad (fun _ => (seededScalarState 0).parameter : Paired.Weights 16 4) [578] := by
  have hu := ulp_pos 44
  have hz : dec 44 (44 + 10) (2 ^ 54) = 0 := dec_bias 44 54
  have hg (k : Paired.Coordinate 16 4) : ([578].map fun slot : Fin 9312 => rowGradient (fun _ : Paired.Coordinate 16 4 =>
      (seededScalarState 0).parameter) (Reference.operands slot).1 (Reference.operands slot).2 k).sum = 0 := by
    rw [List.map_singleton, List.sum_singleton]
    exact rowGradient_zero _ _ k
  refine ⟨fun q => ?_, fun l => ?_⟩
  · simp only [hg]
    have e : (fun i : Channel => (0 : ℝ) - tab 44 zeroGrad.table q i) = fun _ => 0 := by
      funext i
      change (0 : ℝ) - dec 44 (44 + 10) (at' (row zeroGrad.table (idx q)) (idx i)) = 0
      rw [show idx q = q.val from rfl, (at_table q i).2.2.2, hz, sub_zero]
    rw [e, zero_nrm]
    positivity
  · simp only [hg]
    have e : (fun i j : Channel => (0 : ℝ) - matv 44 (nth [] zeroGrad.layers l.val) i j) = fun _ _ => 0 := by
      funext i j
      change (0 : ℝ) - dec 44 (44 + 10) (at' (row (nth [] zeroGrad.layers l.val) (idx i)) (idx j)) = 0
      rw [(at_layers l i j).2.2.2, hz, sub_zero]
    rw [e, frob_eq_nrm, zero_nrm]
    positivity

/-- The state after the update, with its radii. -/
def zeroNext : State := zeroState 40 smallRadius 6 6 smallRadius 32 32

theorem zero_layers : allK (layerK smallAdam smallEps [zeroGrad] (List.replicate 4 smallHint) (zeroState 44 0 0 0 0 0 0) zeroNext) 4 = true := by
  decide +kernel

example : layerK smallAdam smallEps [zeroGrad] (List.replicate 4 smallHint) (zeroState 44 0 0 0 0 0 0) zeroNext 3 = true :=
  layerK_intro (by decide +kernel) (by decide +kernel)

theorem zero_updateK : updateK smallAdam smallEps 0 [zeroGrad] (List.replicate 97 smallHint) (List.replicate 4 smallHint)
    (zeroState 44 0 0 0 0 0 0) zeroNext = true :=
  updateK_intro (by decide +kernel) (by decide +kernel) zero_layers

example : StateNear 40 zeroNext 1 (nextScalar smallAdam (fun _ => seededScalarState 0) ([[578]] : List (List (Fin 9312))).flatten) :=
  updateK_near (C := smallAdam) (E := smallEps) (t := 0) (S := zeroState 44 0 0 0 0 0 0) (S' := zeroNext) (Gs := [zeroGrad]) (ss := [[578]])
    (o := fun _ => seededScalarState 0) zero_stateNear (List.Forall₂.cons zero_gradNear List.Forall₂.nil) rfl rfl (by decide +kernel) zero_updateK

end

end Transformer.Rotate90.CapriNano
