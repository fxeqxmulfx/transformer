module

public import Transformer.Rotate90.CapriMicro.RowRightTangent

/-!
# Linear logit derivatives on a stable native ReLU branch

Source: `review/flat_spectrum.md`, *Native derivative maps on a stable gate branch*.
If each realized gate keeps one sign near the center, the forward
logits are Fréchet differentiable. Their derivative agrees with the
existing right tangent in every weight direction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Filter Set Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Projected (embedding)
open scoped Topology

variable {pairs ffnWidth depth : ℕ+}

/-- Each realized Up preactivation stays in one closed ReLU branch in
a weight neighborhood. This includes some gates that tie at the center. -/
def StableRowGateBranches (w : Weights pairs ffnWidth depth) (a b : Token) : Prop :=
  ∀ j i, (∀ᶠ v in 𝓝 w, 0 ≤ reluPreactivation v a b j i) ∨
    (∀ᶠ v in 𝓝 w, reluPreactivation v a b j i ≤ 0)

/-- Strict realized gates keep their sign locally by continuity. -/
theorem stableRowGateBranches_of_nonzero (w : Weights pairs ffnWidth depth) (a b : Token)
    (h : ∀ j i, reluPreactivation w a b j i ≠ 0) : StableRowGateBranches w a b := by
  intro j i
  have hc := (continuous_reluPreactivation a b j i).tendsto w
  rcases lt_or_gt_of_ne (h j i) with hneg | hpos
  · exact Or.inr ((hc.eventually_lt_const hneg).mono fun _ hv => hv.le)
  · exact Or.inl ((hc.eventually_const_lt hpos).mono fun _ hv => hv.le)

private theorem differentiableAt_relu_of_branch {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {f : V → ℝ} {w : V} (hf : DifferentiableAt ℝ f w)
    (h : (∀ᶠ v in 𝓝 w, 0 ≤ f v) ∨ (∀ᶠ v in 𝓝 w, f v ≤ 0)) :
    DifferentiableAt ℝ (fun v => max 0 (f v)) w := by
  rcases h with hp | hn
  · exact hf.congr_of_eventuallyEq (hp.mono fun _ hv => max_eq_right hv)
  · exact (differentiableAt_const (0 : ℝ)).congr_of_eventuallyEq (hn.mono fun _ hv => max_eq_left hv)

private theorem differentiableAt_rmsNorm_input {V I : Type*}
    [NormedAddCommGroup V] [NormedSpace ℝ V] [Fintype I]
    {f : V → I → ℝ} {w : V} (hf : ∀ i, DifferentiableAt ℝ (fun v => f v i) w) (i : I) :
    DifferentiableAt ℝ (fun v => rmsNorm epsilon (f v) i) w := by
  let rad (v : V) := epsilon + meanSquare (f v)
  have hrad : DifferentiableAt ℝ rad w := by
    change DifferentiableAt ℝ (fun v => epsilon + (∑ j, f v j ^ 2) / Fintype.card I) w
    have hs : DifferentiableAt ℝ (fun v => ∑ j, f v j ^ 2) w :=
      DifferentiableAt.fun_sum fun j _ => (hf j).fun_pow 2
    simpa only [div_eq_mul_inv] using (differentiableAt_const epsilon).fun_add
      (hs.fun_mul (differentiableAt_const ((Fintype.card I : ℝ)⁻¹)))
  have hp : 0 < rad w := rmsNorm_radicand_pos epsilon_pos _
  change DifferentiableAt ℝ (fun v => f v i / Real.sqrt (rad v)) w
  rw [show (fun v => f v i / Real.sqrt (rad v)) = (fun v => f v i * (Real.sqrt (rad v))⁻¹) by
    funext v
    exact div_eq_mul_inv _ _]
  exact (hf i).fun_mul ((hrad.sqrt hp.ne').fun_inv (Real.sqrt_pos.mpr hp).ne')

private theorem differentiableAt_dense_input {V C H : Type*}
    [NormedAddCommGroup V] [NormedSpace ℝ V] [Fintype C]
    {A : V → C → H → ℝ} {x : V → C → ℝ} {w : V}
    (hA : ∀ i j, DifferentiableAt ℝ (fun v => A v i j) w)
    (hx : ∀ i, DifferentiableAt ℝ (fun v => x v i) w) (j : H) :
    DifferentiableAt ℝ (fun v => dense (A v) (x v) j) w :=
  DifferentiableAt.fun_sum fun i _ => (hx i).fun_mul (hA i j)

private theorem differentiableAt_normalized_row
    (w : Weights pairs ffnWidth depth) (q : Token) (i : Channel pairs) :
    DifferentiableAt ℝ (fun v => rows v q i) w :=
  differentiableAt_rmsNorm_input (f := fun v => embedding v q)
    (fun c => differentiableAt_apply (.inl (q, c)) w) i

private theorem differentiableAt_tiedInput
    (w : Weights pairs ffnWidth depth) (a b : Token) (i : Channel pairs) :
    DifferentiableAt ℝ (fun v => tiedInput (rows v) a b i) w := by
  unfold tiedInput rotate90
  split_ifs
  · exact (differentiableAt_normalized_row w a i).fun_add (differentiableAt_normalized_row w b _).neg
  · exact (differentiableAt_normalized_row w a i).fun_add (differentiableAt_normalized_row w b _)

private theorem differentiableAt_prefixInput_of_branches
    (w : Weights pairs ffnWidth depth) (a b : Token) (h : StableRowGateBranches w a b)
    (n : ℕ) (hn : n ≤ (depth : ℕ)) (i : Channel pairs) :
    DifferentiableAt ℝ (fun v => prefixInput v a b n i) w := by
  induction n generalizing i with
  | zero =>
    simpa only [prefixInput, List.take_zero, stackState, List.foldl_nil] using differentiableAt_tiedInput w a b i
  | succ n ih =>
    let j : Fin (depth : ℕ) := ⟨n, hn⟩
    let x (v : Weights pairs ffnWidth depth) := prefixInput v a b n
    let act (v : Weights pairs ffnWidth depth) (q : Inner ffnWidth) :=
      max 0 (dense (layer v j).up (x v) q)
    let normalized (v : Weights pairs ffnWidth depth) := rmsNorm epsilon (act v)
    let down (v : Weights pairs ffnWidth depth) := dense (layer v j).down (normalized v)
    have hx (c : Channel pairs) : DifferentiableAt ℝ (fun v => x v c) w := ih (by omega) c
    have hup (c : Channel pairs) (q : Inner ffnWidth) :
        DifferentiableAt ℝ (fun v : Weights pairs ffnWidth depth => (layer v j).up c q) w :=
      differentiableAt_apply (.inr (j, .inl (c, q))) w
    have hdown (q : Inner ffnWidth) (c : Channel pairs) :
        DifferentiableAt ℝ (fun v : Weights pairs ffnWidth depth => (layer v j).down q c) w :=
      differentiableAt_apply (.inr (j, .inr (q, c))) w
    have hact (q : Inner ffnWidth) : DifferentiableAt ℝ (fun v => act v q) w :=
      differentiableAt_relu_of_branch (differentiableAt_dense_input hup hx q) (h j q)
    have hnrm (q : Inner ffnWidth) : DifferentiableAt ℝ (fun v => normalized v q) w :=
      differentiableAt_rmsNorm_input hact q
    have hd (c : Channel pairs) : DifferentiableAt ℝ (fun v => down v c) w :=
      differentiableAt_dense_input hdown hnrm c
    have heq (v : Weights pairs ffnWidth depth) : prefixInput v a b (n + 1) i =
        x v i + residualGain depth * rmsNorm epsilon (down v) i := by
      change prefixInput v a b (j.val + 1) i = _
      rw [prefixInput_succ, projectedBlock_firstTwelve_eq]
    have hpacked := (hx i).fun_add
      ((differentiableAt_const (residualGain depth)).fun_mul (differentiableAt_rmsNorm_input hd i))
    rwa [show (fun v => prefixInput v a b (n + 1) i) =
      (fun v => x v i + residualGain depth * rmsNorm epsilon (down v) i) from funext heq]

/-- The native logit at a stable row is Fréchet differentiable. -/
theorem differentiableAt_logits_of_stableRowGateBranches
    (w : Weights pairs ffnWidth depth) (a b q : Token) (h : StableRowGateBranches w a b) :
    DifferentiableAt ℝ (fun v => logits v a b q) w := by
  have hprefix (v : Weights pairs ffnWidth depth) : prefixInput v a b (depth : ℕ) = hidden v a b := by
    unfold prefixInput stackState
    rw [← layers_length v, List.take_length]
    simp_rw [hidden_eq_fold, projectedBlock_firstTwelve_eq]
  have hhidden (i : Channel pairs) : DifferentiableAt ℝ (fun v => hidden v a b i) w := by
    simpa only [hprefix] using differentiableAt_prefixInput_of_branches w a b h (depth : ℕ) le_rfl i
  exact DifferentiableAt.fun_sum fun i _ =>
    (hhidden i).fun_mul (differentiableAt_normalized_row w q i)

/-- At a stable gate row the Fréchet derivative gives the exact
one-sided logit tangent on every direction. -/
theorem fderiv_logits_apply_of_stableRowGateBranches
    (w u : Weights pairs ffnWidth depth) (a b q : Token) (h : StableRowGateBranches w a b) :
    fderiv ℝ (fun v => logits v a b q) w u = logitRightTangent w u a b q := by
  let curve (t : ℝ) := w + t • u
  have h0 : curve 0 = w := by simp [curve]
  have hvec : HasDerivAt curve u 0 := by
    simpa only [curve, id_eq, one_smul] using ((hasDerivAt_id (0 : ℝ)).smul_const u).const_add w
  have hdiff : DifferentiableAt ℝ (fun v => logits v a b q) (curve 0) := by
    rw [h0]
    exact differentiableAt_logits_of_stableRowGateBranches w a b q h
  have hlogit : HasDerivWithinAt (fun t => logits (curve t) a b q)
      (fderiv ℝ (fun v => logits v a b q) w u) (Ioi 0) 0 := by
    have hd : HasDerivAt (fun t => logits (curve t) a b q)
        (fderiv ℝ (fun v => logits v a b q) (curve 0) u) 0 :=
      HasFDerivAt.comp_hasDerivAt 0 hdiff.hasFDerivAt hvec
    rw [h0] at hd
    exact hd.hasDerivWithinAt
  have hcoord (i : Coordinate pairs ffnWidth depth) :
      HasDerivWithinAt (fun t => curve t i) (u i) (Ioi 0) 0 := by
    simpa only [curve, Pi.add_apply, Pi.smul_apply, smul_eq_mul, id_eq, one_mul] using
      (((hasDerivAt_id (0 : ℝ)).mul_const (u i)).const_add (w i)).hasDerivWithinAt
  have hright := hasDerivWithinAt_logits_right hcoord a b q
  rw [h0] at hright
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  have hnot : (0 : ℝ) ∉ Ioi 0 := lt_irrefl _
  exact tendsto_nhds_unique ((hasDerivWithinAt_iff_tendsto_slope' hnot).mp hlogit)
    ((hasDerivWithinAt_iff_tendsto_slope' hnot).mp hright)

end Transformer.Rotate90.CapriMicro.CapriNorm
