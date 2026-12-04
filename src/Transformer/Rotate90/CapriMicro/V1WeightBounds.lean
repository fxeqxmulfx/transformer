module

public import Transformer.Rotate90.CapriMicro.V1Stack

/-!
# Weight perturbations in a Capri Micro v1 block

The real forward of the v1 division experiment uses both learned projections.
Changing Up, Down and the incoming state together introduces two direct weight
terms, in addition to the state Jacobian bounded by the residual argument.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.V1

open Scale Landscape.Neural CapriMilli.V1
open CapriMini (epsilon)

/-- A forward value and a Euclidean bound on its derivative along a weight line. -/
structure Envelope (I : Type*) [Fintype I] where
  value : Vec I
  radius : ℝ

namespace Envelope

variable {C H : Type*} [Fintype C] [Fintype H]

/-- Soundness at the base checkpoint includes existence of the actual derivative. -/
def Covers (s : Envelope C) (f : ℝ → Vec C) : Prop :=
  f 0 = s.value ∧ ∃ v, HasDerivAt f v 0 ∧ ‖v‖ ≤ s.radius

noncomputable def through (f : Vec C → Vec H) (s : Envelope C) : Envelope H :=
  ⟨f s.value, ‖fderiv ℝ f s.value‖ * s.radius⟩

theorem through_covers {s : Envelope C} {f : ℝ → Vec C} (hs : s.Covers f)
    (h : Vec C → Vec H) (hh : DifferentiableAt ℝ h (s.value)) :
    (through h s).Covers (h ∘ f) := by
  obtain ⟨hx,v,hv,hb⟩ := hs
  rw [← hx] at hh
  exact ⟨congrArg h hx, _, hh.hasFDerivAt.comp_hasDerivAt 0 hv, by
    change _ ≤ ‖fderiv ℝ h s.value‖ * s.radius
    rw [← hx]
    exact ((fderiv ℝ h (f 0)).le_opNorm v).trans
      (mul_le_mul_of_nonneg_left hb (norm_nonneg _))⟩

noncomputable def affine (s r : Envelope C) (g : ℝ) : Envelope C :=
  ⟨s.value + g • r.value, s.radius + |g| * r.radius⟩

theorem affine_covers {s r : Envelope C} {f h : ℝ → Vec C}
    (hs : s.Covers f) (hr : r.Covers h) (g : ℝ) :
    (affine s r g).Covers (fun t => f t + g • h t) := by
  obtain ⟨hx,v,hv,hb⟩ := hs
  obtain ⟨hy,u,hu,ha⟩ := hr
  refine ⟨by simp [affine,hx,hy], _, hv.add (hu.const_smul g), ?_⟩
  calc
    _ ≤ ‖v‖ + ‖g • u‖ := norm_add_le _ _
    _ ≤ _ := by rw [norm_smul, Real.norm_eq_abs]; exact add_le_add hb (mul_le_mul_of_nonneg_left ha (abs_nonneg g))

/-- The direct parameter term, even when the incoming state has zero derivative. -/
noncomputable def project (A dA : C → H → ℝ) (s : Envelope C) : Envelope H :=
  ⟨projection A s.value, ‖projection A‖ * s.radius + ‖projection dA s.value‖⟩

theorem project_covers {s : Envelope C} {f : ℝ → Vec C} (hs : s.Covers f)
    (A dA : C → H → ℝ) :
    (project A dA s).Covers
      (fun t => projection (fun i j => A i j + t * dA i j) (f t)) := by
  have eqn (t) : projection (fun i j => A i j + t * dA i j) (f t) =
      projection A (f t) + t • projection dA (f t) := by
    ext j
    simp only [projection_apply, WithLp.ofLp_toLp, PiLp.add_apply, PiLp.smul_apply,
      smul_eq_mul, dense, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring
  obtain ⟨hx,v,hv,hb⟩ := hs
  simp_rw [eqn]
  have ha := (projection A).hasFDerivAt.comp_hasDerivAt 0 hv
  have hd := (projection dA).hasFDerivAt.comp_hasDerivAt 0 hv
  have h := ha.add ((hasDerivAt_id' (0 : ℝ)).smul hd)
  refine ⟨by simp [project,hx], projection A v + projection dA (f 0), by
    simpa only [Pi.add_def, Pi.smul_apply', Function.comp_def, zero_smul,one_smul,zero_add] using h, ?_⟩
  calc
    _ ≤ ‖projection A v‖ + ‖projection dA (f 0)‖ := norm_add_le _ _
    _ ≤ _ := by rw [hx]; exact add_le_add ((projection A).le_opNorm v |>.trans
      (mul_le_mul_of_nonneg_left hb (norm_nonneg _))) le_rfl

/-- State plus two trainable matrices, transported through the two normalized sites. -/
noncomputable def layer (g : ℝ) (w dw : ProjectedLayer C H) (s : Envelope C) : Envelope C :=
  let a := through gate (project w.up dw.up s)
  let d := project w.down dw.down (through (rmsVector epsilon) a)
  affine s (through (rmsVector epsilon) d) g

def vary (w dw : ProjectedLayer C H) (t : ℝ) : ProjectedLayer C H :=
  ⟨fun i j => w.up i j + t * dw.up i j, fun j i => w.down j i + t * dw.down j i⟩

theorem layer_covers {s : Envelope C} {f : ℝ → Vec C} (hs : s.Covers f)
    (g : ℝ) (w dw : ProjectedLayer C H) :
    (layer g w dw s).Covers (fun t => vectorBlock g (vary w dw t) (f t)) := by
  have he : 0 < epsilon := by norm_num [epsilon]
  have ha := through_covers (project_covers hs w.up dw.up) gate (gate_diff _)
  have hn := through_covers ha (rmsVector epsilon) (rmsVector_hasFDerivAt he _).differentiableAt
  have hd := project_covers hn w.down dw.down
  have hw := through_covers hd (rmsVector epsilon) (rmsVector_hasFDerivAt he _).differentiableAt
  have hb := affine_covers hs hw g
  unfold layer
  convert hb using 1
  funext t
  simp only [Function.comp_apply, projection_apply, rmsVector, gate]
  rfl

example (x : Vec (Fin 16)) : (⟨x,0⟩ : Envelope (Fin 16)).Covers (fun _ => x) :=
  ⟨rfl,0,hasDerivAt_const _ _,by simp⟩

end Envelope
end Transformer.Rotate90.CapriMicro.V1
