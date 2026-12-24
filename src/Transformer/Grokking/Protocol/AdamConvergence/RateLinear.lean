module

public import Transformer.Grokking.Protocol.AdamConvergence.RatePencil
public import Transformer.Grokking.Protocol.AdamConvergence.RateWeights

/-!
# The linear part of an update of AdamW with its moments

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares); openai/grok at 3d64b1d8, `grok/training.py`,
`CustomAdamW.step`. The state of an update is the parameters, the first moments `m` and the roots
`w = √v` of the second moments. Near a rest point with the gradient `g` and the derivative `H` of
the gradient, one update without bias correction sends a small change `(dx, dm, dw)` to

* `dm' = β₁ dm + (1 - β₁) H dx`,
* `dw' = β₂ dw + (1 - β₂) sign g · H dx` where `g ≠ 0`,
* `dx' = (1 - rate · decay) dx - rate (dm' / s - g dw' / s²)` with `s = |g| + ε`

(`linearUpdate`). Where `g = 0` the root `w` does not enter `dx'`, and it has no derivative there;
`linearUpdate` has `dw' = 0` in such a coordinate.

A vector `d` with `H d = modeWeight z · d` is the first part of a mode with the factor `z`
(`linearUpdate_mode`). The directions that give modes with
a factor below `-1` or above `1` are in `RateModes`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι]

/-- The states of the linear part: parameters, first moments, and roots of the second moments. -/
abbrev MomentSpace (ι : Type*) := (ι → ℝ) × (ι → ℝ) × (ι → ℝ)

/-- **The linear part of an update of AdamW** near a point with the gradient `slope` and the
derivative `derivative` of the gradient, where coordinate `i` has the weight decay `decay i`. -/
noncomputable def linearUpdate (hyper : Hyper) (decay slope : ι → ℝ)
    (derivative : (ι → ℝ) →L[ℝ] ι → ℝ) : MomentSpace ι →L[ℝ] MomentSpace ι :=
  LinearMap.toContinuousLinearMap
    { toFun := fun change =>
        let first i := hyper.beta1 * change.2.1 i + (1 - hyper.beta1) * derivative change.1 i
        let root i := (hyper.beta2 * |slope i| * change.2.2 i +
          (1 - hyper.beta2) * slope i * derivative change.1 i) / |slope i|
        (fun i => (1 - hyper.rate * decay i) * change.1 i - hyper.rate *
          (first i / (|slope i| + hyper.eps) -
            slope i * root i / (|slope i| + hyper.eps) ^ 2), first, root)
      map_add' := fun one two => by
        refine Prod.ext (funext fun i => ?_)
          (Prod.ext (funext fun i => ?_) (funext fun i => ?_)) <;>
        · simp only [Prod.fst_add, Prod.snd_add, map_add, Pi.add_apply]
          ring
      map_smul' := fun scalar change => by
        refine Prod.ext (funext fun i => ?_)
          (Prod.ext (funext fun i => ?_) (funext fun i => ?_)) <;>
        · simp only [Prod.smul_fst, Prod.smul_snd, map_smul, Pi.smul_apply, smul_eq_mul,
            RingHom.id_apply]
          ring }

variable {hyper : Hyper} {decay slope : ι → ℝ} {derivative : (ι → ℝ) →L[ℝ] ι → ℝ}

lemma linearUpdate_first (change : MomentSpace ι) (i : ι) :
    (linearUpdate hyper decay slope derivative change).2.1 i =
      hyper.beta1 * change.2.1 i + (1 - hyper.beta1) * derivative change.1 i := rfl

lemma linearUpdate_root (change : MomentSpace ι) (i : ι) :
    (linearUpdate hyper decay slope derivative change).2.2 i =
      (hyper.beta2 * |slope i| * change.2.2 i +
        (1 - hyper.beta2) * slope i * derivative change.1 i) / |slope i| := rfl

lemma linearUpdate_params (change : MomentSpace ι) (i : ι) :
    (linearUpdate hyper decay slope derivative change).1 i =
      (1 - hyper.rate * decay i) * change.1 i - hyper.rate *
        ((linearUpdate hyper decay slope derivative change).2.1 i / (|slope i| + hyper.eps) -
          slope i * (linearUpdate hyper decay slope derivative change).2.2 i /
            (|slope i| + hyper.eps) ^ 2) := rfl

/-- **A solution of `H d = modeWeight z · d` is a mode with the factor `z`**, for `|z| ≥ 1`. -/
theorem linearUpdate_mode (steady : SteadyHyper hyper) {factor : ℝ} (outside : 1 ≤ |factor|)
    {direction : ι → ℝ} (balance : ∀ i, derivative direction i =
      modeWeight hyper (decay i) (slope i) factor * direction i) :
    ∃ mode : MomentSpace ι, mode.1 = direction ∧
      linearUpdate hyper decay slope derivative mode = factor • mode := by
  have away {beta : ℝ} (nonneg : 0 ≤ beta) (less : beta < 1) : factor - beta ≠ 0 := by
    rcases le_neg_one_or_one_le outside with flips | drifts
    · exact (by linarith : factor - beta < 0).ne
    · exact (by linarith : 0 < factor - beta).ne'
  have first_ne := away steady.beta1_pos.le steady.beta1_lt
  have second_ne := away steady.beta2_pos.le steady.beta2_lt
  refine ⟨(direction, fun i => (1 - hyper.beta1) * derivative direction i / (factor - hyper.beta1),
    fun i => (1 - hyper.beta2) * slope i * derivative direction i / (factor - hyper.beta2) /
      |slope i|), rfl, ?_⟩
  have first (i : ι) : hyper.beta1 * ((1 - hyper.beta1) * derivative direction i /
      (factor - hyper.beta1)) + (1 - hyper.beta1) * derivative direction i =
      factor * ((1 - hyper.beta1) * derivative direction i / (factor - hyper.beta1)) := by
    field_simp
    ring
  have second (i : ι) : (hyper.beta2 * |slope i| * ((1 - hyper.beta2) * slope i *
      derivative direction i / (factor - hyper.beta2) / |slope i|) +
      (1 - hyper.beta2) * slope i * derivative direction i) / |slope i| =
      factor * ((1 - hyper.beta2) * slope i * derivative direction i / (factor - hyper.beta2) /
        |slope i|) := by
    rcases eq_or_ne (slope i) 0 with zero | nonzero
    · simp [zero]
    · have size_ne : |slope i| ≠ 0 := abs_ne_zero.2 nonzero
      field_simp
      ring
  refine Prod.ext (funext fun i => ?_) (Prod.ext (funext first) (funext second))
  rw [linearUpdate_params, linearUpdate_first, linearUpdate_root, first, second]
  have gain_ne := (modeGain_pos steady (slope i) outside).ne'
  have rate_ne := steady.rate_pos.ne'
  have scale_ne := (steady.scale_pos (slope i)).ne'
  have size : slope i * (slope i / |slope i|) = |slope i| := by
    rw [mul_div_assoc', ← sq, ← sq_abs, sq, mul_self_div_self]
  have product : hyper.rate * (modeGain hyper (slope i) factor * derivative direction i) =
      (1 - hyper.rate * decay i - factor) * direction i := by
    rw [balance, modeWeight]
    field_simp
  have gather : factor * ((1 - hyper.beta1) * derivative direction i / (factor - hyper.beta1)) /
      (|slope i| + hyper.eps) - slope i * (factor * ((1 - hyper.beta2) * slope i *
        derivative direction i / (factor - hyper.beta2) / |slope i|)) /
          (|slope i| + hyper.eps) ^ 2 =
      modeGain hyper (slope i) factor * derivative direction i := by
    rw [modeGain, filterGain, filterGain]
    calc _ = factor * (1 - hyper.beta1) / (factor - hyper.beta1) / (|slope i| + hyper.eps) *
          derivative direction i - slope i * (slope i / |slope i|) *
            (factor * (1 - hyper.beta2) / (factor - hyper.beta2)) / (|slope i| + hyper.eps) ^ 2 *
              derivative direction i := by ring
      _ = _ := by
          rw [size]
          ring
  change (1 - hyper.rate * decay i) * direction i - hyper.rate * _ = factor * direction i
  rw [gather, product]
  ring

/-! The witnesses: one coordinate without decay and gradient, and the constants of the source. With
`H = 0` every direction is a mode with the factor `1`. -/

example := linearUpdate_mode (decay := 0) (slope := 0) (derivative := 0)
  (direction := (1 : Unit → ℝ)) (factor := 1) steadyHyper_source (by simp)
  (by simp [modeWeight_one steadyHyper_source])

end Transformer.Grokking.Protocol.AdamConvergence
