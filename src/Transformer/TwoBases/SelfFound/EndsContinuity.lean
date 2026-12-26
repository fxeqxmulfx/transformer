module

public import Transformer.TwoBases.SelfFound.EndsNear

/-!
# The numbers of a network that serves several waves change continuously

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

`EndsNear` describes a network by the tables of its waves, the strengths of its readers and what
they miss. Here all of these, and the numbers that are made of them, are continuous in the weights,
at every point at which all strengths and the mean diagonal of the mean table are positive.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)

@[fun_prop]
lemma continuous_layerRead (unit : l) (pair : Pair) :
    Continuous fun weights : AllWeights k l => layerRead weights unit pair := by
  unfold layerRead reads numerators denominators writes
  fun_prop

omit [Fintype k] in
@[fun_prop]
lemma continuous_heightAt (r : waves) :
    Continuous fun weights : AllWeights k l => heightAt reader weights r := by
  unfold heightAt pull summands outs
  fun_prop

@[fun_prop]
lemma continuous_taken (r : waves) (pair : Pair) :
    Continuous fun weights : AllWeights k l => taken reader weights r pair := by
  unfold taken
  fun_prop

@[fun_prop]
lemma continuous_missed (wave : AddChar (ZMod 97) ℂ) (pair : Pair) :
    Continuous fun weights : AllWeights k l => missed reader weights wave pair := by
  classical
  unfold missed
  refine (continuous_finsetSum _ fun r _ => ?_).sub continuous_const
  split_ifs
  · exact continuous_taken reader r pair
  · exact continuous_const

lemma continuous_tableAt (r : waves) :
    Continuous fun weights : AllWeights k l => tableAt reader weights r := by
  refine continuous_matrix fun b b' => ?_
  simp only [tableAt, waveTable, Matrix.of_apply]
  fun_prop

omit [Fintype k] in
lemma continuous_strengthAt (r : waves) :
    Continuous fun weights : AllWeights k l => strengthAt reader weights r := by
  have size_reads : Continuous fun weights : AllWeights k l =>
      size (reads weights (reader r)) := by
    unfold size reads
    fun_prop
  unfold strengthAt
  exact ((continuous_heightAt reader r).norm.mul size_reads).rpow_const
    fun _ => Or.inr (by norm_num)

variable {reader} {point : AllWeights k l}

omit [Fintype k] in
lemma continuousAt_inverse (strengths : ∀ r, 0 < strengthAt reader point r) (r : waves) :
    ContinuousAt (fun weights : AllWeights k l => (strengthAt reader weights r ^ 3)⁻¹) point :=
  ((continuous_strengthAt reader r).continuousAt.pow 3).inv₀ (pow_pos (strengths r) 3).ne'

omit [Fintype k] in
lemma continuousAt_thinness (strengths : ∀ r, 0 < strengthAt reader point r) :
    ContinuousAt (fun weights : AllWeights k l => thinness (strengthAt reader weights)) point :=
  tendsto_finsetSum _ fun r _ => continuousAt_inverse strengths r

variable [Nonempty waves]

omit [Fintype k] in
lemma continuousAt_evenShare (strengths : ∀ r, 0 < strengthAt reader point r) (r : waves) :
    ContinuousAt (fun weights : AllWeights k l => evenShare (strengthAt reader weights) r) point :=
  (continuousAt_const.div (continuousAt_thinness strengths) (thinness_pos strengths).ne').mul
    (continuousAt_inverse strengths r)

omit [Fintype k] in
lemma continuousAt_meanStrength (strengths : ∀ r, 0 < strengthAt reader point r) :
    ContinuousAt (fun weights : AllWeights k l => meanStrength (strengthAt reader weights))
      point :=
  (continuousAt_const.div (continuousAt_thinness strengths)
    (thinness_pos strengths).ne').rpow_const
      (Or.inl (div_pos card_waves_pos (thinness_pos strengths)).ne')

lemma continuousAt_meanTable (strengths : ∀ r, 0 < strengthAt reader point r) :
    ContinuousAt (fun weights : AllWeights k l =>
      meanTable (tableAt reader weights) (strengthAt reader weights)) point := by
  refine ((Complex.continuous_ofReal.continuousAt.comp (continuousAt_thinness strengths)).inv₀
    (Complex.ofReal_ne_zero.mpr (thinness_pos strengths).ne')).smul
      (tendsto_finsetSum _ fun r _ => ?_)
  exact (Complex.continuous_ofReal.continuousAt.comp (continuousAt_inverse strengths r)).smul
    (continuous_tableAt reader r).continuousAt

omit [Fintype k] [Nonempty waves] in
lemma continuousAt_frobeniusSq {near : AllWeights k l → Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ}
    (h : ContinuousAt near point) :
    ContinuousAt (fun weights => frobeniusSq (near weights)) point := by
  unfold frobeniusSq
  exact tendsto_finsetSum _ fun i _ => tendsto_finsetSum _ fun j _ =>
    (((continuous_id.matrix_elem i j).tendsto _).comp h).norm.pow 2

lemma continuousAt_meanDiagonal (strengths : ∀ r, 0 < strengthAt reader point r) :
    ContinuousAt (fun weights : AllWeights k l =>
      meanDiagonal (meanTable (tableAt reader weights) (strengthAt reader weights))) point := by
  have h : Continuous fun matrix : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ => meanDiagonal matrix := by
    unfold meanDiagonal
    exact (Complex.continuous_re.comp continuous_id.matrix_trace).div_const _
  exact h.continuousAt.comp (continuousAt_meanTable strengths)

lemma continuousAt_unevenness (strengths : ∀ r, 0 < strengthAt reader point r)
    (diagonal_pos : 0 < meanDiagonal
      (meanTable (tableAt reader point) (strengthAt reader point))) :
    ContinuousAt (fun weights : AllWeights k l => frobeniusSq (unevenness
      (meanTable (tableAt reader weights) (strengthAt reader weights)))) point := by
  have scale : ContinuousAt (fun weights : AllWeights k l => (((meanDiagonal
      (meanTable (tableAt reader weights) (strengthAt reader weights)) : ℝ) : ℂ))⁻¹) point :=
    (Complex.continuous_ofReal.continuousAt.comp (continuousAt_meanDiagonal strengths)).inv₀
      (Complex.ofReal_ne_zero.mpr diagonal_pos.ne')
  have rest : ContinuousAt (fun weights : AllWeights k l => unevenness
      (meanTable (tableAt reader weights) (strengthAt reader weights))) point :=
    (scale.smul (continuousAt_meanTable strengths)).sub
      (continuousAt_const (y := (1 : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ)))
  exact continuousAt_frobeniusSq rest

lemma continuousAt_one_sub_meanTable (strengths : ∀ r, 0 < strengthAt reader point r) :
    ContinuousAt (fun weights : AllWeights k l => frobeniusSq
      (1 - meanTable (tableAt reader weights) (strengthAt reader weights))) point :=
  continuousAt_frobeniusSq ((continuousAt_const
    (y := (1 : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ))).sub (continuousAt_meanTable strengths))

end Transformer.TwoBases.SelfFound
