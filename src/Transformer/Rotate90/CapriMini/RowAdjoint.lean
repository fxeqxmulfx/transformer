module

public import Transformer.Rotate90.CapriMini.StackAdjoint

/-!
# The adjoint of tied-embedding capri-mini logits

The training kernel in experiments/rotate90_analytic/src/stacks/program.rs
writes into the same table from the readout and from both operands.
The second operand uses the transpose of the fixed quarter-turn.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+}

/-- The cotangent received by a tied embedding row from the operands. -/
def inputAdjoint (a b q : Token) (u : Channel pairs → ℝ) (i : Channel pairs) : ℝ :=
  (if q = a then u i else 0) + (if q = b then -rotate90 u i else 0)

private theorem rotate90_pair (v u : Channel pairs → ℝ) :
    (∑ i, rotate90 v i * u i) = ∑ i, v i * (-rotate90 u i) := by
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro j _
  simp only [Fin.sum_univ_two, rotate90, ite_true, Fin.isValue]
  norm_num
  ring

private theorem inputAdjoint_pair (E : Token → Channel pairs → ℝ)
    (a b : Token) (u : Channel pairs → ℝ) :
    (∑ i, tiedInput E a b i * u i) = ∑ q, ∑ i, E q i * inputAdjoint a b q u i := by
  simp only [tiedInput, inputAdjoint, add_mul, mul_add, Finset.sum_add_distrib, rotate90_pair]
  have h (q a : Token) (v : Channel pairs → ℝ) :
      (∑ i, E q i * (if q = a then v i else 0)) =
        if q = a then ∑ i, E q i * v i else 0 := by
    by_cases hq : q = a <;> simp [hq]
  simp_rw [h]
  simp

/-- Reduce the output cotangent through the tied readout. -/
noncomputable def readoutAdjoint (E : Token → Channel pairs → ℝ)
    (d : Token → ℝ) : Channel pairs → ℝ :=
  denseAdjoint (fun i q => E q i) d

/-- One reverse pass for any cotangent on the 97 logits. -/
noncomputable def rowAdjoint (w : Weights pairs depth) (a b : Token) (d : Token → ℝ) :
    Weights pairs depth :=
  let E := embedding w
  let h := hidden w a b
  let r := stackAdjoint (residualGain depth) (blockMatrix w)
    (fun x => rmsTangent x (readoutAdjoint E d)) (List.ofFn id) (tiedInput E a b)
  fun
  | .inl (q, i) => h i * d q + inputAdjoint a b q r.input i
  | .inr (layer, i, j) => r.matrices layer i j

private theorem tangentStack_fst {I : Type*} (gain : ℝ)
    (A dA : I → Channel pairs → Channel pairs → ℝ) (layers : List I)
    (x dx : Channel pairs → ℝ) :
    (tangentStack gain A dA layers x dx).1 = Scale.stack epsilon gain (layers.map A) x := by
  induction layers generalizing x dx with
  | nil => rfl
  | cons t ts ih =>
      exact ih (Scale.block epsilon gain (A t) x) (blockTangent gain (A t) (dA t) x dx)

theorem rowAdjoint_pair (w dw : Weights pairs depth) (a b : Token) (d : Token → ℝ) :
    (∑ q, logitTangent w dw a b q * d q) =
      (∑ q, ∑ i, embedding dw q i * rowAdjoint w a b d (.inl (q, i))) +
        ∑ t, ∑ i, ∑ j, blockMatrix dw t i j * rowAdjoint w a b d (.inr (t, i, j)) := by
  let E := embedding w
  let dE := embedding dw
  let x := tiedInput E a b
  let dx := tiedInput dE a b
  let gain := residualGain depth
  let f := tangentStack gain (blockMatrix w) (blockMatrix dw) (List.ofFn id) x dx
  let finish := fun v => rmsTangent v (readoutAdjoint E d)
  let r := stackAdjoint gain (blockMatrix w) finish (List.ofFn id) x
  have hf : (List.ofFn fun j => (blockMatrix w j, blockMatrix dw j)).foldl
        (fun (v, dv) (A, dA) => (Scale.block epsilon gain A v, blockTangent gain A dA v dv)) (x, dx) =
      f := by
    unfold f tangentStack
    rw [← show (List.ofFn id).map (fun j => (blockMatrix w j, blockMatrix dw j)) =
      List.ofFn (fun j => (blockMatrix w j, blockMatrix dw j)) by simp,
      List.foldl_map]
  have hh : rmsNorm epsilon f.1 = hidden w a b := by
    unfold f
    rw [tangentStack_fst, List.map_ofFn]
    rfl
  have hread (v : Channel pairs → ℝ) :
      (∑ q, tiedReadout E v q * d q) = ∑ i, v i * readoutAdjoint E d i :=
    denseAdjoint_pair (fun i q => E q i) v d
  calc
    _ = (∑ i, rmsTangent f.1 f.2 i * readoutAdjoint E d i) +
        ∑ q, tiedReadout dE (hidden w a b) q * d q := by
      simp only [logitTangent, ← show gain = residualGain depth from rfl, ← show x = tiedInput E a b from rfl,
        ← show dx = tiedInput dE a b from rfl, hf, add_mul, Finset.sum_add_distrib, hh, E, dE]
      rw [hread]
    _ = (∑ i, dx i * r.input i) +
        (∑ t, ∑ i, ∑ j, blockMatrix dw t i j * r.matrices t i j) +
          ∑ q, tiedReadout dE (hidden w a b) q * d q := by
      rw [rmsTangent_selfAdjoint]
      exact congrArg (· + _) (stackAdjoint_pair gain (blockMatrix w) (blockMatrix dw)
        finish (List.ofFn id) x dx)
    _ = _ := by
      rw [show (∑ i, dx i * r.input i) = _ from inputAdjoint_pair dE a b r.input]
      have h (q : Token) :
          tiedReadout dE (hidden w a b) q * d q =
            ∑ i, dE q i * (hidden w a b i * d q) := by
        simp only [tiedReadout, Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro i _
        ring
      simp_rw [h]
      change _ = (∑ q, ∑ i, dE q i * (hidden w a b i * d q + inputAdjoint a b q r.input i)) +
        ∑ t, ∑ i, ∑ j, blockMatrix dw t i j * r.matrices t i j
      simp only [mul_add, Finset.sum_add_distrib]
      ac_rfl

end Transformer.Rotate90.CapriMini.Paired
