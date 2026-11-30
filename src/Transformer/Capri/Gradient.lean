module

public import Transformer.Capri.Forward
public import Mathlib.Algebra.BigOperators.Pi

/-!
# Masked loss and directional gradients

Sources: `experiments/capri/src/engine.rs` (loss and backward),
`engine/kernels.rs` (ReLU and RMS), and `engine/relative/kernels.rs`.
Evaluate the same forward program on real value/tangent pairs to propagate
gradients through the shared embedding table and every middle-pass use.
-/

@[expose] public section

namespace Transformer.Capri

/-- A valid finite prompt. Extending it past its end supplies no extra
observations at the scored positions by `logits_agree`. -/
structure Example (s : Shape) where
  length : ℕ+
  fits : (length : ℕ) ≤ (s.context : ℕ)
  tokens : Fin (length : ℕ) → Token s
  labels : Fin (length : ℕ) → Option (Token s)

def Example.tokenAt {s : Shape} (ex : Example s) (t : ℕ) : Token s :=
  if h : t < (ex.length : ℕ) then ex.tokens ⟨t, h⟩ else ⟨0, s.vocab.pos⟩

def Example.targets {s : Shape} (ex : Example s) : ℕ :=
  ∑ t : Fin (ex.length : ℕ), if (ex.labels t).isSome then 1 else 0

def targets {s : Shape} (batch : List (Example s)) : ℕ :=
  (batch.map Example.targets).sum

noncomputable def exampleLoss {s : Shape} {A : Type} [AddCommGroup A]
    (op : Ops A) (mode : Position) (passes : MiddlePasses) (w : Weights s A)
    (ex : Example s) : A :=
    ∑ t : Fin (ex.length : ℕ), match ex.labels t with
      | none => 0
      | some correct =>
        let z := logits op mode passes w ex.tokenAt t.val
        op.log (∑ j, op.exp (z j)) - z correct

/-- Masked exact-real cross-entropy divided by the number of targets.
The CUDA trainer accepts batches with at least one labeled token. -/
noncomputable def objective {s : Shape} {A : Type} [AddCommGroup A]
    (op : Ops A) (mode : Position) (passes : MiddlePasses) (w : Weights s A)
    (batch : List (Example s)) : A :=
  op.div (batch.foldr (fun ex acc => exampleLoss op mode passes w ex + acc) 0)
    (op.constant (targets batch))

abbrev Jet := ℝ × ℝ

/-- Real primal and tangent operations. At a ReLU kink the native
adjoint uses zero. The norm cap sends a zero tangent through its
constant branch, including at equality. -/
noncomputable def jetOps : Ops Jet where
  constant x := (x, 0)
  mul a b := (a.1 * b.1, a.2 * b.1 + a.1 * b.2)
  div a b := (a.1 / b.1, (a.2 - a.1 / b.1 * b.2) / b.1)
  sqrt a := (Real.sqrt a.1, a.2 / (2 * Real.sqrt a.1))
  log a := (Real.log a.1, a.2 / a.1)
  exp a := (Real.exp a.1, Real.exp a.1 * a.2)
  sin a := (Real.sin a.1, Real.cos a.1 * a.2)
  cos a := (Real.cos a.1, -Real.sin a.1 * a.2)
  relu a := (max 0 a.1, if 0 < a.1 then a.2 else 0)
  capOne a := (min 1 a.1, if a.1 < 1 then a.2 else 0)

namespace Jet

/-- Extract the value of a finite jet row. -/
abbrev values {I : Type} (x : I → Jet) : I → ℝ := fun i => (x i).1


@[simp] theorem constant_value (x : ℝ) :
    (jetOps.constant x).1 = realOps.constant x := rfl

@[simp] theorem mul_value (x y : Jet) :
    (jetOps.mul x y).1 = realOps.mul x.1 y.1 := rfl

@[simp] theorem div_value (x y : Jet) :
    (jetOps.div x y).1 = realOps.div x.1 y.1 := rfl

@[simp] theorem sqrt_value (x : Jet) :
    (jetOps.sqrt x).1 = realOps.sqrt x.1 := rfl

@[simp] theorem exp_value (x : Jet) :
    (jetOps.exp x).1 = realOps.exp x.1 := rfl

@[simp] theorem log_value (x : Jet) :
    (jetOps.log x).1 = realOps.log x.1 := rfl

@[simp] theorem sin_value (x : Jet) :
    (jetOps.sin x).1 = realOps.sin x.1 := rfl

@[simp] theorem cos_value (x : Jet) :
    (jetOps.cos x).1 = realOps.cos x.1 := rfl

@[simp] theorem relu_value (x : Jet) :
    (jetOps.relu x).1 = realOps.relu x.1 := rfl

@[simp] theorem cap_value (x : Jet) :
    (jetOps.capOne x).1 = realOps.capOne x.1 := rfl

attribute [local simp] Prod.fst_sum

@[simp] theorem dot_value {I : Type} [Fintype I] (x y : I → Jet) :
    (dot jetOps x y).1 = dot realOps (values x) (values y) := by
  simp [dot]

@[simp] theorem project_value {I J : Type} [Fintype I] (x : I → Jet)
    (w : I → J → Jet) (j : J) :
    (project jetOps x w j).1 = project realOps (values x) (fun i => values (w i)) j := by
  simp [project]

@[simp] theorem rms_value {I : Type} [Fintype I] (e : ℝ) (x : I → Jet) (i : I) :
    (rms jetOps e x i).1 = rms realOps e (values x) i := by
  simp [rms]

@[simp] theorem project_values {I J : Type} [Fintype I] (x : I → Jet)
    (w : I → J → Jet) :
    values (project jetOps x w) = project realOps (values x) (fun i => values (w i)) :=
  funext (project_value x w)

@[simp] theorem rms_values {I : Type} [Fintype I] (e : ℝ) (x : I → Jet) :
    values (rms jetOps e x) = rms realOps e (values x) :=
  funext (rms_value e x)

end Jet

variable {s : Shape}

/-- Directional logit derivative for the full decoder. Parameter sharing
is by coordinate, so one direction perturbs all uses of that weight. -/
noncomputable def logitTangent (mode : Position) (passes : MiddlePasses)
    (w dw : Weights s) (tokens : ℕ → Token s) (t : ℕ) (q : Token s) : ℝ :=
  (logits jetOps mode passes (fun i => (w i, dw i)) tokens t q).2

noncomputable def lossTangent (mode : Position) (passes : MiddlePasses)
    (w dw : Weights s) (batch : List (Example s)) : ℝ :=
  (objective jetOps mode passes (fun i => (w i, dw i)) batch).2

/-- Coordinate gradient formed from the analytic directional pass.
The definition specifies the training adjoint without fixing a GPU
evaluation order for the reductions. -/
noncomputable def batchGradient (mode : Position) (passes : MiddlePasses)
    (w : Weights s) (batch : List (Example s)) : Weights s :=
  fun j => lossTangent mode passes w (fun i => if i = j then 1 else 0) batch

example : jetOps.relu (0, 2) = (0, 0) := by norm_num [jetOps]

example : (jetOps.exp (0, 3)).2 = 3 := by norm_num [jetOps]

end Transformer.Capri
