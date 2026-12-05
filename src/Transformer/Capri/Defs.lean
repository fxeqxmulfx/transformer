module

public import Mathlib.Data.PNat.Basic
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Tactic.DeriveFintype

/-!
# Capri dimensions, weights, and scalar operations

Source: `experiments/capri/src/engine.rs`, the projected ReLU layout
and the relative-bias position mode. Coordinates use the real
split-half rotary layout. Arithmetic in the specification is real.
-/

@[expose] public section

namespace Transformer.Capri

structure Shape where
  vocab : ℕ+
  heads : ℕ+
  bands : ℕ+
  layers : ℕ+
  context : ℕ+
  /-- The FFN inner width defaults to the residual width. -/
  ffnWidth : Option ℕ+ := none

def Shape.headWidth (s : Shape) : ℕ := 2 * (s.bands : ℕ)
def Shape.width (s : Shape) : ℕ := (s.heads : ℕ) * s.headWidth
def Shape.projectedWidth (s : Shape) : ℕ := (s.ffnWidth.map (fun h => (h : ℕ))).getD s.width

abbrev Token (s : Shape) := Fin (s.vocab : ℕ)
abbrev Head (s : Shape) := Fin (s.heads : ℕ)
abbrev Band (s : Shape) := Fin (s.bands : ℕ)
abbrev Layer (s : Shape) := Fin (s.layers : ℕ)
abbrev HeadChannel (s : Shape) := Fin 2 × Band s
abbrev Channel (s : Shape) := Head s × HeadChannel s
abbrev Inner (s : Shape) := Fin s.projectedWidth
abbrev Row (s : Shape) (A : Type) := Channel s → A
abbrev Stream (s : Shape) (A : Type) := ℕ → Row s A

/-- Inkling uses sixteen relative channels and can learn up to 1024 lags. -/
abbrev RelativeChannel := Fin 16
def Shape.extent (s : Shape) : ℕ := min (s.context : ℕ) 1024

/-- Roles zero, one and two are Q, K and V, followed by the attention output. -/
abbrev MatrixRole := Fin 4

-- The derived Fintype synthesizes a sum over all parameter groups.
set_option synthInstance.maxSize 512 in
inductive Coordinate (s : Shape)
  | embedding (token : Token s) (channel : Channel s)
  | matrix (layer : Layer s) (role : MatrixRole) (input output : Channel s)
  | ffnUp (layer : Layer s) (input : Channel s) (output : Inner s)
  | ffnDown (layer : Layer s) (input : Inner s) (output : Channel s)
  | scoreScale (layer : Layer s) (head : Head s)
  | frequency (band : Band s)
  | relativeProjection (layer : Layer s) (input : Channel s)
      (head : Head s) (channel : RelativeChannel)
  | relativeScale (layer : Layer s) (head : Head s) (channel : RelativeChannel)
  | distance (layer : Layer s) (channel : RelativeChannel) (lag : Fin s.extent)
  deriving DecidableEq, Fintype

abbrev Weights (s : Shape) (A : Type := ℝ) := Coordinate s → A

/-- Row and column coordinates, in the same order as the native axial table. -/
abbrev GridPoint := ℤ × ℤ

abbrev AxialPoint (axes : ℕ+) := Vector ℤ (axes : ℕ)

/-- Assign bands cyclically to the explicitly ordered coordinate axes. -/
def axialBandAxis {s : Shape} (axes : ℕ+) (j : Band s) : Fin (axes : ℕ) :=
  ⟨j.val % (axes : ℕ), Nat.mod_lt _ axes.pos⟩

/-- Even rotary bands follow the row. Odd bands follow the column. -/
def bandAxis {s : Shape} (j : Band s) : Fin 2 := axialBandAxis 2 j

inductive Position where
  | capri | noPe | rope | partialRope | leRoPE | inklingBias
  | leRoPE2D (points : List GridPoint)
  | leRoPEND (axes : ℕ+) (points : List (AxialPoint axes))
  deriving DecidableEq

def Position.learnsFrequency : Position → Bool
  | .capri | .leRoPE | .leRoPE2D _ | .leRoPEND _ _ => true
  | .noPe | .rope | .partialRope | .inklingBias => false

/-- LeRoPE's separate clipped, decay-free group is shared by both geometries. -/
def Position.clipsFrequency : Position → Bool
  | .leRoPE | .leRoPE2D _ | .leRoPEND _ _ => true
  | _ => false

/-- A geometry supplies angles only. Causal order is still the sequence order. -/
def Position.bandCoordinate {s : Shape} (mode : Position) (t : ℕ) (j : Band s) : ℝ :=
  match mode with
  | .leRoPE2D points =>
    let point := points[t]?.getD (0, 0)
    if (bandAxis j).val = 0 then point.1 else point.2
  | .leRoPEND axes points =>
    ((points[t]?.map (fun p => p.get (axialBandAxis axes j))).getD 0 : ℤ)
  | _ => t

/-- The specification evaluates the same expression with real values or with a
value and its directional derivative. Only nonlinear scalar operations
vary between these interpretations. -/
structure Ops (A : Type) where
  constant : ℝ → A
  mul : A → A → A
  div : A → A → A
  sqrt : A → A
  log : A → A
  exp : A → A
  sin : A → A
  cos : A → A
  relu : A → A
  capOne : A → A

noncomputable def realOps : Ops ℝ where
  constant := id
  mul := (· * ·)
  div := (· / ·)
  sqrt := Real.sqrt
  log := Real.log
  exp := Real.exp
  sin := Real.sin
  cos := Real.cos
  relu := max 0
  capOne := min 1

/-- The SSMax position factor on zero-based query row n in Field Notes “Capri-Milli v1”. -/
noncomputable def ssmaxRowLog (n : ℕ) : ℝ := Real.log ((n : ℝ) + Real.exp 1)

/-- At the first query the head gain itself multiplies the score. -/
@[simp] theorem ssmaxRowLog_zero : ssmaxRowLog 0 = 1 := by
  simp [ssmaxRowLog]

/-- The position factor strictly increases along the causal sequence. -/
theorem ssmaxRowLog_strictMono : StrictMono ssmaxRowLog := by
  intro i j hij
  unfold ssmaxRowLog
  exact Real.log_lt_log (by positivity) (by gcongr)

/-- Every query retains at least the first row's unit position factor. -/
theorem one_le_ssmaxRowLog (n : ℕ) : 1 ≤ ssmaxRowLog n := by
  simpa only [ssmaxRowLog_zero] using ssmaxRowLog_strictMono.monotone (Nat.zero_le n)

/-- Mask 92 normalizes token rows. Q/K use the binary32 epsilon separately. -/
noncomputable def rowEps : ℝ := 1 / 100000
noncomputable def qkEps : ℝ := 1 / 8388608

/-- The scale counts stored layers, including when the middle stack is replayed. -/
noncomputable def gain (s : Shape) : ℝ :=
  1 / Real.sqrt (2 * (s.layers : ℕ))

variable {A I O : Type} [AddCommMonoid A] [Fintype I]

def dot (op : Ops A) (x y : I → A) : A :=
  ∑ i, op.mul (x i) (y i)

def project (op : Ops A) (x : I → A) (matrix : I → O → A) : O → A :=
  fun j => ∑ i, op.mul (x i) (matrix i j)

noncomputable def rms (op : Ops A) (eps : ℝ) (x : I → A) : I → A :=
  let den := op.sqrt (op.div (dot op x x) (op.constant (Fintype.card I)) + op.constant eps)
  fun i => op.div (x i) den

variable {s : Shape}

/-- The two rows of a rotary pair are separated by the number of bands. -/
noncomputable def baseFrequency (s : Shape) (j : Band s) : ℝ :=
  (10000 : ℝ) ^ (-(2 * (j.val : ℝ)) / s.headWidth)

noncomputable def frequency (op : Ops A) (mode : Position)
    (w : Weights s A) (j : Band s) : A :=
  let base := op.constant (baseFrequency s j)
  match mode with
  | .capri | .leRoPE | .leRoPE2D _ | .leRoPEND _ _ =>
    op.mul base (op.exp (w (.frequency j)))
  | .rope => base
  | .partialRope => if j.val < 3 * (s.bands : ℕ) / 4 then base else 0
  | .noPe | .inklingBias => 0

end Transformer.Capri
