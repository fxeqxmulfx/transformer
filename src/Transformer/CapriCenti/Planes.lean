module

public import Transformer.CapriCenti.Blocks

/-!
# Single-pass replay and historical nibble planes

The current stream uses `readPass`, `drawPass` and `pass_replay` with 256 byte values.
The two-plane definitions formalize the historical grayscale decoder in the native
experiment README at revision `ea46fa5de`, “Two passes through a grayscale tile”.
-/

@[expose] public section

namespace Transformer.CapriCenti.Planes

open Capri

inductive Phase where
  | coarse | fine
  deriving DecidableEq

abbrev Cell := AxialPoint 2 × Fin 256
abbrev Digit := AxialPoint 2 × Fin 16

/-- High four bits first, low four bits second. -/
def part (phase : Phase) (b : Fin 256) : Fin 16 :=
  match phase with
  | .coarse => ⟨b.val / 16, by have := b.isLt; omega⟩
  | .fine => ⟨b.val % 16, by omega⟩

/-- Input and output share the same sixteen rows within a phase. -/
def rowId (phase : Phase) (d : Fin 16) : Fin 256 :=
  match phase with
  | .coarse => ⟨d.val, by have := d.isLt; omega⟩
  | .fine => ⟨16 + d.val, by have := d.isLt; omega⟩

def assemble (hi lo : Fin 16) : Fin 256 :=
  ⟨16 * hi.val + lo.val, by have := hi.isLt; have := lo.isLt; omega⟩

/-- Two passes through a tile. Packing the two target digits recovers the original byte. -/
theorem assemble_parts (b : Fin 256) : assemble (part .coarse b) (part .fine b) = b := by
  apply Fin.ext
  change 16 * (b.val / 16) + b.val % 16 = b.val
  omega

/-- Two passes through a tile. The wire byte retains both sampled digits. -/
theorem parts_assemble (hi lo : Fin 16) :
    part .coarse (assemble hi lo) = hi ∧ part .fine (assemble hi lo) = lo := by
  have := lo.isLt
  constructor <;> apply Fin.ext
  · change (16 * hi.val + lo.val) / 16 = hi.val
    omega
  · change (16 * hi.val + lo.val) % 16 = lo.val
    omega

def plane (p : Phase) (cells : List Cell) : List Digit := cells.map fun c => (c.1, part p c.2)

def pack (hi lo : List Digit) : List Cell :=
  List.zipWith (fun h l => (h.1, assemble h.2 l.2)) hi lo

/-- Two passes through a tile. Packing planes on the same grid preserves their order and values. -/
theorem planes_pack (hi lo : List Digit) (aligned : hi.map Prod.fst = lo.map Prod.fst) :
    plane .coarse (pack hi lo) = hi ∧ plane .fine (pack hi lo) = lo := by
  induction hi generalizing lo with
  | nil => cases lo <;> simp_all [pack, plane]
  | cons h hs ih =>
    cases lo with
    | nil => simp at aligned
    | cons l ls =>
      simp only [List.map_cons, List.cons.injEq] at aligned
      obtain ⟨hc, lc⟩ := ih ls aligned.2
      obtain ⟨hp, hd⟩ := h
      obtain ⟨lp, ld⟩ := l
      have eq : hp = lp := aligned.1
      subst lp
      simpa [pack, plane, List.zipWith, (parts_assemble hd ld).1, (parts_assemble hd ld).2] using
        And.intro hc lc

example : plane .coarse (pack [(#v[0, 0], 10)] [(#v[0, 0], 7)]) = [(#v[0, 0], 10)] :=
  (planes_pack _ _ (by rfl)).1

variable {C : Type} {n : ℕ} (step : C → AxialPoint 2 × Fin n → C × ℝ)

/-- Teacher forcing on one pass, using the predecessor of each symbol. -/
def readPass : C → List (AxialPoint 2 × Fin n) → C × List ℝ
  | g, [] => (g, [])
  | g, c :: cs =>
    let (next, loss) := step g c
    let (last, losses) := readPass next cs
    (last, loss :: losses)

variable (choose : C → AxialPoint 2 → Fin n)

/-- A sampled symbol enters the same local state as a supplied symbol. -/
def drawPass : C → List (AxialPoint 2) → List (AxialPoint 2 × Fin n) × C × List ℝ
  | g, [] => ([], g, [])
  | g, pos :: ps =>
    let c := (pos, choose g pos)
    let (next, loss) := step g c
    let (cells, last, losses) := drawPass next ps
    (c :: cells, last, loss :: losses)

/-- Native single-pass stream. Replay reproduces the states, losses and positions of one pass. -/
theorem pass_replay (g : C) (points : List (AxialPoint 2)) :
    let out := drawPass step choose g points
    readPass step g out.1 = out.2 ∧ out.1.map Prod.fst = points := by
  induction points generalizing g with
  | nil => exact ⟨rfl, rfl⟩
  | cons pos ps ih =>
    obtain ⟨replay, grid⟩ := ih (step g (pos, choose g pos)).1
    simp [drawPass, readPass, replay, grid]

variable (phaseStep : Phase → C → Digit → C × ℝ) (pick : Phase → C → AxialPoint 2 → Fin 16)

def read (g : C) (cells : List Cell) : C × List ℝ :=
  let (coarse, a) := readPass (phaseStep .coarse) g (plane .coarse cells)
  let (fine, b) := readPass (phaseStep .fine) coarse (plane .fine cells)
  (fine, a ++ b)

def draw (g : C) (points : List (AxialPoint 2)) : List Cell × C × List ℝ :=
  let (hi, coarse, a) := drawPass (phaseStep .coarse) (pick .coarse) g points
  let (lo, fine, b) := drawPass (phaseStep .fine) (pick .fine) coarse points
  (pack hi lo, fine, a ++ b)

/-- Two passes through a tile. Teacher forcing on the assembled bytes reproduces the
entire local state used for the global summary and every high and low digit loss. -/
theorem generated_replay (g : C) (points : List (AxialPoint 2)) :
    let out := draw phaseStep pick g points
    read phaseStep g out.1 = out.2 := by
  obtain ⟨a, ah⟩ := pass_replay (phaseStep .coarse) (pick .coarse) g points
  obtain ⟨b, bh⟩ := pass_replay (phaseStep .fine) (pick .fine)
    (drawPass (phaseStep .coarse) (pick .coarse) g points).2.1 points
  obtain ⟨hi, lo⟩ := planes_pack _ _ (ah.trans bh.symm)
  simp [draw, read, hi, lo, a, b]

end Transformer.CapriCenti.Planes
