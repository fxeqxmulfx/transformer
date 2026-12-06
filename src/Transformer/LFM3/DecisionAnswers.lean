module

public import Transformer.LFM3.Decision

/-!
# Typed d1 answers

Liquid AI, LFM3 technical report (arXiv:2612.00514), §11 and Table 23, and
the published d1 slot, box and calibration implementations.
-/

@[expose] public section

namespace Transformer.LFM3

inductive ReadKind where
  | text
  | number
  | date

/-- Box readout uses a presence slot and one distribution for each edge in
top, bottom, left, right order. -/
structure BoxSlots (n bins : ℕ) where
  present : BinarySlot n
  edge : Fin 4 → CodeSlot n (bins + 1)
  grid : Fin (bins + 1) → ℝ

structure DecisionCalibration where
  temperature : ℝ
  multiple : ℝ → ℝ
  foundRead : ReadKind → ℝ → ℝ
  estimateLevel : ℝ → ℝ
  foundBox : ℝ → ℝ
  foundBoxes : ℝ → ℝ
  boxConfidence : ℝ → ℝ
  boxesConfidence : ℝ → ℝ

inductive DecisionQuestion (n : ℕ) where
  | yesNo (slot : BinarySlot n)
  | choice (options : ℕ) (slot : CodeSlot n (options + 1))
  | multiple (options : ℕ) (slots : Fin options → BinarySlot n)
  | score (levels : ℕ) (slot : CodeSlot n (levels + 1))
  | read (kind : ReadKind) (slot : PointerSlot n)
  | estimate (bins : ℕ) (slot : CodeSlot n (bins + 1)) (grid : Fin (bins + 1) → ℝ)
  | box (bins : ℕ) (slots : BoxSlots n bins)
  | boxes (bins count : ℕ) (slots : Fin count → BoxSlots n bins)

structure Rectangle where
  top : ℝ
  bottom : ℝ
  left : ℝ
  right : ℝ

structure BoxResult where
  box : Option Rectangle
  found : ℝ
  confidence : ℝ

structure BoxListResult where
  boxes : List BoxResult
  presence : List ℝ
  countAtLeast : Bool

/-- The answer type tracks the question. A read returns a token span into the
prepared state; character offsets and number/date parsing belong to the caller. -/
def DecisionQuestion.Answer {n : ℕ} : DecisionQuestion n → Type
  | .yesNo _ => ℝ
  | .choice k _ => Option (Fin (k + 1)) × Vec (k + 1)
  | .multiple k _ => (Fin k → Bool) × Vec k
  | .score k _ => Fin (k + 1) × Vec (k + 1)
  | .read _ _ => PointerResult n
  | .estimate _ _ _ => ℝ × ℝ × ℝ
  | .box _ _ => BoxResult
  | .boxes _ _ _ => BoxListResult

noncomputable section

def orderedEdges (width a b : ℝ) : ℝ × ℝ :=
  if a < b then (a, b) else
    let half := width / 2
    let center := min (1 - half) (max half ((a + b) / 2))
    (center - half, center + half)

def rectangle (width : ℝ) (edge : Fin 4 → ℝ) : Rectangle :=
  let (top, bottom) := orderedEdges width (edge 0) (edge 1)
  let (left, right) := orderedEdges width (edge 2) (edge 3)
  ⟨top, bottom, left, right⟩

def Rectangle.iou (a b : Rectangle) : ℝ :=
  let area := fun r : Rectangle => (r.bottom - r.top) * (r.right - r.left)
  let intersection := max 0 (min a.bottom b.bottom - max a.top b.top) *
    max 0 (min a.right b.right - max a.left b.left)
  intersection / (area a + area b - intersection)

/-- Radical inverse for the deterministic Halton draws in the box readout.
The fuel bounds the number of base-b digits of the draw index. -/
def radicalInverse (base : ℕ) : ℕ → ℕ → ℝ
  | 0, _ => 0
  | fuel + 1, i => ((i % base : ℕ) + radicalInverse base fuel (i / base)) / base

def BoxSlots.read {n bins : ℕ} (slots : BoxSlots n bins)
    (w : BackboneWeights) (x : Feature (Fin n) Width) (found : ℝ)
    (calibrateConfidence : ℝ → ℝ) : BoxResult :=
  if found < 1 / 2 then ⟨none, found, 0⟩ else
    let p := fun e => (slots.edge e).probabilities w x 1
    let width := (slots.grid ⟨bins, by omega⟩ - slots.grid 0) / (max 1 bins : ℕ)
    let draw := fun level => rectangle width fun e => slots.grid (quantile (p e) (level e))
    let box := draw (fun _ => 1 / 2)
    let hits := (List.range 512).countP fun i =>
      let other := draw (fun e => radicalInverse (![2, 3, 5, 7] e) 8 (i + 1))
      decide (1 / 2 ≤ box.iou other)
    ⟨some box, found, calibrateConfidence (hits / 512)⟩

/-- The d1 code and pointer slots reuse the same hidden sequence. Typed
outputs apply the supplied monotone maps and calibrated percentile levels. -/
def DecisionQuestion.readAnswer {n : ℕ} (w : BackboneWeights) (x : Feature (Fin n) Width)
    (calibration : DecisionCalibration) (question : DecisionQuestion n) :
    question.Answer :=
  match question with
  | .yesNo slot => slot.probabilities w x calibration.temperature 0
  | .choice k slot =>
    let p := slot.probabilities w x calibration.temperature
    (firstBest p (List.finRange (k + 1)), p)
  | .multiple _ slots =>
    let p := fun i => calibration.multiple ((slots i).probabilities w x 1 0)
    (fun i => decide (1 / 2 ≤ p i), p)
  | .score _ slot =>
    let p := slot.probabilities w x calibration.temperature
    (quantile p (1 / 2), p)
  | .read kind slot => slot.read x (calibration.foundRead kind)
  | .estimate _ slot grid =>
    let p := slot.probabilities w x 1
    let atLevel := fun q => grid (quantile p (calibration.estimateLevel q))
    (atLevel (1 / 2), atLevel (1 / 10), atLevel (9 / 10))
  | .box _ slots =>
    slots.read w x (calibration.foundBox (slots.present.probabilities w x 1 0))
      calibration.boxConfidence
  | .boxes _ count slots =>
    let step := fun (previous : ℝ) (i : Fin count) =>
      min previous (calibration.foundBoxes ((slots i).present.probabilities w x 1 0))
    let presence := ((List.finRange count).scanl step 1).drop 1
    let present := ((List.finRange count).zip presence).takeWhile (fun p => decide (1 / 2 ≤ p.2))
    { boxes := present.map (fun (i, p) => (slots i).read w x p calibration.boxesConfidence)
      presence
      countAtLeast := decide (present.length = count) }

end

end Transformer.LFM3
