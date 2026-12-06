module

public import Transformer.LFM3.Backbone

/-!
# d1 decision forward pass

Liquid AI, LFM3 technical report (arXiv:2612.00514), §11 and Table 23.
The release's set mask, slot readout and pointer follow the published d1
checkpoint implementation. Templates supply packed tokens and slot indices.
-/

@[expose] public section

namespace Transformer.LFM3

open scoped BigOperators

/-- The checkpoint's set mask. A state query sees the whole set; a question
query sees the state and its own question. Sliding layers keep their causal
window. Indirect paths through the shared state remain possible. -/
def decisionKeys {n : ℕ} (stateLength : ℕ) (question : Fin n → ℕ)
    (q : Fin n) : Finset (Fin n) :=
  Finset.univ.filter fun k => q.val < stateLength ∨ k.val < stateLength ∨ question q = question k

/-- §11. Two different question groups have no direct global-attention edge. -/
theorem decision_distinct_questions {n stateLength : ℕ} (question : Fin n → ℕ) (q k : Fin n)
    (hq : stateLength ≤ q.val) (hk : stateLength ≤ k.val) (hne : question q ≠ question k) :
    k ∉ decisionKeys stateLength question q := by
  simp [decisionKeys, Nat.not_lt.mpr hq, Nat.not_lt.mpr hk, hne]

example : (⟨2, by decide⟩ : Fin 3) ∉ decisionKeys 1 Fin.val ⟨1, by decide⟩ :=
  decision_distinct_questions Fin.val _ _ (by decide) (by decide) (by decide)

noncomputable section

structure TokenForms where
  primary : Token
  alternatives : List Token

structure CodeSlot (n options : ℕ) where
  position : Fin n
  codes : Fin options → TokenForms

abbrev BinarySlot (n : ℕ) := CodeSlot n 2

/-- §11. Score the best token spelling of each option and normalize over the
options. The common log-partition over the full vocabulary cancels. -/
def CodeSlot.probabilities {n options : ℕ} (slot : CodeSlot n options)
    (weights : BackboneWeights) (hidden : Feature (Fin n) Width) (temperature : ℝ) :
    Vec options :=
  let logits := weights.logits (hidden slot.position)
  let score := fun i =>
    let forms := slot.codes i
    (forms.alternatives.foldl (fun best token => max best (logits token))
      (logits forms.primary)) / temperature
  maskedSoftmax Finset.univ score

/-- Returns the first maximizer in the supplied order. -/
def firstBest {α : Type*} (score : α → ℝ) (items : List α) : Option α :=
  items.foldl (fun best item =>
    match best with
    | none => some item
    | some earlier => if score earlier < score item then some item else best) none

/-- Ordered scores and gridded estimates use the first bin whose cumulative
mass reaches the requested percentile, with a last-bin fallback. -/
def quantile {bins : ℕ} (p : Vec (bins + 1)) (level : ℝ) : Fin (bins + 1) :=
  ((List.finRange (bins + 1)).find? fun i => decide
    (level * (∑ j, p j) ≤ ∑ j ∈ Finset.univ.filter (fun j => j.val ≤ i.val), p j)).getD
    ⟨bins, by omega⟩

structure PointerSlot (n : ℕ) where
  start : Fin n
  stop : Fin n
  missing : Fin n
  valid : Finset (Fin n)
  cap : ℕ

structure PointerResult (n : ℕ) where
  span : Option (Fin n × Fin n)
  found : ℝ

/-- §11. Reuse backbone hidden states for start and end positions. The
missing sentinel contributes to the start softmax. The span maximizes the
product of the independent start and end probabilities under the length cap. -/
def PointerSlot.read {n : ℕ} (slot : PointerSlot n) (x : Feature (Fin n) Width)
    (calibrate : ℝ → ℝ) : PointerResult n :=
  let keys := insert slot.missing slot.valid
  let score := fun q k => (∑ c, x q c * x k c) / Real.sqrt Width
  let found := 1 - maskedSoftmax keys (score slot.start) slot.missing
  let calibrated := calibrate found
  let pairs := ((List.finRange n).flatMap fun i => (List.finRange n).map fun j => (i, j)).filter
    fun (i, j) => decide
      (i ∈ slot.valid ∧ j ∈ slot.valid ∧ i ≠ slot.missing ∧ j ≠ slot.missing ∧
        i.val ≤ j.val ∧ j.val - i.val < slot.cap)
  { span := if found < 1 / 2 ∨ calibrated < 1 / 2 then none else
      firstBest (fun (i, j) => score slot.start i + score slot.stop j) pairs
    found := calibrated }

end

end Transformer.LFM3
