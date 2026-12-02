module

public import Transformer.Rotate90.CapriMini.Defs

/-!
# N-Hop Lookup with capri-mini's vocabulary

Adapt “N-Hop Lookup” in `stress_tests_for_gpt.md`. A question has a
starting symbol and one freshly shuffled permutation per hop. The
labels are the final symbols in the 97-way vocabulary. The model
interface allows a single indexed read for each use of a table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Lookup

abbrev Table := Vector Token 97
abbrev Read := ℕ → Token → Token

structure Question where
  start : Token
  tables : List Table

/-- Once all the supplied tables have been read, the memory returns the key. -/
def Question.read (question : Question) (hop : ℕ) (key : Token) : Token :=
  match question.tables[hop]? with
  | some table => table.get key
  | none => key

/-- Reference composition for labels and exact-path controls. -/
def follow (read : Read) (start : Token) : ℕ → Token
  | 0 => start
  | n + 1 => read n (follow read start n)

def Question.answer (question : Question) : Token :=
  follow question.read question.start question.tables.length

/-- Draw the start key and fresh tables from a SplitMix64 stream.
The returned question can be reused for every pass budget under test. -/
def generate (seed : UInt64) (hops : ℕ+) : Option Question := do
  let (state, start) ← Reference.drawIndex 97 (by decide) Reference.wordModulus seed.toNat
  let tables ← drawTables hops state
  return ⟨start, tables⟩
where
  drawTables : ℕ → ℕ → Option (List Table)
    | 0, _ => some []
    | n + 1, state => do
      let table ← Reference.firstShuffle 97 state
      let tail ← drawTables n table.state
      return table.order :: tail

/-- Exact final-symbol count on a fixed cohort and a chosen pass budget. -/
def correctCount (predict : Token → Read → ℕ+ → Token) (passes : ℕ+)
    (questions : List Question) : ℕ :=
  (questions.filter fun q => predict q.start q.read passes == q.answer).length

private def shift (offset : Token) : Table := Vector.ofFn (fun key => key + offset)

private def twoHops (offset : Token) : Question :=
  ⟨0, [shift 1, shift offset]⟩

/-- In the two-table case of “N-Hop Lookup”, every rule that sees just the
start and its first read misses some final symbol, even for permutations. -/
theorem one_read_insufficient (predict : Token → Token → Token) :
    ∃ q : Question, q.tables.length = 2 ∧ predict q.start (q.read 0 q.start) ≠ q.answer := by
  by_cases h : predict 0 1 = 2
  · refine ⟨twoHops 2, by decide, ?_⟩
    change predict 0 1 ≠ 3
    rw [h]
    decide
  · exact ⟨twoHops 1, by decide, h⟩

example : (twoHops 1).answer = 2 ∧ (twoHops 2).answer = 3 := by decide

example : correctCount (fun start read passes => follow read start passes)
    1 [twoHops 1, twoHops 2] = 0 := by decide

example : correctCount (fun start read passes => follow read start passes)
    2 [twoHops 1, twoHops 2] = 2 := by decide

end Transformer.Rotate90.CapriMini.Lookup
