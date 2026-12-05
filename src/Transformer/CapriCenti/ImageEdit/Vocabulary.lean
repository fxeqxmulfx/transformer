module

public import Init.Data.Char.Ordinal
public import Mathlib.Data.List.Dedup
public import Transformer.CapriCenti.Blocks

/-!
# One shared lookup table with separate RGB, marker and character ranges

A formal input can use every Unicode scalar. An English training run can
construct a finite alphabet from its training instructions and save the row
order with the checkpoint. Each accepted character uses exactly one row.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit

open Capri

inductive Alphabet
  | unicode
  | inventory (characters : List Char) (unique : characters.Nodup)

/-- Assign one row per distinct scalar in first occurrence order. -/
def Alphabet.corpus (cs : List Char) : Alphabet :=
  .inventory cs.reverse.dedup.reverse (by simpa using List.nodup_dedup cs.reverse)

def Alphabet.ofTraining (instructions : List String) : Alphabet :=
  .corpus (instructions.flatMap String.toList)

def Alphabet.size : Alphabet → ℕ
  | .unicode => Char.numCodePoints
  | .inventory cs _ => cs.length

abbrev Instruction (a : Alphabet) := List (Fin a.size)

def Alphabet.lookup : (a : Alphabet) → Char → Option (Fin a.size)
  | .unicode, ch => some ch.ordinal
  | .inventory cs _, ch => cs.finIdxOf? ch

def Alphabet.decode : (a : Alphabet) → Fin a.size → Char
  | .unicode, i => Char.ofOrdinal i
  | .inventory cs _, i => cs[i]

/-- Each possible output text ID denotes a distinct Unicode scalar, including
when several training instructions contain the same character. -/
theorem Alphabet.decode_injective (a : Alphabet) : Function.Injective a.decode := by
  cases a with
  | unicode => exact Char.ofOrdinal_injective
  | inventory cs unique => exact unique.injective_get

private theorem lookup_sound (a : Alphabet) (ch : Char) (i : Fin a.size) (h : a.lookup ch = some i) :
    a.decode i = ch := by
  cases a with
  | unicode =>
    obtain rfl := Option.some.inj h
    exact Char.ofOrdinal_ordinal
  | inventory cs unique => exact (List.finIdxOf?_eq_some_iff.mp h).1

def Alphabet.encodeChars (a : Alphabet) : List Char → Option (Instruction a)
  | [] => some []
  | c :: cs =>
    match a.lookup c, a.encodeChars cs with
    | some i, some rest => some (i :: rest)
    | _, _ => none

def Alphabet.encode (a : Alphabet) (s : String) := a.encodeChars s.toList

/-- Compact and full-alphabet encodings both recover every input scalar in order. -/
theorem decode_encodeChars (a : Alphabet) (cs : List Char) (rows : Instruction a)
    (h : a.encodeChars cs = some rows) : rows.map a.decode = cs := by
  induction cs generalizing rows with
  | nil => simp [Alphabet.encodeChars] at h; subst rows; rfl
  | cons c cs ih =>
    cases hc : a.lookup c with
    | none => simp [Alphabet.encodeChars, hc] at h
    | some i =>
      cases ht : a.encodeChars cs with
      | none => simp [Alphabet.encodeChars, hc, ht] at h
      | some rest =>
        simp [Alphabet.encodeChars, hc, ht] at h
        subst rows
        simp [lookup_sound a c i hc, ih rest ht]

/-- Unrestricted Unicode has a total entry point with one row per scalar. -/
def unicodeText (s : String) : Instruction .unicode := s.toList.map Char.ordinal

example : (unicodeText "한글").map Char.ofOrdinal = ['한', '글'] ∧
    (unicodeText "日本語").map Char.ofOrdinal = ['日', '本', '語'] := by decide

example : let a := Alphabet.ofTraining ["red"]
    (a.encode "red").map (List.map Fin.val) = some [0, 1, 2] ∧ a.encode "한" = none := by decide

example : ([0, 1, 2] : List (Fin 3)).map (Alphabet.decode (.corpus ['r', 'e', 'd'])) =
    ['r', 'e', 'd'] :=
  decode_encodeChars (.corpus ['r', 'e', 'd']) ['r', 'e', 'd'] _ (by decide)

def shape (a : Alphabet) : Shape := ⟨⟨269 + a.size, by omega⟩, 8, 32, 16, 1024, some 2048⟩
def passes : MiddlePasses := 32

example (a : Alphabet) : (shape a).width = 512 ∧ (shape a).projectedWidth = 2048 := ⟨rfl, rfl⟩

abbrev Byte := Fin 256

def reserved (a : Alphabet) (k : Fin 269) : Token (shape a) :=
  ⟨k.val, by have := k.isLt; change _ < 269 + a.size; omega⟩

def rgb (a : Alphabet) (b : Byte) : Token (shape a) := reserved a (b.castLE (by decide))

def textToken (a : Alphabet) (i : Fin a.size) : Token (shape a) := Fin.natAdd 269 i

/-- The first character ID follows all RGB and marker IDs, for every active alphabet. -/
theorem reserved_ne_textToken (a : Alphabet) (k : Fin 269) (i : Fin a.size) :
    reserved a k ≠ textToken a i := by
  intro h
  have e := congrArg Fin.val h
  change k.val = 269 + i.val at e
  have := k.isLt
  omega

def ids (a : Alphabet) : Grid.Tokens (shape a) :=
  ⟨reserved a 256, reserved a 257, reserved a 258, reserved a 259, reserved a 260,
    reserved a 261, rgb a 0, ((List.finRange 255).map (fun b => rgb a b.succ))⟩

inductive Boundary | sourceStart | sourceEnd | textStart | textEnd | targetStart | targetEnd | answerEnd
  deriving DecidableEq

def Boundary.token (b : Boundary) (a : Alphabet) : Token (shape a) :=
  reserved a (match b with
    | .sourceStart => 262 | .sourceEnd => 263 | .textStart => 264
    | .textEnd => 265 | .targetStart => 266 | .targetEnd => 267 | .answerEnd => 268)

end Transformer.CapriCenti.ImageEdit
