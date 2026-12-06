module

public import Transformer.CapriCenti.ImageEdit.Stream
public import Transformer.CapriCenti.Division97.Protocol

/-!
# Typed tile stream for division modulo 97

Source: `capri_centi_image_recognize`, “One typed stream”. Opening an image
selects the local byte alphabet for the run's fixed height and width. Each global
numeric payload scores CONTENT and one residue from the same predecessor.
-/

@[expose] public section

namespace Transformer.CapriCenti.Division97

open Capri ImageEdit
open CapriMilli.V1 (embeddingRow)

abbrev StreamEvent := CapriCenti.Stream.Event 97 5

def streamTables (raw : Weights profile) : CapriCenti.Stream.Tables profile 97 5 where
  bytes b := embedRow raw (byteId b)
  text n := embedRow raw (numberId n)
  control k := embedRow raw (kindId k)

/-- A text segment contains either the quotient alone or a, b and the quotient.
Only global controls and numbers advance the prompt offset. -/
def numberEvents (offset : ℕ) (numbers : List Residue) : List StreamEvent :=
  [.control (promptPoint offset) 3] ++
  numbers.zipIdx.map (fun (q, i) => .payload (promptPoint (offset + 1 + i)) 1 q) ++
  [.control (promptPoint (offset + 1 + numbers.length)) 4]

def imageEvents {g : Geometry} (offset : ℕ) (drawing : Image g) : List StreamEvent :=
  [.control (promptPoint offset) 0] ++ (streamTiles g 1 drawing).map .tile ++
    [.control (promptPoint (offset + 1)) 2]

/-- The task seeds IMAGE_BEGIN at offset zero. At input closure the next event
is the first response delimiter. Both segment orders use identical tile events. -/
def equationEvents {g : Geometry} (textFirst : Bool) (source drawing : Image g)
    (numbers : List Residue) : List StreamEvent :=
  (streamTiles g 0 source).map .tile ++ [.control (promptPoint 1) 2] ++
    (if textFirst then numberEvents 2 numbers ++ imageEvents (4 + numbers.length) drawing
     else imageEvents 2 drawing ++ numberEvents 4 numbers)

noncomputable def scoreStream {g : Geometry} (raw : Weights profile) (textFirst : Bool)
    (source drawing : Image g) (numbers : List Residue) (loops : ℕ+ := 1) :=
  let initial : CapriCenti.Stream.Context profile :=
    ⟨[], (promptPoint 0, embeddingRow raw (kindId 0))⟩
  CapriCenti.Stream.run loops (effective raw) (streamTables raw) initial
    (equationEvents textFirst source drawing numbers)

end Transformer.CapriCenti.Division97
