module

public import Transformer.CapriCenti.ImageEdit.Stream
public import Transformer.CapriCenti.Division97.Protocol

/-!
# Typed tile stream for division modulo 97

Source: `capri_centi_image_recognize`, “One typed stream”. Opening an image
selects the shared 256-way RGB alphabet for the run's fixed height and width. Each global
numeric payload scores CONTENT and one residue from the same predecessor.
-/

@[expose] public section

namespace Transformer.CapriCenti.Division97

open Capri ImageEdit
open CapriMilli.V1 (embeddingRow)

abbrev StreamEvent := CapriCenti.Stream.Event 97 5

def streamTables (raw : Weights profile) : CapriCenti.Stream.Tables profile 97 5 where
  encoding := .rgbBytes
  bytes b := embedRow raw (byteId b)
  text n := embedRow raw (numberId n)
  control k := embedRow raw (kindId k)

/-- A text segment contains either the quotient alone or a, b and the quotient.
Each event, including a completed tile, advances the global index. -/
def numberEvents (numbers : List Residue) : List StreamEvent :=
  [.control 3] ++
  numbers.map (fun q => .payload 1 q) ++
  [.control 4]

def imageEvents {g : Geometry} (drawing : Image g) (cfg : Raster.Settings := {}) : List StreamEvent :=
  [.imageBegin 0] ++ (streamTiles g drawing cfg).map .tile ++
    [.control 2]

/-- The task seeds IMAGE_BEGIN at offset zero. At input closure the next event
is the first response delimiter. Both segment orders use identical tile events. -/
def equationEvents {g : Geometry} (textFirst : Bool) (source drawing : Image g)
    (numbers : List Residue) (cfg : Raster.Settings := {}) : List StreamEvent :=
  (streamTiles g source cfg).map .tile ++ [.control 2] ++
    (if textFirst then numberEvents numbers ++ imageEvents drawing cfg
     else imageEvents drawing cfg ++ numberEvents numbers)

noncomputable def scoreStream {g : Geometry} (raw : Weights profile) (textFirst : Bool)
    (source drawing : Image g) (numbers : List Residue) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) :=
  let initial : CapriCenti.Stream.Context profile :=
    CapriCenti.Stream.seedImage (embeddingRow raw (kindId 0))
  CapriCenti.Stream.run stack (effective raw) (streamTables raw) initial
    (equationEvents textFirst source drawing numbers cfg)

end Transformer.CapriCenti.Division97
