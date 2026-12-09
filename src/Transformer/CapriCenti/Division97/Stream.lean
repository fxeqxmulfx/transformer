module

public import Transformer.CapriCenti.ImageEdit.Stream
public import Transformer.CapriCenti.Division97.Protocol

/-!
# Typed tile stream for division modulo 97

Source: `598a48881:experiments/capri_centi_image_recognize/README.md`, “One typed stream”. Opening an image
selects the shared 256-way RGB alphabet for the run's fixed height and width. Each global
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

/-- The text segment opens, emits the quotient as one numeric payload, and closes. -/
def numberEvents (quotient : Residue) : List StreamEvent :=
  [.control 3, .payload 1 quotient, .control 4]

def imageEvents {g : Geometry} (drawing : Image g) (cfg : Raster.Settings := {}) : List StreamEvent :=
  [.imageBegin 0] ++ (streamTiles g drawing cfg).map .tile ++
    [.control 2]

/-- The task seeds IMAGE_BEGIN at offset zero. At input closure the next event
is the first response delimiter. Both segment orders use identical tile events. -/
def equationEvents {g : Geometry} (textFirst : Bool) (source drawing : Image g)
    (quotient : Residue) (cfg : Raster.Settings := {}) : List StreamEvent :=
  (streamTiles g source cfg).map .tile ++ [.control 2] ++
    (if textFirst then numberEvents quotient ++ imageEvents drawing cfg
     else imageEvents drawing cfg ++ numberEvents quotient)

noncomputable def scoreStream {g : Geometry} (raw : Weights profile) (textFirst : Bool)
    (source drawing : Image g) (quotient : Residue) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) :=
  let initial : CapriCenti.Stream.Context profile :=
    CapriCenti.Stream.seedImage (embeddingRow raw (kindId 0))
  CapriCenti.Stream.run stack (effective raw) (streamTables raw) initial
    (equationEvents textFirst source drawing quotient cfg)

end Transformer.CapriCenti.Division97
