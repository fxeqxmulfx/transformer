module

public import Transformer.Capri.NDInput
public import Mathlib.Logic.Equiv.Fin.Basic

/-!
# PCM16 audio input and output

A sample is its exact 16-bit PCM word. Tokens represent its little-endian
low and high byte. The dense ND axes are frame, channel and byte, so
stereo interleaving follows ordinary raster order. The sample rate is
playback metadata. Local audio blocks use ND LeRoPE and full axial YaRN.
-/

@[expose] public section

namespace Transformer.Capri.Audio

abbrev Sample := Fin 65536
abbrev Byte := Fin 256

structure Format where
  frames : ℕ+
  channels : ℕ+
  rate : ℕ+

abbrev Samples (f : Format) (α : Type) := Fin (f.frames : ℕ) → Fin (f.channels : ℕ) → α

def Format.extent (f : Format) : AxialExtent 3 :=
  fun a => if a.val = 0 then f.frames else if a.val = 1 then f.channels else 2

theorem Format.volume (f : Format) :
    (gridVolume f.extent : ℕ) = (f.frames : ℕ) * (f.channels : ℕ) * 2 := by
  change (∏ a : Fin 3, (f.extent a : ℕ)) = _
  simp [Fin.prod_univ_three, Format.extent]

def Format.raster (f : Format) :
    (Fin (f.frames : ℕ) × Fin (f.channels : ℕ)) × Fin 2 ≃ Fin (gridVolume f.extent : ℕ) :=
  ((Equiv.prodCongr finProdFinEquiv (Equiv.refl _)).trans finProdFinEquiv).trans (finCongr f.volume.symm)

def splitSample (x : Sample) : Byte × Byte :=
  (⟨x.val % 256, by omega⟩, ⟨x.val / 256, by have := x.isLt; omega⟩)

def joinSample (lo hi : Byte) : Sample :=
  ⟨lo.val + 256 * hi.val, by have := lo.isLt; have := hi.isLt; omega⟩

/-- The little-endian codec preserves the complete PCM16 bit pattern. -/
theorem join_splitSample (x : Sample) : joinSample (splitSample x).1 (splitSample x).2 = x := by
  apply Fin.ext
  exact Nat.mod_add_div x.val 256

structure Codebook (s : Shape) where
  start : ℕ
  fits : start + 256 ≤ (s.vocab : ℕ)

variable {s : Shape}

def Codebook.token (book : Codebook s) (b : Byte) : Token s :=
  ⟨book.start + b.val, by have := book.fits; have := b.isLt; omega⟩

def Codebook.byte (book : Codebook s) (tok : Token s) : Option Byte :=
  if h : book.start ≤ tok.val ∧ tok.val < book.start + 256 then
    some ⟨tok.val - book.start, by omega⟩
  else none

theorem Codebook.byte_token (book : Codebook s) (b : Byte) :
    book.byte (book.token b) = some b := by
  have h := b.isLt
  simp [Codebook.byte, Codebook.token, h]

/-- The default audio representation is a dense frame × channel × byte
input for the same ND decoder as images and video. -/
def encode (book : Codebook s) (f : Format) (samples : Samples f Sample) : ND.Input s 3 :=
  ⟨f.extent, fun i =>
    let ((frame, channel), byte) := f.raster.symm i
    let pair := splitSample (samples frame channel)
    book.token (if byte = 0 then pair.1 else pair.2)⟩

/-- Read two audio tokens per sample. A token outside the byte vocabulary
is an explicit decoding failure at that sample. -/
def decode (book : Codebook s) (f : Format)
    (tokens : Fin (gridVolume f.extent : ℕ) → Token s) : Samples f (Option Sample) :=
  fun frame channel => do
    let lo ← book.byte (tokens (f.raster ((frame, channel), 0)))
    let hi ← book.byte (tokens (f.raster ((frame, channel), 1)))
    pure (joinSample lo hi)

/-- Raster order and the codebook both round-trip every frame and channel. -/
theorem decode_encode (book : Codebook s) (f : Format) (samples : Samples f Sample) :
    decode book f (encode book f samples).tokens = fun frame channel => some (samples frame channel) := by
  funext frame channel
  simp [decode, encode, Codebook.byte_token, join_splitSample]

def blockFrames : ℕ+ := 128

def blockFormat (f : Format) (start : ℕ) (h : start < (f.frames : ℕ))
    (capacity : ℕ+) : Format :=
  ⟨⟨min (capacity : ℕ) ((f.frames : ℕ) - start), by have := capacity.pos; omega⟩, f.channels, f.rate⟩

def encodeBlock (book : Codebook s) (f : Format) (samples : Samples f Sample)
    (start : ℕ) (capacity : ℕ+) : Option (ND.Input s 3) :=
  if h : start < (f.frames : ℕ) then
    some (encode book (blockFormat f start h capacity) fun frame channel =>
      samples ⟨start + frame.val, by
        have hframe := frame.isLt
        change frame.val < min (capacity : ℕ) ((f.frames : ℕ) - start) at hframe
        omega⟩ channel)
  else none

/-- The default local audio blocks share the channel layout. The trailing
block uses its actual number of frames. -/
def blocks (book : Codebook s) (f : Format) (samples : Samples f Sample)
    (capacity : ℕ+ := blockFrames) : List (ND.Input s 3) :=
  (List.range (((f.frames : ℕ) - 1) / (capacity : ℕ) + 1)).filterMap
    (fun i => encodeBlock book f samples (i * (capacity : ℕ)) capacity)

/-- Place local audio summaries between audio delimiters in a mixed stream. -/
noncomputable def segment (w : Weights s) (book : Codebook s) (f : Format)
    (samples : Samples f Sample) (markers : ND.MediaMarkers s) (summary : Token s)
    (training : AxialExtent 3) (capacity : ℕ+ := blockFrames)
    (passes : MiddlePasses := trainedPasses) : ND.Segment s :=
  .media markers ((blocks book f samples capacity).map
    (fun block => block.summarize w training summary passes))

/-- Select a byte by its logit in the audio codebook. The first byte wins ties. -/
noncomputable def Codebook.pickByte (book : Codebook s) (scores : Token s → ℝ) : Byte := by
  classical
  exact (List.finRange 256).foldl (fun best b =>
    if scores (book.token best) < scores (book.token b) then b else best) 0

/-- Draw PCM16 from a local audio latent. Only byte tokens are selectable;
pairing them in raster order restores the signed samples for playback. -/
noncomputable def renderBlock (w : Weights s) (book : Codebook s) (f : Format)
    (markers : ND.DrawMarkers s) (latent : Row s ℝ) (training : AxialExtent 3)
    (passes : MiddlePasses := trainedPasses) : Samples f Sample :=
  let bytes := ND.draw w training f.extent markers latent book.token book.pickByte passes
  fun frame channel =>
    joinSample (bytes (f.raster ((frame, channel), 0))) (bytes (f.raster ((frame, channel), 1)))

private def toy : Shape := ⟨300, 1, 16, 2, 16, none⟩
private def book : Codebook toy := ⟨16, by decide⟩
private def stereo : Format := ⟨2, 2, 48000⟩

example : decode book stereo (encode book stereo (fun _ c => if c = 0 then 32768 else 65535)).tokens
    1 0 = some 32768 := by decide

example : (List.ofFn (encode book stereo (fun frame channel =>
    ⟨256 * frame.val + channel.val, by
      have hf : frame.val < 2 := frame.isLt
      have hc : channel.val < 2 := channel.isLt
      omega⟩)).tokens).map
    Fin.val = [16, 16, 17, 16, 16, 17, 17, 17] := by decide

example : (blocks book ⟨129, 2, 48000⟩ (fun _ _ => 0)).map (fun b => (gridVolume b.extent : ℕ)) =
    [512, 4] := by decide

end Transformer.Capri.Audio
