module

public import Transformer.CapriCenti.ImageEdit.Format
public import Transformer.CapriCenti.Inference

/-!
# Historical isolated source and instruction conditioned RGB generation

The regional prefix is completed before the first target query. Each sampled
tile supplies both output pixels and the feedback used for the next tile.
After the last tile the host appends the target end marker to the context.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit

open Capri

variable {a : Alphabet}

def targetIndex (g : Geometry) (y : Fin (g.height : ℕ)) (x : Fin (g.width : ℕ)) (c : Fin 3) :
    ND.Index g.layout.future :=
  Fin.cons 0 (Fin.cons y (Fin.cons x (Fin.cons c (fun i => Fin.elim0 i))))

noncomputable def encodedPrefix (regionW localW : Weights (shape a)) (g : Geometry)
    (im : Image g) (instruction : Instruction a) : Context (shape a) 4 :=
  (sourcePrefix g im instruction).map (fun e => (e.1, readEntry g regionW localW e.2))

noncomputable def rollout (w : Weights (shape a)) (training : ND.TrainingExtents 4) (g : Geometry)
    (im : Image g) (instruction : Instruction a) : ND.Rollout (shape a) 4 g.layout.block :=
  let regionW := axialYarnWeights training.region g.layout.region (1 / 10) w
  let localW := axialYarnWeights training.block g.layout.block (1 / 10) w
  let r := drawFrom passes regionW localW (ids a) g.layout (List.finRange _) (encodedPrefix regionW localW g im instruction)
  let stop := symbol g (instruction.length + 5) (Boundary.targetEnd.token a)
  {r with context := r.context ++ [(stop.1, readEntry g regionW localW stop.2)]}

/-- The final context contains the source and text, then the re-encoded
emitted blocks in order, followed by the host-supplied target end marker. -/
theorem rollout_feedback (w : Weights (shape a)) (training : ND.TrainingExtents 4) (g : Geometry)
    (im : Image g) (instruction : Instruction a) :
    let rw := axialYarnWeights training.region g.layout.region (1 / 10) w
    let lw := axialYarnWeights training.block g.layout.block (1 / 10) w
    let r := rollout w training g im instruction
    let stop := symbol g (instruction.length + 5) (Boundary.targetEnd.token a)
    r.context = (encodedPrefix rw lw g im instruction ++
      (((List.finRange _).map g.layout.futurePoint).zip (r.generated.map (encodeBlock passes lw (ids a) g.layout.block)))) ++
      [(stop.1, readEntry g rw lw stop.2)] := by
  dsimp only [rollout]
  rw [(drawFrom_feedback ..).2]

/-- Shape-driven termination returns exactly the target tiles independently of prompt length. -/
theorem rollout_length (w : Weights (shape a)) (training : ND.TrainingExtents 4) (g : Geometry)
    (im : Image g) (instruction : Instruction a) :
    (rollout w training g im instruction).generated.length =
      (gridVolume (ND.blocksOf g.layout.future g.layout.block) : ℕ) :=
  (drawFrom_feedback ..).1.trans List.length_finRange

/-- Join the emitted tiles after an arbitrary regional prefix. -/
noncomputable def tokensFrom (rw lw : Weights (shape a)) (g : Geometry) (ctx : Context (shape a) 4) :
    ND.Tensor g.layout.future (Token (shape a)) :=
  let r := drawFrom passes rw lw (ids a) g.layout (List.finRange _) ctx
  ND.join g.layout.future g.layout.block fun p =>
    r.generated[(ND.ordinal _ p).val]'(by
      rw [(drawFrom_feedback ..).1, List.length_finRange]
      exact (ND.ordinal _ p).isLt)

noncomputable def outputToken (w : Weights (shape a)) (training : ND.TrainingExtents 4) (g : Geometry)
    (im : Image g) (instruction : Instruction a) : ND.Tensor g.layout.future (Token (shape a)) :=
  let rw := axialYarnWeights training.region g.layout.region (1 / 10) w
  let lw := axialYarnWeights training.block g.layout.block (1 / 10) w
  tokensFrom rw lw g (encodedPrefix rw lw g im instruction)

private theorem choose_rgb (scores : Token (shape a) → ℝ) : (Grid.chooseCell (ids a) scores).val < 256 := by
  classical
  let pick := fun (best b : Token (shape a)) => if scores best < scores b then b else best
  have bound (xs : List (Token (shape a))) (best : Token (shape a)) (ha : best.val < 256)
      (hx : ∀ b ∈ xs, b.val < 256) : (xs.foldl pick best).val < 256 := by
    induction xs generalizing best with
    | nil => exact ha
    | cons b xs ih =>
      apply ih
      · unfold pick
        split
        · exact hx b (by simp)
        · exact ha
      · intro b hb
        exact hx b (by simp [hb])
  apply bound _ _ (by change 0 < 256; decide)
  intro b hb
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp hb
  exact i.succ.isLt

private theorem drawn_at (rw lw : Weights (shape a)) (g : Geometry) (sites : List (BlockNumber g.layout))
    (ctx : Context (shape a) 4) (k : ℕ) (site : BlockNumber g.layout) (hk : sites[k]? = some site) :
    ∃ latent, (drawFrom passes rw lw (ids a) g.layout sites ctx).generated[k]? =
      some (drawBlock passes lw (ids a) g.layout.future g.layout.block ((ND.ordinal _).symm site) latent) := by
  induction sites generalizing ctx k with
  | nil => simp at hk
  | cons i rest ih =>
    cases k with
    | zero =>
      simp at hk
      subst site
      exact ⟨_, rfl⟩
    | succ k => exact ih _ k (by simpa using hk)

/-- Every uncropped target cell comes from the RGB palette. Special markers
and the edge padding cannot occur in the returned image. -/
theorem tokensFrom_rgb (rw lw : Weights (shape a)) (g : Geometry) (ctx : Context (shape a) 4)
    (cell : ND.Index g.layout.future) : (tokensFrom rw lw g ctx cell).val < 256 := by
  let d := g.layout.future
  let block := g.layout.block
  let p := ND.blockIndex d block cell
  let q := ND.localIndex d block cell
  let i := ND.ordinal _ p
  have hs : (List.finRange (gridVolume (ND.blocksOf d block) : ℕ))[i.val]? = some i := by
    rw [List.getElem?_eq_getElem (by simp)]
    simp
  obtain ⟨latent, hd⟩ := drawn_at rw lw g (List.finRange _) ctx i.val i hs
  let r := drawFrom passes rw lw (ids a) g.layout (List.finRange _) ctx
  have hi : i.val < r.generated.length := by
    rw [(drawFrom_feedback ..).1, List.length_finRange]; exact i.isLt
  rw [List.getElem?_eq_getElem hi, Option.some.injEq, (ND.ordinal _).symm_apply_apply] at hd
  change (r.generated[i.val] q).val < 256
  rw [hd, drawBlock_cell]
  have valid : ND.validCell d block p q := by
    intro a
    change (block a : ℕ) * ((cell a).val / (block a : ℕ)) + (cell a).val % (block a : ℕ) < _
    rw [Nat.div_add_mod]
    exact (cell a).isLt
  rw [ite_eq_left valid]
  exact choose_rgb _

theorem outputToken_rgb (w : Weights (shape a)) (training : ND.TrainingExtents 4) (g : Geometry)
    (im : Image g) (instruction : Instruction a) (cell : ND.Index g.layout.future) :
    (outputToken w training g im instruction cell).val < 256 := tokensFrom_rgb ..

/-- The public output is an H by W by 3 array of bytes. -/
noncomputable def generate (w : Weights (shape a)) (training : ND.TrainingExtents 4) (g : Geometry)
    (im : Image g) (instruction : Instruction a) : Image g := fun y x c =>
  let p := targetIndex g y x c
  ⟨(outputToken w training g im instruction p).val, outputToken_rgb w training g im instruction p⟩

end Transformer.CapriCenti.ImageEdit
