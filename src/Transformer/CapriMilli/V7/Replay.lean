module

public import Transformer.CapriMilli.V7.Layer
public import Transformer.CapriMilli.V7.Scaling

/-!
# A shared middle pair with four previous-pass writes

Field Notes, *Capri-Milli v7*, “What does another pass get to see?” and
*Normalize on write, scale on read*, “Why does a loop read twice the mean?”.
See `experiments/capri_milli_v7/src/model.rs`, `build_plan` and `merge`.
The argument `extra` counts passes after the first. Inputs are token streams,
of which a given output uses only a finite prefix.
-/

@[expose] public noncomputable section

namespace Transformer.CapriMilli.V7

/-- Six writes are available after the middle pair. Only the final four,
in Out, Down, Out, Down order, form the memory of the next pass. -/
def History.memory (history : History 6) : Memory :=
  fun index => history.writes ⟨2 + index.val, by omega⟩

/-- Zero gain closes either half of the gate for arbitrary projection
directions. Source: Field Notes, “Should the gate get to see that length?”. -/
theorem Controller.mix_zero_gain (controller : Controller) (memory : Memory) (current : State)
    (closed : controller.gain = 0) : controller.mix memory current = current := by
  funext channel
  simp only [mix, closed, zero_mul, Real.tanh_zero, sub_zero, one_mul, add_zero]

example (controller : Controller) (memory : Memory) (current : State) :
    ({ controller with gain := 0 } : Controller).mix memory current = current := by
  apply Controller.mix_zero_gain
  rfl

/-- At initialization all four roles coincide with the first-pass bypass,
even with distinct queries. Source: `model.rs`, `Variant::initial`. -/
theorem mixing_close (controllers : Controllers) (previous : Option (ℕ → Memory)) :
    mixing (close controllers) previous = mixing controllers none := by
  cases previous with
  | none => rfl
  | some memory =>
    funext position role current
    exact ((close controllers) role).mix_zero_gain (memory position) current rfl

/-- The tied vocabulary is task-dependent. The released division model
has 97 rows. There are eight gates and four sets of head gains. -/
structure Model (vocabulary : ℕ) where
  table : Fin vocabulary → State
  offsets : Offsets
  first : Layer
  second : ReaderLayer
  third : ReaderLayer
  last : ReaderLayer
  secondGates : Controllers
  thirdGates : Controllers
  outputQuery : State

variable {vocabulary : ℕ}

/-- The same normalized table rows are used for both input and readout. -/
def Model.embedding (model : Model vocabulary) (token : Fin vocabulary) : State :=
  write (model.table token)

/-- Execute the first layer once, saving the embedding and two writes. -/
def Model.save (model : Model vocabulary) (tokens : ℕ → Fin vocabulary) : ℕ → History 2 :=
  let input := fun position => model.embedding (tokens position)
  let initial := fun position => (⟨input position, Fin.elim0⟩ : History 0)
  model.first.run model.offsets (fun _ _ current => current) initial input

/-- Both middle layers see the same preceding memory. The third layer's
depth reader also sees the second layer's two current writes. -/
def Model.core (model : Model vocabulary) (saved : ℕ → History 2)
    (previous : Option (ℕ → Memory)) : ℕ → History 6 :=
  let firstPair := model.second.run model.offsets (mixing model.secondGates previous) saved
  model.third.run model.offsets (mixing model.thirdGates previous) firstPair

/-- The saved prefix is reused verbatim, without appending prior histories. -/
def Model.iterate (model : Model vocabulary) (saved : ℕ → History 2) : ℕ → ℕ → History 6
  | 0 => model.core saved none
  | extra + 1 => model.core saved (some (fun token => (model.iterate saved extra token).memory))

/-- Layer four sees exactly six branch writes. Its outputs bring the
visible history to eight at every pass budget. -/
def Model.finalHistory (model : Model vocabulary) (tokens : ℕ → Fin vocabulary)
    (extra : ℕ) : ℕ → History 8 :=
  model.last.run model.offsets (fun _ _ current => current)
    (model.iterate (model.save tokens) extra)

/-- Unnormalized class scores. For lookup restrict the candidate token to
one of the five letter rows. Division uses the full vocabulary. -/
def Model.logits (model : Model vocabulary) (tokens : ℕ → Fin vocabulary)
    (extra position : ℕ) (candidate : Fin vocabulary) : ℝ :=
  let output := (model.finalHistory tokens extra position).readDepth model.outputQuery
  ∑ channel, model.embedding candidate channel * output channel

/-- With zero output query the classifier sees the original embedding
and eight scaled writes, even if all the recurrent gates are open.
Source: Field Notes, “Why does a loop read twice the mean?”. -/
theorem Model.logits_zero_query (model : Model vocabulary) (tokens : ℕ → Fin vocabulary)
    (extra position : ℕ) (candidate : Fin vocabulary) (initial : model.outputQuery = 0) :
    model.logits tokens extra position candidate =
      ∑ channel, model.embedding candidate channel *
        (model.embedding (tokens position) channel +
          1 / Real.sqrt 8 * ∑ index, (model.finalHistory tokens extra position).writes index channel) := by
  have retained : (model.finalHistory tokens extra position).embedding =
      model.embedding (tokens position) := by
    cases extra <;> rfl
  unfold logits
  rw [initial, depth_initial, retained]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply]

example (model : Model vocabulary) :
    ({ model with outputQuery := 0 } : Model vocabulary).outputQuery = 0 := rfl

/-- Set all eight scalar gains to zero, retaining both matrices of each gate. -/
def Model.closeGates (model : Model vocabulary) : Model vocabulary :=
  { model with secondGates := close model.secondGates, thirdGates := close model.thirdGates }

/-- The shared layers at zero gain ignore every possible previous pass.
Source: Field Notes, “Should the gate get to see that length?”. -/
theorem Model.core_closed (model : Model vocabulary) (saved : ℕ → History 2)
    (previous : Option (ℕ → Memory)) :
    model.closeGates.core saved previous = model.core saved none := by
  unfold core closeGates
  dsimp only
  rw [mixing_close, mixing_close]

/-- Every positive number of passes with closed gates gives exactly the
original single pass. Source: `model.rs`, `build_plan`, shared core loop. -/
theorem Model.iterate_closed (model : Model vocabulary) (saved : ℕ → History 2) (extra : ℕ) :
    model.closeGates.iterate saved extra = model.iterate saved 0 := by
  cases extra with
  | zero => exact model.core_closed saved none
  | succ extra =>
    exact model.core_closed saved
      (some (fun position => (model.closeGates.iterate saved extra position).memory))

/-- End-to-end identity through the final layer, depth query and tied
classifier for the zero-initialized gains in Norm-E, at every position.
Source: Field Notes, “What does another pass get to see?”. -/
theorem Model.logits_closed (model : Model vocabulary) (tokens : ℕ → Fin vocabulary)
    (extra : ℕ) : model.closeGates.logits tokens extra = model.logits tokens 0 := by
  have same : model.closeGates.finalHistory tokens extra = model.finalHistory tokens 0 := by
    unfold finalHistory
    rw [model.iterate_closed]
    rfl
  unfold logits
  rw [same]
  rfl

end Transformer.CapriMilli.V7
