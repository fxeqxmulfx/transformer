module

public import Transformer.Capri.Gradient

/-!
# Value projection of Capri's directional evaluator

The directional pass uses the exact same attention, mask 92 and replay
expression as inference. Its value component agrees with real evaluation
even at points where ReLU or clipping selects a one-sided adjoint.
-/

@[expose] public section

namespace Transformer.Capri

open Jet

variable {s : Shape}

attribute [local simp] Prod.fst_sum

@[local simp] private theorem frequency_value (mode : Position) (w : Weights s Jet) (j : Band s) :
    (frequency jetOps mode w j).1 = frequency realOps mode (values w) j := by
  cases mode <;> simp [frequency]
  split <;> simp_all

@[local simp] private theorem positioned_value (mode : Position) (w : Weights s Jet) (t : ℕ)
    (x : HeadChannel s → Jet) (j : HeadChannel s) :
    (positionedHead jetOps mode w t x j).1 =
      positionedHead realOps mode (values w) t (values x) j := by
  obtain ⟨side, band⟩ := j
  cases mode <;> simp only [positionedHead]
  all_goals first | exact rms_value _ _ _ | split <;> simp

@[local simp] private theorem positioned_values (mode : Position) (w : Weights s Jet) (t : ℕ)
    (x : HeadChannel s → Jet) :
    values (positionedHead jetOps mode w t x) =
      positionedHead realOps mode (values w) t (values x) :=
  funext (positioned_value mode w t x)

@[local simp] private theorem relative_value (w : Weights s Jet) (l : Layer s) (x : Row s Jet)
    (h : Head s) (j : RelativeChannel) :
    (relativeQuery jetOps w l x h j).1 = relativeQuery realOps (values w) l (values x) h j := by
  unfold relativeQuery dot
  simp [values]

@[local simp] private theorem relative_values (w : Weights s Jet) (l : Layer s)
    (x : Row s Jet) (h : Head s) :
    values (relativeQuery jetOps w l x h) = relativeQuery realOps (values w) l (values x) h :=
  funext (relative_value w l x h)

@[local simp] private theorem distance_value (w : Weights s Jet) (l : Layer s)
    (x : RelativeChannel → Jet) (lag : ℕ) :
    (distanceBias jetOps w l x lag).1 = distanceBias realOps (values w) l (values x) lag := by
  unfold distanceBias
  split <;> simp

@[local simp] private theorem score_value (mode : Position) (w : Weights s Jet) (l : Layer s)
    (h : Head s) (t : ℕ) (x : Row s Jet) (v : Fin (t + 1) → Row s Jet) (u : Fin (t + 1)) :
    (headScores jetOps mode w l h t x v u).1 =
      headScores realOps mode (values w) l h t (values x) (fun k => values (v k)) u := by
  unfold headScores
  split <;> simp

@[local simp] private theorem attention_value (mode : Position) (w : Weights s Jet) (l : Layer s)
    (t : ℕ) (x : Row s Jet) (v : Fin (t + 1) → Row s Jet) (j : Channel s) :
    (attention jetOps mode w l t x v j).1 =
      attention realOps mode (values w) l t (values x) (fun k => values (v k)) j := by
  simp only [attention, project_value, values]
  congr 1
  funext i
  obtain ⟨h, k⟩ := i
  simp

@[local simp] private theorem attention_values (mode : Position) (w : Weights s Jet)
    (l : Layer s) (t : ℕ) (x : Row s Jet) (v : Fin (t + 1) → Row s Jet) :
    values (attention jetOps mode w l t x v) =
      attention realOps mode (values w) l t (values x) (fun k => values (v k)) :=
  funext (attention_value mode w l t x v)

@[local simp] private theorem addWrite_value (γ : ℝ) (x y : Row s Jet) (j : Channel s) :
    (addWrite jetOps γ x y j).1 = addWrite realOps γ (values x) (values y) j := by
  simp [addWrite]

@[local simp] private theorem addWrite_values (γ : ℝ) (x y : Row s Jet) :
    values (addWrite jetOps γ x y) = addWrite realOps γ (values x) (values y) :=
  funext (addWrite_value γ x y)

@[local simp] private theorem ffnWrite_value (w : Weights s Jet) (l : Layer s)
    (n : Row s Jet) (i : Channel s) :
    (ffnWrite jetOps w l n i).1 = ffnWrite realOps (values w) l (values n) i := by
  simp only [ffnWrite, project_value]
  congr 1
  funext j
  change (jetOps.relu _).1 = _
  simp

private theorem block_value (mode : Position) (w : Weights s Jet) (l : Layer s)
    (x : Stream s Jet) :
    (fun t => values (block jetOps mode w l x t)) =
      block realOps mode (values w) l (fun t => values (x t)) := by
  funext t j
  unfold block blockRow
  rw [show values (addWrite jetOps (gain s) _ _) j = _ from addWrite_value _ _ _ _]
  congr 1
  · simp
  · funext i
    change (ffnWrite jetOps _ _ _ i).1 = _
    simp

private theorem message_value (x : Stream s Jet) (m : ℕ → Option (Row s Jet)) :
    (fun t => values (addMessage jetOps x m t)) =
      addMessage realOps (fun t => values (x t)) (fun t => (m t).map values) := by
  funext t j
  cases h : m t <;> simp [h, addMessage, addWrite, jetOps, realOps, values]

private theorem middle_value (mode : Position) (w : Weights s Jet) (pre : Stream s Jet)
    (m : ℕ → Option (Row s Jet)) :
    (fun t => values (middle jetOps mode w pre m t)) =
      middle realOps mode (values w) (fun t => values (pre t)) (fun t => (m t).map values) := by
  unfold middle middleWith
  generalize middleLayers s = layers
  induction layers generalizing pre with
  | nil => rfl
  | cons l layers ih =>
    simp only [List.foldl_cons]
    rw [ih, block_value, message_value]

private theorem replay_value (mode : Position) (w : Weights s Jet) (pre : Stream s Jet)
    (n : ℕ) :
    (fun t => values (InklingLoop.passes (middle jetOps mode w) (readMessage jetOps) pre n t)) =
      InklingLoop.passes (middle realOps mode (values w)) (readMessage realOps)
        (fun t => values (pre t)) n := by
  induction n with
  | zero => simp only [InklingLoop.passes, middle_value, Option.map_none]
  | succ n ih =>
    simp only [InklingLoop.passes, middle_value, Option.map_some]
    congr 1
    funext t
    congr 1
    have same := congrFun ih t
    funext j
    simp only [readMessage, values, rms_value]
    rw [← same]

private theorem hiddenRows_value (mode : Position) (p : MiddlePasses) (w : Weights s Jet)
    (x : Stream s Jet) :
    (fun t => values (hiddenRows jetOps mode p w x t)) =
      hiddenRows realOps mode p (values w) (fun t => values (x t)) := by
  unfold hiddenRows runStack
  split
  · exact block_value _ _ _ _
  · simp only [block_value]
    congr 1
    split
    · have replay := replay_value mode w (block jetOps mode w (firstLayer s) x) ((p : ℕ) - 1)
      unfold middle at replay
      rw [replay, block_value]
    · exact block_value _ _ _ _

/-- The primal component of an exported latent equals the real forward row. -/
theorem summaryRow_value (mode : Position) (p : MiddlePasses) (w : Weights s Jet)
    (x : Stream s Jet) (t : ℕ) :
    values (summaryRow jetOps mode p w x t) =
      summaryRow realOps mode p (values w) (fun i => values (x i)) t := by
  simp only [summaryRow, rms_values]
  rw [congrFun (hiddenRows_value mode p w x) t]

/-- The row-input directional decoder preserves the exact real readout. -/
theorem logitsRows_value (mode : Position) (p : MiddlePasses) (w : Weights s Jet)
    (x : Stream s Jet) (t : ℕ) (q : Token s) :
    (logitsRows jetOps mode p w x t q).1 =
      logitsRows realOps mode p (values w) (fun i => values (x i)) t q := by
  simp only [logitsRows, dot_value, summaryRow_value]
  rfl

/-- The forward value returned by the directional evaluator equals
the real decoder, with all rotary modes and pass budgets included. -/
theorem logits_value (mode : Position) (p : MiddlePasses) (w : Weights s Jet)
    (x : ℕ → Token s) (t : ℕ) (q : Token s) :
    (logits jetOps mode p w x t q).1 = logits realOps mode p (fun i => (w i).1) x t q :=
  logitsRows_value mode p w (fun i => embedRow w (x i)) t q

private theorem exampleLoss_value (mode : Position) (p : MiddlePasses)
    (w : Weights s Jet) (ex : Example s) :
    (exampleLoss jetOps mode p w ex).1 = exampleLoss realOps mode p (values w) ex := by
  simp only [exampleLoss, Prod.fst_sum]
  apply Finset.sum_congr rfl
  intro t _
  cases ex.labels t <;> simp [logits_value]

/-- In the masked batch objective the tangent program preserves the
exact real loss, including the averaging over supervised tokens. -/
theorem objective_value (mode : Position) (p : MiddlePasses)
    (w : Weights s Jet) (batch : List (Example s)) :
    (objective jetOps mode p w batch).1 =
      objective realOps mode p (fun i => (w i).1) batch := by
  simp only [objective, div_value, constant_value]
  congr 1
  induction batch with
  | nil => rfl
  | cons ex tail ih =>
    simp only [List.foldr_cons, Prod.fst_add, exampleLoss_value, ih]

end Transformer.Capri
