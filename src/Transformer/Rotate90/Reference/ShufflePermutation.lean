module

public import Transformer.Rotate90.Reference.FirstHit
public import Init.Data.Vector.Perm

/-!
# The reference shuffler preserves the epoch permutation

Source: the descending Fisher–Yates sampler of the division experiment
in `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
Each accepted draw swaps two entries. Its value and the generator's
state play no role in the permutation argument.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

private theorem shufflePrefix_order_perm {n : ℕ} (size : ℕ) (hsize : size ≤ n)
    {s out : Shuffle n} (h : shufflePrefix size hsize s = some out) :
    out.order.Perm s.order := by
  induction size using Nat.strong_induction_on generalizing s out with
  | ind size ih =>
    match size with
    | 0 =>
        have he : s = out := Option.some.inj h
        subst out
        exact Vector.Perm.rfl
    | 1 =>
        have he : s = out := Option.some.inj h
        subst out
        exact Vector.Perm.rfl
    | k + 2 =>
        cases hd : drawIndex (k + 2) (by omega) wordModulus s.state with
        | none => simp [shufflePrefix, hd] at h
        | some p =>
          rcases p with ⟨next, j⟩
          have hi : k + 1 < n := by omega
          have hj : j.val < n := j.isLt.trans_le hsize
          have hnext : shufflePrefix (k + 1) (by omega)
              ⟨next, s.order.swap (k + 1) j.val hi hj⟩ = some out := by
            simpa [shufflePrefix, hd] using h
          exact (ih (k + 1) (by omega) _ hnext).trans (Vector.swap_perm hi hj)

theorem shuffle_order_perm {n : ℕ} {s out : Shuffle n} (h : shuffle s = some out) :
    out.order.Perm s.order :=
  shufflePrefix_order_perm n le_rfl h

theorem firstShuffle_order_perm {n seed : ℕ} {out : Shuffle n}
    (h : firstShuffle n seed = some out) :
    out.order.Perm (Vector.ofFn id) :=
  shuffle_order_perm h

example (seed : ℕ) :
    (Vector.ofFn (id : Fin 1 → Fin 1)).Perm (Vector.ofFn id) :=
  firstShuffle_order_perm (seed := seed) (out := ⟨seed, Vector.ofFn id⟩) rfl

end Transformer.Rotate90.Reference
