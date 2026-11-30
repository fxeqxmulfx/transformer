module

public import Mathlib.Data.Nat.Sqrt

/-!
# Exact square roots of large dyadic endpoints

A root from the leading digits gives a Newton starting point for the
full integer. For nearby endpoints, the smaller root also supplies a
starting point for the larger. Check each candidate against the
defining integer inequalities and fall back to `Nat.sqrt` if needed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

/-- Certify a proposed floor by checking its square and the remaining
distance to the next square. -/
def checkIntegerSqrt (n candidate : ℕ) : Option ℕ :=
  let square := candidate * candidate
  if square ≤ n ∧ n - square ≤ candidate + candidate then some candidate else none

theorem checkIntegerSqrt_eq {n candidate k : ℕ}
    (h : checkIntegerSqrt n candidate = some k) : n.sqrt = k := by
  unfold checkIntegerSqrt at h
  dsimp only at h
  split at h
  · rename_i valid
    obtain rfl := Option.some.inj h
    rw [← Nat.add_sub_of_le valid.1]
    exact Nat.sqrt_add_eq candidate valid.2
  · cases h

/-- Try the supplied estimate and its predecessor before the fallback. -/
def sqrtFromCandidate (fallback : Unit → ℕ) (n candidate : ℕ) : ℕ :=
  match checkIntegerSqrt n candidate with
  | some k => k
  | none =>
    match checkIntegerSqrt n (candidate - 1) with
    | some k => k
    | none => fallback ()

theorem sqrtFromCandidate_eq {n candidate : ℕ} {fallback : Unit → ℕ}
    (h : fallback () = n.sqrt) : sqrtFromCandidate fallback n candidate = n.sqrt := by
  unfold sqrtFromCandidate
  split
  · exact (checkIntegerSqrt_eq ‹_›).symm
  · split
    · exact (checkIntegerSqrt_eq ‹_›).symm
    · exact h

def integerSqrtNewtonStep (n guess : ℕ) : ℕ := (guess + n / guess) / 2

/-- Refine a guess from the leading half of the radicand's bits. -/
def integerSqrtFromPrefix : ℕ → ℕ → ℕ
  | 0, n => n.sqrt
  | fuel + 1, n =>
    let bits := n.log2
    if bits ≤ 512 then n.sqrt
    else
      let shift := bits / 4
      let leading := integerSqrtFromPrefix fuel (n >>> (2 * shift))
      let guess := (leading + 1) <<< shift
      let refined := integerSqrtNewtonStep n (integerSqrtNewtonStep n guess)
      sqrtFromCandidate (fun _ => n.sqrt) n refined

theorem integerSqrtFromPrefix_eq (fuel n : ℕ) : integerSqrtFromPrefix fuel n = n.sqrt := by
  cases fuel with
  | zero => rfl
  | succ k =>
    rw [integerSqrtFromPrefix]
    dsimp only
    split
    · rfl
    · exact sqrtFromCandidate_eq rfl

/-- Estimate the second root using the identity
`(root + d)^2 = root^2 + 2 * root * d + d^2`, then check it. -/
def integerSqrtPair (lo hi : ℕ) : ℕ × ℕ :=
  let root := integerSqrtFromPrefix 16 lo
  if root = 0 then (root, integerSqrtFromPrefix 16 hi)
  else
    let nearby := root + (hi - root * root) / (root + root)
    (root, sqrtFromCandidate (fun _ => integerSqrtFromPrefix 16 hi) hi nearby)

theorem integerSqrtPair_eq (lo hi : ℕ) :
    integerSqrtPair lo hi = (lo.sqrt, hi.sqrt) := by
  unfold integerSqrtPair
  dsimp only
  split
  · simp only [integerSqrtFromPrefix_eq]
  · rw [sqrtFromCandidate_eq (integerSqrtFromPrefix_eq 16 hi), integerSqrtFromPrefix_eq]

end Transformer.Rotate90.CapriMini
