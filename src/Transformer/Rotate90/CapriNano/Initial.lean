module

public import Transformer.Rotate90.CapriNano.Reached
public import Transformer.Rotate90.CapriNano.Start

/-!
# The state before the first update

The two shuffles start from the identity, and the optimizer has the seeded
weights and no moments.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW

noncomputable section

/-- The identity on `m` positions, below `acc`. -/
def identityK (m : ℕ) : ℕ → (ℕ → Bool) → Bool :=
  Nat.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun acc k => k acc)
    (fun i ih acc k => forceL (Nat.add (Nat.mul acc 65536) i) fun acc => ih acc k) m

private theorem identityK_spec (m : ℕ) : ∀ {acc : ℕ} {k : ℕ → Bool}, identityK m acc k = true →
    k (acc * 2 ^ (16 * m) + packF 16 m id) = true := by
  induction m with
  | zero =>
    intro acc k h
    change k acc = true at h
    simpa [packF] using h
  | succ m ih =>
    intro acc k h
    change forceL (acc * 65536 + m) (fun acc => identityK m acc k) = true at h
    rw [forceL_eq] at h
    have h := ih h
    have e : (acc * 65536 + m) * 2 ^ (16 * m) + packF 16 m id = acc * 2 ^ (16 * (m + 1)) + packF 16 (m + 1) id := by
      unfold packF
      rw [sum_range_succ, show 16 * (m + 1) = 16 * m + 16 by ring, pow_add]
      simp only [id_eq]
      ring
    rwa [e] at h

private theorem identityK_order {n : ℕ} {k : ℕ → Bool} (h : identityK n 0 k = true) :
    ∃ N, PackedOrder n N (Vector.ofFn id : Vector (Fin n) n) ∧ k N = true := by
  have h := identityK_spec n h
  rw [zero_mul, zero_add] at h
  refine ⟨_, ?_, h⟩
  unfold PackedOrder packF
  refine sum_congr rfl fun i hi => ?_
  have hi := mem_range.1 hi
  unfold orderFn
  rw [dite_eq_left hi]
  simp only [id_eq, Vector.get, Vector.ofFn]
  simp
  rfl

/-- The shuffle of the identity with the stream key `st`. -/
def firstK (n st st' N' : ℕ) : Bool :=
  identityK n 0 fun N => shuffleK (Nat.pred n) st N fun a b => guard (Nat.beq a st') (Nat.beq b N')

private theorem firstK_spec {n st st' N' : ℕ} (hn : n ≤ 65536) (h0 : 0 < n) (h : firstK n st st' N' = true) :
    ∃ s : Reference.Shuffle n, Reference.firstShuffle n st = some s ∧ s.state = st' ∧ PackedOrder n N' s.order := by
  obtain ⟨N, hN, h⟩ := identityK_order h
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  obtain ⟨s, hs, N'', hN'', h⟩ := shuffleK_spec hn m le_rfl hN h
  obtain ⟨h₁, h₂⟩ := of_guard h
  refine ⟨s, hs, Nat.eq_of_beq_eq_true h₁, ?_⟩
  rw [← Nat.eq_of_beq_eq_true h₂]
  exact hN''

/-- All of `n` entries are `c`. -/
def constRowK (c n : ℕ) (r : List ℕ) : Bool :=
  guard (Nat.beq (lenL r) n) (List.rec (motive := fun _ => Bool) true (fun a _ ih => guard (Nat.beq a c) ih) r)

private theorem constRowK_spec {c n : ℕ} {r : List ℕ} (h : constRowK c n r = true) : ∀ i, i < n → at' r i = c := by
  obtain ⟨h₁, h₂⟩ := of_guard h
  have hlen := Nat.eq_of_beq_eq_true h₁
  rw [lenL_eq] at hlen
  clear h h₁
  subst hlen
  induction r with
  | nil => exact fun i hi => absurd hi (Nat.not_lt_zero i)
  | cons a r ih =>
    obtain ⟨h₃, h₄⟩ := of_guard h₂
    intro i hi
    cases i with
    | zero => exact Nat.eq_of_beq_eq_true h₃
    | succ i => exact ih h₄ i (by simpa using hi)

/-- The moments of a token are zero and its radius has room for the weights. -/
def restTokenK (p : ℕ) (S : State) (q : ℕ) : Bool :=
  guard (Nat.ble 18446744073709551616 (nth 0 (NetData.radii (State.net S)) q)) <|
  guard (constRowK (Nat.pow 2 (Nat.add p 10)) 32 (nth [] (State.tableM S) q)) (constRowK 0 32 (nth [] (State.tableX S) q))

/-- The moments of a layer are zero and its radius has room for the weights. -/
def restLayerK (p : ℕ) (S : State) (l : ℕ) : Bool :=
  guard (Nat.ble 18446744073709551616 (LayerData.radius (layerAt (State.net S) l))) <|
  allK (fun i => guard (constRowK (Nat.pow 2 (Nat.add p 10)) 32 (nth [] (nth [] (State.layersM S) l) i))
    (constRowK 0 32 (nth [] (nth [] (State.layersX S) l) i))) 32

/-- The moments of the state are zero. -/
def restK (p : ℕ) (S : State) : Bool :=
  guard (shapeK p (State.net S)) <| guard (allK (restTokenK p S) 97) (allK (restLayerK p S) 4)

private theorem group_rest {κ : Type*} [Fintype κ] {p R c : ℕ} (hc : CardBound κ c) (hc' : c ≤ 32) (hR : 2 ^ 64 ≤ R) {W M X : κ → ℕ}
    {w : κ → ℝ} (hW : ∀ k, |w k - dec p (p + 10) (W k)| ≤ 2 ^ 59 * ulp p) (hM : ∀ k, M k = 2 ^ (p + 10)) (hX : ∀ k, X k = 0)
    (Rm Rs : ℕ) : GroupNear p R Rm Rs W M X w (fun _ => 0) fun _ => 0 := by
  have hu := ulp_pos p
  refine ⟨fun _ => le_rfl, ?_, ?_, ?_⟩
  · refine (hc.nrm_le (by positivity) hW).trans ?_
    have h₁ : (c : ℝ) ≤ 32 := by exact_mod_cast hc'
    have h₂ : (2 : ℝ) ^ 64 ≤ R := by exact_mod_cast hR
    calc (c : ℝ) * (2 ^ 59 * ulp p) ≤ 32 * (2 ^ 59 * ulp p) := by gcongr
      _ = 2 ^ 64 * ulp p := by ring
      _ ≤ R * ulp p := by gcongr
  · simp only [hM, dec_bias, sub_zero]
    rw [nrm]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero, Real.sqrt_zero]
    positivity
  · simp only [hX, Real.sqrt_zero, Nat.cast_zero, zero_mul, sub_zero]
    rw [nrm]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero, Real.sqrt_zero]
    positivity

private theorem variance_sixteen : ((Paired.initialVariance 16 : NNReal) : ℝ) = 1 / 16 := by
  unfold Paired.initialVariance Paired.width
  norm_num

private theorem restK_spec {p : ℕ} {S : State} (hT : SeedRows p 0 S.net.table)
    (hL : ∀ l, l < 4 → SeedRows p (97 + 32 * l) (layerAt S.net l).mat) (h : restK p S = true) :
    StateNear p S 0 fun i => seededScalarState (Paired.initialWeights 16 4 421 i) := by
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h₃⟩ := of_guard h
  obtain ⟨s₁, s₂, s₃⟩ := shapeK_spec h₁
  refine ⟨fun _ => rfl, fun q => ?_, fun l => ?_, s₁, s₂, s₃⟩
  · obtain ⟨g₁, g⟩ := of_guard (allK_spec h₂ q.val q.isLt)
    obtain ⟨g₂, g₃⟩ := of_guard g
    rw [nth_eq] at g₁ g₂ g₃
    refine group_rest (c := 6) (by unfold CardBound; rw [card_enum Channel (n := 32)]; norm_num) (by norm_num)
      (Nat.le_of_ble_eq_true g₁) (fun i => ?_) (fun i => constRowK_spec g₂ _ (idx_lt i)) (fun i => constRowK_spec g₃ _ (idx_lt i)) _ _
    have := (hT.at (i := q.val) (by rw [s₁]; exact q.isLt)).2 (idx i) (idx_lt i)
    unfold EntryNear at this
    refine le_trans (le_of_eq ?_) this
    change |Reference.normalEntry stream (q.val * 32 + (2 * i.1.val + i.2.val)) (Paired.initialVariance 16) - _| = _
    rw [variance_sixteen, idx_channel, show q.val * 32 + (2 * i.1.val + i.2.val) = 32 * (0 + q.val) + (2 * i.1.val + i.2.val) by ring]
  · obtain ⟨g₁, g⟩ := of_guard (allK_spec h₃ l.val l.isLt)
    refine group_rest (c := 32) (by unfold CardBound; rw [Fintype.card_prod, card_enum Channel (n := 32)]; norm_num) le_rfl
      (Nat.le_of_ble_eq_true g₁) (fun k => ?_) (fun k => ?_) (fun k => ?_) _ _
    · have hm : (layerAt S.net l.val).mat.length = 32 := by
        have hl : l.val < S.net.layers.length := by rw [s₂]; exact l.isLt
        refine (s₃ _ ?_).length
        unfold layerAt
        rw [nth_eq, List.getD_eq_getElem _ _ hl]
        exact List.getElem_mem hl
      have := (hL l.val l.isLt).at (i := idx k.1) (by rw [hm]; exact idx_lt k.1)
      have := this.2 (idx k.2) (idx_lt k.2)
      unfold EntryNear at this
      refine le_trans (le_of_eq ?_) this
      change |Reference.normalEntry stream (97 * 32 + l.val * 32 ^ 2 + (2 * k.1.1.val + k.1.2.val) * 32 + (2 * k.2.1.val + k.2.2.val))
        (Paired.initialVariance 16) - _| = _
      rw [variance_sixteen, idx_channel, idx_channel,
        show 97 * 32 + l.val * 32 ^ 2 + (2 * k.1.1.val + k.1.2.val) * 32 + (2 * k.2.1.val + k.2.2.val) =
          32 * (97 + 32 * l.val + (2 * k.1.1.val + k.1.2.val)) + (2 * k.2.1.val + k.2.2.val) by ring]
    · obtain ⟨g₂, -⟩ := of_guard (allK_spec g (idx k.1) (idx_lt k.1))
      rw [nth_eq] at g₂
      exact constRowK_spec g₂ _ (idx_lt k.2)
    · obtain ⟨-, g₃⟩ := of_guard (allK_spec g (idx k.1) (idx_lt k.1))
      rw [nth_eq] at g₃
      exact constRowK_spec g₃ _ (idx_lt k.2)

/-- The checks of the initial state. -/
theorem Reached.zero {T st₀ st N p : ℕ} {S : State} (hT : firstK 9312 0x73706C69747301A7 st₀ T = true)
    (hN : firstK 4656 0x62617463686572A6 st N = true) (hA : SeedRows p 0 S.net.table)
    (hL : ∀ l, l < 4 → SeedRows p (97 + 32 * l) (layerAt S.net l).mat) (h : restK p S = true) : Reached 0 T st N p S := by
  obtain ⟨table, ht, -, hT⟩ := firstK_spec (by norm_num) (by norm_num) hT
  obtain ⟨sampler, hs, hst, hN⟩ := firstK_spec (by norm_num) (by norm_num) hN
  refine ⟨⟨table.order, sampler, fun i => seededScalarState (Paired.initialWeights 16 4 421 i)⟩, ?_, hT, hst, hN, restK_spec hA hL h⟩
  change initial (fast 4 421) = _
  have h₁ : Reference.splitOrder (fast 4 421).splitSeed = some table.order := by
    unfold Reference.splitOrder
    rw [show ((fast 4 421).splitSeed.toNat ^^^ 0x73706C6974730002) = 0x73706C69747301A7 by decide, ht]
    rfl
  have h₂ : Reference.firstShuffle (fast 4 421).trainingSize.rows ((fast 4 421).trainingSeed.toNat ^^^ 0x6261746368657303) = some sampler := by
    rw [show ((fast 4 421).trainingSeed.toNat ^^^ 0x6261746368657303) = 0x62617463686572A6 by decide]
    exact hs
  unfold initial
  rw [h₁, h₂]
  rfl

end

end Transformer.Rotate90.CapriNano
