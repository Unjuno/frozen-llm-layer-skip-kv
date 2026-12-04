import Std

/-!
Checked mathematical contracts for deferred K/V chunk planning.

This file does not formalize PyTorch, floating-point arithmetic, measured
latencies, or CUDA allocation. A row includes its original position, and
`f` is the fixed per-layer deterministic mathematical row transformation.
The optimizer certificate concerns an additive table of natural-number costs.
-/

namespace PooledKV

def flattenRows {α : Type} : List (List α) → List α
  | [] => []
  | rows :: rest => rows ++ flattenRows rest

/-- Chunk boundaries do not change the order or values of a rowwise map. -/
theorem row_map_chunks {α β : Type} (f : α → β) (chunks : List (List α)) :
    flattenRows (chunks.map (List.map f)) = (flattenRows chunks).map f := by
  induction chunks with
  | nil => rfl
  | cons rows rest ih => simp [flattenRows, List.map_append, ih]

/-- An already materialized prefix is unchanged by the chunked append. -/
theorem prefix_append_chunks {α β : Type} (f : α → β)
    (cached : List β) (chunks : List (List α)) :
    cached ++ flattenRows (chunks.map (List.map f)) =
      cached ++ (flattenRows chunks).map f := by
  rw [row_map_chunks]

/-- Appending all materialized rows increases cache length by exactly that count. -/
theorem appended_length {α β : Type} (f : α → β)
    (cached : List β) (chunks : List (List α)) :
    (cached ++ flattenRows (chunks.map (List.map f))).length =
      cached.length + (flattenRows chunks).length := by
  rw [row_map_chunks]
  simp

def splitRows {α : Type} : List Nat → List α → List (List α)
  | [], _ => []
  | size :: rest, rows => rows.take size :: splitRows rest (rows.drop size)

/-- Sequential take/drop chunks cover the original rows exactly and in order. -/
theorem splitRows_complete {α : Type} (sizes : List Nat) (rows : List α)
    (hcover : sizes.sum = rows.length) : flattenRows (splitRows sizes rows) = rows := by
  induction sizes generalizing rows with
  | nil =>
    have hempty : rows = [] := List.length_eq_zero_iff.mp (by simpa using hcover.symm)
    simp [hempty, splitRows, flattenRows]
  | cons size rest ih =>
    have htail : rest.sum = (rows.drop size).length := by
      simp only [List.sum_cons] at hcover
      simp only [List.length_drop]
      omega
    simp only [splitRows, flattenRows]
    rw [ih (rows.drop size) htail]
    exact List.take_append_drop size rows

/-- Exact coverage also makes every materialized chunk have its planned size. -/
theorem splitRows_lengths {α : Type} (sizes : List Nat) (rows : List α)
    (hcover : sizes.sum = rows.length) :
    (splitRows sizes rows).map List.length = sizes := by
  induction sizes generalizing rows with
  | nil => simp [splitRows]
  | cons size rest ih =>
    have hsize : size ≤ rows.length := by
      simp only [List.sum_cons] at hcover
      omega
    have htail : rest.sum = (rows.drop size).length := by
      simp only [List.sum_cons] at hcover
      simp only [List.length_drop]
      omega
    simp [splitRows, List.length_take, Nat.min_eq_left hsize, ih (rows.drop size) htail]

structure Choice where
  size : Nat
  costNs : Nat
  scratchBytes : Nat
deriving DecidableEq, Repr

def amount : List Choice → Nat
  | [] => 0
  | choice :: rest => choice.size + amount rest

def totalCost : List Choice → Nat
  | [] => 0
  | choice :: rest => choice.costNs + totalCost rest

theorem sum_plan_sizes (plan : List Choice) : (plan.map Choice.size).sum = amount plan := by
  induction plan with
  | nil => rfl
  | cons choice rest ih => simp [amount, ih]

/-- The integer planner's exact coverage implies correct rowwise materialization. -/
theorem planned_rows_preserved {α β : Type} (f : α → β)
    (plan : List Choice) (rows : List α) (hcover : amount plan = rows.length) :
    flattenRows ((splitRows (plan.map Choice.size) rows).map (List.map f)) = rows.map f := by
  rw [row_map_chunks, splitRows_complete]
  rw [sum_plan_sizes]
  exact hcover

def Admitted (choices : List Choice) (budget : Nat) (choice : Choice) : Prop :=
  choice ∈ choices ∧ 0 < choice.size ∧ choice.scratchBytes ≤ budget

instance (choices : List Choice) (budget : Nat) (choice : Choice) :
    Decidable (Admitted choices budget choice) := inferInstanceAs
      (Decidable (choice ∈ choices ∧ 0 < choice.size ∧ choice.scratchBytes ≤ budget))

def Feasible (choices : List Choice) (budget : Nat) (plan : List Choice) : Prop :=
  ∀ choice ∈ plan, Admitted choices budget choice

def feasibleCheck (choices : List Choice) (budget : Nat) (plan : List Choice) : Bool :=
  plan.all (fun choice => decide (Admitted choices budget choice))

theorem feasibleCheck_sound (choices : List Choice) (budget : Nat) (plan : List Choice)
    (h : feasibleCheck choices budget plan = true) : Feasible choices budget plan := by
  simpa [feasibleCheck, Feasible, List.all_eq_true] using h

/-- Positive admitted chunks make progress: a plan has at most one chunk per row. -/
theorem feasible_length_le_amount (choices : List Choice) (budget : Nat)
    (plan : List Choice) (h : Feasible choices budget plan) : plan.length ≤ amount plan := by
  induction plan with
  | nil => simp [amount]
  | cons choice rest ih =>
    have hc := (h choice (by simp)).2.1
    have hrest : Feasible choices budget rest := by
      intro item hi
      exact h item (by simp [hi])
    have hbound := ih hrest
    simp only [List.length_cons, amount]
    omega

/-- An admitted size-one choice supplies a feasible exact cover for every target. -/
theorem unit_choice_covers_all (choices : List Choice) (budget : Nat)
    (unitChoice : Choice) (hadmitted : Admitted choices budget unitChoice)
    (hsize : unitChoice.size = 1) (target : Nat) :
    ∃ plan, Feasible choices budget plan ∧ amount plan = target := by
  induction target with
  | zero =>
    refine ⟨[], ?_, rfl⟩
    intro choice h
    simp at h
  | succ target ih =>
    obtain ⟨rest, hrest, hcover⟩ := ih
    refine ⟨unitChoice :: rest, ?_, ?_⟩
    · intro choice h
      rcases List.mem_cons.mp h with hunit | htail
      · simpa [hunit] using hadmitted
      · exact hrest choice htail
    · simp [amount, hsize, hcover, Nat.add_comm]

def tableAt (table : List Nat) (n : Nat) : Nat := table.getD n 0

/-- Finite, executable Bellman lower-bound certificate. No minimizer is trusted. -/
def bellmanCheck (table : List Nat) (choices : List Choice) (cap budget : Nat) : Bool :=
  ((decide (table.length = cap + 1) && decide (tableAt table 0 = 0)) &&
    choices.all (fun choice => decide (0 < choice.size ∧ choice.scratchBytes ≤ budget))) &&
  (List.range (cap + 1)).all (fun n => choices.all (fun choice =>
    decide (choice.size + n ≤ cap →
      tableAt table (choice.size + n) ≤ choice.costNs + tableAt table n)))

theorem bellmanCheck_zero (table : List Nat) (choices : List Choice) (cap budget : Nat)
    (h : bellmanCheck table choices cap budget = true) : tableAt table 0 = 0 := by
  simp only [bellmanCheck, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.2

theorem bellmanCheck_edge (table : List Nat) (choices : List Choice) (cap budget : Nat)
    (h : bellmanCheck table choices cap budget = true)
    (n : Nat) (choice : Choice) (hc : choice ∈ choices)
    (hbound : choice.size + n ≤ cap) :
    tableAt table (choice.size + n) ≤ choice.costNs + tableAt table n := by
  simp only [bellmanCheck, Bool.and_eq_true, decide_eq_true_eq] at h
  have hn : n ∈ List.range (cap + 1) := by
    apply List.mem_range.mpr
    omega
  have hnEdges := List.all_eq_true.mp h.2 n hn
  have hcEdge := List.all_eq_true.mp hnEdges choice hc
  exact (of_decide_eq_true hcEdge) hbound

/-- Every admitted plan costs at least the certified potential of its total size. -/
theorem potential_lower_bound (choices : List Choice) (budget cap : Nat)
    (potential : Nat → Nat) (hzero : potential 0 = 0)
    (hedge : ∀ n choice, choice ∈ choices → choice.size + n ≤ cap →
      potential (choice.size + n) ≤ choice.costNs + potential n)
    (plan : List Choice) (hvalid : Feasible choices budget plan)
    (hbound : amount plan ≤ cap) : potential (amount plan) ≤ totalCost plan := by
  induction plan with
  | nil => simp [amount, totalCost, hzero]
  | cons choice rest ih =>
    have hc : Admitted choices budget choice := hvalid choice (by simp)
    have hrest : Feasible choices budget rest := by
      intro item hi
      exact hvalid item (by simp [hi])
    have hrestBound : amount rest ≤ cap := by
      simp only [amount] at hbound
      omega
    have hlower := ih hrest hrestBound
    calc
      potential (amount (choice :: rest))
          ≤ choice.costNs + potential (amount rest) := hedge (amount rest) choice hc.1 hbound
      _ ≤ choice.costNs + totalCost rest := Nat.add_le_add_left hlower choice.costNs
      _ = totalCost (choice :: rest) := rfl

def Optimal (choices : List Choice) (budget target : Nat) (chosen : List Choice) : Prop :=
  Feasible choices budget chosen ∧ amount chosen = target ∧
    ∀ candidate, Feasible choices budget candidate → amount candidate = target →
      totalCost chosen ≤ totalCost candidate

/-- A table checked once up to `cap` certifies any attaining witness below it. -/
theorem checked_table_optimal_at
    (table : List Nat) (choices : List Choice) (cap budget target : Nat) (chosen : List Choice)
    (hcheck : bellmanCheck table choices cap budget = true)
    (htarget : target ≤ cap)
    (hchosen : feasibleCheck choices budget chosen = true)
    (hcover : amount chosen = target)
    (hcost : totalCost chosen = tableAt table target) :
    Optimal choices budget target chosen := by
  refine ⟨feasibleCheck_sound choices budget chosen hchosen, hcover, ?_⟩
  intro candidate hcandidate hsize
  have hlower := potential_lower_bound choices budget cap (tableAt table)
    (bellmanCheck_zero table choices cap budget hcheck)
    (fun n choice hc hb => bellmanCheck_edge table choices cap budget hcheck n choice hc hb)
    candidate hcandidate (by omega)
  rw [hcost, ← hsize]
  exact hlower

/--
The concrete table and witness can be checked with `decide`. If accepted, the
chosen plan is globally minimal over ALL admitted partitions of `cap` rows,
not merely over a list of heuristic candidate schedules.
-/
theorem checked_certificate_optimal
    (table : List Nat) (choices : List Choice) (cap budget : Nat) (chosen : List Choice)
    (hcheck : bellmanCheck table choices cap budget = true)
    (hchosen : feasibleCheck choices budget chosen = true)
    (hcover : amount chosen = cap)
    (hcost : totalCost chosen = tableAt table cap) :
    Optimal choices budget cap chosen :=
  checked_table_optimal_at table choices cap budget cap chosen hcheck
    (Nat.le_refl cap) hchosen hcover hcost

/-- A second additive cost model, e.g. integer reference times for the same choices. -/
def costBy (charge : Choice → Nat) : List Choice → Nat
  | [] => 0
  | choice :: rest => charge choice + costBy charge rest

theorem costBy_measured (plan : List Choice) : costBy Choice.costNs plan = totalCost plan := by
  induction plan with
  | nil => rfl
  | cons choice rest ih => simp [costBy, totalCost, ih]

/-- Uniform per-choice additive error accumulates at most once per chunk. -/
theorem costBy_error_bound (choices : List Choice) (budget : Nat)
    (chargeA chargeB : Choice → Nat) (epsilon : Nat)
    (herror : ∀ choice ∈ choices, chargeA choice ≤ chargeB choice + epsilon)
    (plan : List Choice) (hplan : Feasible choices budget plan) :
    costBy chargeA plan ≤ costBy chargeB plan + plan.length * epsilon := by
  induction plan with
  | nil => simp [costBy]
  | cons choice rest ih =>
    have hc : chargeA choice ≤ chargeB choice + epsilon :=
      herror choice (hplan choice (by simp)).1
    have hrest : Feasible choices budget rest := by
      intro item hi
      exact hplan item (by simp [hi])
    have hbound := ih hrest
    calc
      costBy chargeA (choice :: rest)
          ≤ (chargeB choice + epsilon) + (costBy chargeB rest + rest.length * epsilon) :=
            Nat.add_le_add hc hbound
      _ = costBy chargeB (choice :: rest) + (choice :: rest).length * epsilon := by
        simp [costBy, Nat.add_mul, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

/--
An optimum for measured costs has at most 2 * target * epsilon excess against
ANY feasible equal-size plan under a second additive integer cost model.
The two uniform error inequalities are assumptions, not claims derived from
empirical confidence intervals. Nonadditive wall-clock effects are not modeled.
-/
theorem additive_regret_bound (choices : List Choice) (budget target : Nat)
    (chosen candidate : List Choice)
    (hoptimal : Optimal choices budget target chosen)
    (hcandidate : Feasible choices budget candidate) (hcover : amount candidate = target)
    (reference : Choice → Nat) (epsilon : Nat)
    (hupper : ∀ choice ∈ choices, reference choice ≤ choice.costNs + epsilon)
    (hlower : ∀ choice ∈ choices, choice.costNs ≤ reference choice + epsilon) :
    costBy reference chosen ≤ costBy reference candidate + 2 * (target * epsilon) := by
  have hchosenError := costBy_error_bound choices budget reference Choice.costNs
    epsilon hupper chosen hoptimal.1
  have hcandidateError := costBy_error_bound choices budget Choice.costNs reference
    epsilon hlower candidate hcandidate
  rw [costBy_measured] at hchosenError hcandidateError
  have hmodel := hoptimal.2.2 candidate hcandidate hcover
  have hchosenCount : chosen.length ≤ target := by
    rw [← hoptimal.2.1]
    exact feasible_length_le_amount choices budget chosen hoptimal.1
  have hcandidateCount : candidate.length ≤ target := by
    rw [← hcover]
    exact feasible_length_le_amount choices budget candidate hcandidate
  have hchosenEpsilon := Nat.mul_le_mul_right epsilon hchosenCount
  have hcandidateEpsilon := Nat.mul_le_mul_right epsilon hcandidateCount
  omega

#print axioms additive_regret_bound

end PooledKV
