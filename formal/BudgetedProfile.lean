import PooledKV

/- Generated from certificate JSON SHA-256: 55013cc2b8fdddbf1e020b5da85d03559edcc029c6fe4ced3e64945f80be258a
   Input numbers are measured-cost model data, not real-time bounds.
   No tactic imports an unchecked Python claim of optimality. -/

set_option maxRecDepth 100000
set_option maxHeartbeats 2000000

namespace PooledKV.Budgeted

def choices : List Choice := [⟨1, 973300, 50544⟩, ⟨2, 896736, 104176⟩, ⟨3, 1034110, 155752⟩, ⟨4, 1701534, 207328⟩, ⟨5, 1247916, 258904⟩, ⟨6, 1298067, 310480⟩, ⟨7, 1341532, 362056⟩]
def budget : Nat := 400000
def target : Nat := 32
def table : List Nat := [0, 973300, 896736, 1034110, 1701534, 1247916, 1298067, 1341532, 2194803, 2238268, 2375642, 2545983, 2589448, 2639599, 2683064, 3536335, 3579800, 3717174, 3887515, 3930980, 3981131, 4024596, 4877867, 4921332, 5058706, 5229047, 5272512, 5322663, 5366128, 6219399, 6262864, 6400238, 6570579]
def selected : List Choice := [⟨7, 1341532, 362056⟩, ⟨7, 1341532, 362056⟩, ⟨7, 1341532, 362056⟩, ⟨6, 1298067, 310480⟩, ⟨5, 1247916, 258904⟩]

theorem calibrated_plan_optimal : Optimal choices budget target selected :=
  checked_certificate_optimal table choices target budget selected
    (by decide) (by decide) (by decide) (by decide)

theorem calibrated_plan_preserves_rows {α β : Type} (f : α → β)
    (rows : List α) (hrows : rows.length = target) :
    flattenRows ((splitRows (selected.map Choice.size) rows).map (List.map f)) =
      rows.map f :=
  planned_rows_preserved f selected rows
    (calibrated_plan_optimal.2.1.trans hrows.symm)

#print axioms calibrated_plan_optimal
#print axioms calibrated_plan_preserves_rows

end PooledKV.Budgeted
