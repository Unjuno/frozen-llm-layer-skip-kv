import PooledKV

/- Generated from certificate JSON SHA-256: a33a04d89688b4693d2f758180f93a2ab40b1fff3811198f46495c9d2147d965
   Input numbers are measured-cost model data, not real-time bounds.
   No tactic imports an unchecked Python claim of optimality. -/

set_option maxRecDepth 100000
set_option maxHeartbeats 2000000

namespace PooledKV.Calibrated

def choices : List Choice := [⟨1, 973300, 50544⟩, ⟨2, 896736, 104176⟩, ⟨3, 1034110, 155752⟩, ⟨4, 1701534, 207328⟩, ⟨5, 1247916, 258904⟩, ⟨6, 1298067, 310480⟩, ⟨7, 1341532, 362056⟩, ⟨8, 1331915, 413632⟩, ⟨9, 1464857, 465208⟩, ⟨10, 1576671, 516784⟩, ⟨11, 1491359, 568360⟩, ⟨12, 1620419, 619936⟩, ⟨13, 1624807, 671512⟩, ⟨14, 1827823, 723088⟩, ⟨15, 1819601, 774664⟩, ⟨16, 2011423, 826240⟩, ⟨17, 1946799, 877816⟩, ⟨18, 2003489, 929392⟩, ⟨19, 2057196, 980968⟩, ⟨20, 2054231, 1032544⟩, ⟨21, 2328284, 1084120⟩, ⟨22, 2285465, 1135696⟩, ⟨23, 2656584, 1187272⟩, ⟨24, 2363022, 1238848⟩, ⟨25, 2398804, 1290424⟩, ⟨26, 2788093, 1342000⟩, ⟨27, 2607439, 1393576⟩, ⟨28, 2855332, 1445152⟩, ⟨29, 2863624, 1496728⟩, ⟨30, 2803453, 1548304⟩, ⟨31, 3011542, 1599880⟩, ⟨32, 2956852, 1651456⟩]
def budget : Nat := 1651456
def target : Nat := 32
def table : List Nat := [0, 973300, 896736, 1034110, 1701534, 1247916, 1298067, 1341532, 1331915, 1464857, 1576671, 1491359, 1620419, 1624807, 1827823, 1819601, 2011423, 1946799, 2003489, 2057196, 2054231, 2328284, 2285465, 2656584, 2363022, 2398804, 2788093, 2607439, 2855332, 2863624, 2803453, 3011542, 2956852]
def selected : List Choice := [⟨32, 2956852, 1651456⟩]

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

end PooledKV.Calibrated
