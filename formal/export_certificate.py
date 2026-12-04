"""Export a Python planner certificate as a kernel-checkable Lean theorem.

Required JSON keys:
  tokens, budget_bytes,
  choices: [{size, cost_ns, scratch_bytes}, ...],
  dp_cost_ns: [cost_for_0, ..., cost_for_tokens],
  chunks: [chosen_size, ...]

This exporter does not trust the table's optimality or recompute it. Lean checks
every Bellman inequality and the feasible witness. The JSON SHA-256 binds the
generated source to its input; neither this hash nor Lean proves that latency
measurements are accurate, representative, or correctly attributed to hardware.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def natural(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def render_certificate(raw, namespace="Calibrated"):
    if not isinstance(namespace, str) or re.fullmatch(r"[A-Z][A-Za-z0-9_]*", namespace) is None:
        raise ValueError("namespace must be one ASCII identifier starting with an uppercase letter")
    data = json.loads(raw)
    target = natural(data["tokens"], "tokens")
    budget = natural(data["budget_bytes"], "budget_bytes")
    by_size = {}
    choices = []
    for index, row in enumerate(data["choices"]):
        size = natural(row["size"], f"choices[{index}].size")
        cost = natural(row["cost_ns"], f"choices[{index}].cost_ns")
        scratch = natural(row["scratch_bytes"], f"choices[{index}].scratch_bytes")
        if size == 0 or size in by_size:
            raise ValueError("Choice sizes must be positive and unique")
        choice = f"⟨{size}, {cost}, {scratch}⟩"
        by_size[size] = choice
        choices.append(choice)
    table = [natural(value, f"dp_cost_ns[{index}]")
             for index, value in enumerate(data["dp_cost_ns"])]
    if len(table) != target + 1:
        raise ValueError("The cost table must have tokens + 1 entries")
    selected = []
    for index, value in enumerate(data["chunks"]):
        size = natural(value, f"chunks[{index}]")
        if size not in by_size:
            raise ValueError("Chosen chunks must use declared choice sizes")
        selected.append(by_size[size])
    digest = hashlib.sha256(raw).hexdigest()
    return f'''import PooledKV

/- Generated from certificate JSON SHA-256: {digest}
   Input numbers are measured-cost model data, not real-time bounds.
   No tactic imports an unchecked Python claim of optimality. -/

set_option maxRecDepth 100000
set_option maxHeartbeats 2000000

namespace PooledKV.{namespace}

def choices : List Choice := [{", ".join(choices)}]
def budget : Nat := {budget}
def target : Nat := {target}
def table : List Nat := [{", ".join(map(str, table))}]
def selected : List Choice := [{", ".join(selected)}]

theorem calibrated_plan_optimal : Optimal choices budget target selected :=
  checked_certificate_optimal table choices target budget selected
    (by decide) (by decide) (by decide) (by decide)

theorem calibrated_plan_preserves_rows {{α β : Type}} (f : α → β)
    (rows : List α) (hrows : rows.length = target) :
    flattenRows ((splitRows (selected.map Choice.size) rows).map (List.map f)) =
      rows.map f :=
  planned_rows_preserved f selected rows
    (calibrated_plan_optimal.2.1.trans hrows.symm)

#print axioms calibrated_plan_optimal
#print axioms calibrated_plan_preserves_rows

end PooledKV.{namespace}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--namespace", default="Calibrated",
                        help="Lean namespace under PooledKV (default: Calibrated)")
    args = parser.parse_args()
    text = render_certificate(args.certificate.read_bytes(), args.namespace)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
