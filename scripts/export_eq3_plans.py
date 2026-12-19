#!/usr/bin/env python
"""Write the original and the execution-aware corrected plan of every released plan, with the Eq. (3) check of both, so any single case can be
inspected (e.g. in the viva): outputs/review_v15/execution_aware/<set>/corrected_plans.jsonl. Uses the bounds the study calibrated (bounds.json).

  python scripts/export_eq3_plans.py --set airport
  python scripts/export_eq3_plans.py --set synthetic"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.schemas import Mission, FlightPlan
from src.benchmark.generator import load_scenarios
from src.verifier.execution_aware import ExecBounds, verify_execution, repair_execution
from src.verifier.verifier import verify
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from execution_aware_study import SETS, released

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=list(SETS), required=True)
ap.add_argument("--dir", default="outputs/review_v15/execution_aware")
a = ap.parse_args()
S = SETS[a.set]
d = os.path.join(a.dir, a.set)
b = ExecBounds(**json.load(open(os.path.join(d, "bounds.json")))["bounds"])
missions = {x["scenario_id"]: x["mission"] for x in load_scenarios(S["scen"])}
n = 0
with open(os.path.join(d, "corrected_plans.jsonl"), "w") as f:
    for r in released(S["run"]):
        if r["scenario_id"] not in missions:
            continue
        m = Mission.from_dict(missions[r["scenario_id"]])
        p = FlightPlan.from_dict(r["final_plan"])
        rr = repair_execution(m, p, b, S["unit"])
        f.write(json.dumps({"run_id": r["run_id"], "scenario_id": r["scenario_id"], "condition": r["condition"],
                            "original_plan": p.to_dict(), "original_eq3": verify_execution(m, p, b, S["unit"]),
                            "corrected_plan": rr["plan"].to_dict(), "corrected_eq3": rr["exec"], "corrected_geometric_valid": bool(verify(m, rr["plan"]).success),
                            "released": rr["valid_exec"] and rr["valid_geom"], "steps": rr["steps"]}) + "\n")
        n += 1
print(f"{n} plans -> {d}/corrected_plans.jsonl")
