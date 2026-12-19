#!/usr/bin/env python
"""Layered polygonal airspace study (no model calls).

On the layered set (scripts/build_layered_airspace.py) every mission starts from the SAME first plan the LLM (Gemini, seed 0) produced for the airport
mission it was derived from (stored runs; the plan's mission id is updated). The model-free conditions of the paper then run unchanged:
  B   first plan, verified, released only if valid (no repair)
  G1  verifier-computed detours applied by a short program (direct_patch, prescriptive, 3 rounds)
  G2  G1 + rebuild of required points (direct_full)
  G3  G2, else the oracle's witness plan (direct_full + witness fallback)
  VG  visibility-graph planner (= oracle witness; tries the band floor and altitudes just below shelf floors / above ceilings)
  A*  grid A* (separate code)
For every released plan it records whether it passes under a shelf (a leg crossing a shelf's footprint below its floor).

  python scripts/layered_airspace_study.py   ->  outputs/review_v15/layered/{results.csv, summary.json}"""
import glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from src.models.schemas import Mission, FlightPlan
from src.benchmark.feasibility import assess
from src.planner.planner import PlannerOutput
from src.repair.loop import LoopConfig, run_condition
from src.verifier.verifier import verify
from src.utils.io import read_jsonl
from src.evaluation.report import wilson

RUN = "outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct"
OUT = "outputs/review_v15/layered"
CFGS = {
    "B_llm_verify": LoopConfig(name="B_llm_verify", kind="llm_verify"),
    "G_direct_patch": LoopConfig(name="G_direct_patch", kind="direct_patch", feedback_level="prescriptive", max_iterations=3),
    "G_direct_full": LoopConfig(name="G_direct_full", kind="direct_full", feedback_level="prescriptive", max_iterations=3),
    "G_direct_full_witness": LoopConfig(name="G_direct_full_witness", kind="direct_full", feedback_level="prescriptive", max_iterations=3, witness_fallback=True),
    "E_classical": LoopConfig(name="E_classical", kind="classical"),
    "F_astar": LoopConfig(name="F_astar", kind="astar"),
}


def under_shelf(m: Mission, plan: FlightPlan) -> bool:
    pts = plan.route_points(m)
    alts = [m.start_altitude] + [w.altitude for w in plan.ordered()] + [plan.destination.altitude]
    for i in range(len(pts) - 1):
        a, b = pts[i][1], pts[i + 1][1]
        for z in m.no_fly_zones:
            if z.z_min is not None and z.intersects_segment(a, b) and max(alts[i], alts[i + 1]) < z.z_min:
                return True
    return False


def main():
    os.makedirs(OUT, exist_ok=True)
    first = {r["scenario_id"]: r["initial_plan"] for r in read_jsonl(os.path.join(RUN, "runs.jsonl")) if r["condition"] == "G_direct_patch" and r["seed"] == 0}
    rows, t0 = [], time.time()
    for f in sorted(glob.glob("benchmark/layered/*.json")):
        d = json.load(open(f))
        m = Mission.from_dict(d["mission"])
        src = d["scenario_id"].replace("lay_", "real_")
        p0 = FlightPlan.from_dict(first[src])
        p0.mission_id = m.mission_id
        v_circle_ok = None
        feas = assess(m)
        v0 = verify(m, p0)
        for name, cfg in CFGS.items():
            o = run_condition(m, None, cfg, 0, initial=PlannerOutput(p0, [], None), feasibility=feas)
            ok = bool(o.released and o.final_verification is not None and o.final_verification.success)
            rows.append({"scenario_id": d["scenario_id"], "from": src, "feasibility": feas.status, "condition": name, "success": ok, "status": o.status,
                         "first_plan_valid": bool(v0.success), "first_plan_violations": "+".join(sorted({v.type for v in v0.all_violations()})),
                         "under_shelf": bool(ok and under_shelf(m, o.final_plan)),
                         "final_violations": "" if ok or o.final_verification is None else "+".join(sorted({v.type for v in o.final_verification.all_violations()}))})
        print(f"{d['scenario_id']:<26} first valid={v0.success}  " + " ".join(f"{r['condition'][:6]}={int(r['success'])}" for r in rows[-len(CFGS):]) + f"  ({time.time() - t0:.0f} s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "results.csv"), index=False)
    feas = R[R.feasibility == "FEASIBLE"]
    S = {"missions": int(R.scenario_id.nunique()), "feasible": int(feas.scenario_id.nunique()),
         "first_plan_valid": int(R.drop_duplicates("scenario_id").first_plan_valid.sum()),
         "first_plan_shelf_violation": int(R.drop_duplicates("scenario_id").first_plan_violations.str.contains("NFZ").sum()),
         "conditions": {}}
    for c, g in feas.groupby("condition"):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        S["conditions"][c] = {"n": n, "success": k, "rate": k / n, "ci": [lo, hi], "under_shelf": int(g.under_shelf.sum()),
                              "failure_violations": g[~g.success].final_violations.value_counts().to_dict()}
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
