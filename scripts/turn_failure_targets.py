#!/usr/bin/env python
"""Where do turn-limited fixed-wing flights fail? Re-flies every airport flight of the flight-dynamics study that did not complete
(mode 'dynamics': turn-radius limit + fillet smoothing, same seed and wind) and records the path point the vehicle was trying to reach when the
flight ended: an arc point of a fly-by fillet, a required site, the destination. Output: outputs/review_v15/turn_failures.csv"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from src.utils.io import read_jsonl
from src.models.schemas import Mission, FlightPlan
from src.benchmark.generator import load_scenarios
from src.models.vehicle import get_vehicle
from src.simulator.batch import prepare_mission
from src.simulator.sim import SimConfig, FlightSimulator
from src.simulator.study import planned_polyline_m

F = pd.read_csv("outputs/review_v12/flight_dynamics/airport/flights.csv")
bad = F[(F["mode"] == "dynamics") & (~F.mission_completed.astype(bool))]
M = {x["scenario_id"]: Mission.from_dict(x["mission"]) for x in load_scenarios("benchmark/real")}
recs = {(r["scenario_id"], r["condition"]): r for r in read_jsonl("outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct/runs.jsonl") if r.get("seed") == 0}
veh = get_vehicle("long_range_fixed_wing")
R = max(veh.min_turn_radius_m, veh.v_cruise ** 2 / veh.max_lateral_accel)
W = {"calm": (0.0, 0.0), "crosswind": (0.0, 4.0)}
rows = []
for _, x in bad.iterrows():
    m, r = M[x.scenario_id], recs[(x.scenario_id, x.condition)]
    p = FlightPlan.from_dict(r["final_plan"])
    mm = prepare_mission(m, "long_range_fixed_wing", 1.0, W[x.wind])
    pts = planned_polyline_m(mm, p)
    L = sum(math.dist(a[:2], b[:2]) for a, b in zip(pts, pts[1:]))
    dt = max(0.1, L / 12.0 / 20000.0)
    sim = FlightSimulator(mm, p, None, SimConfig(dt=dt, gust_sigma=1.0, seed=int(x.sim_seed), record_every=max(1, int(1.0 / dt)), turn_limit=True, smoothing_radius_m=R))
    tr = sim.run()
    tgt = sim.path[min(sim.k + 1, len(sim.path) - 1)][0]
    kind = "arc point of a fly-by corner" if "~" in tgt else ("destination" if tgt == "DEST" else ("required site" if tgt in {q.id for q in m.required_waypoints} else "other waypoint"))
    rows.append({"scenario_id": x.scenario_id, "condition": x.condition, "wind": x.wind, "status": tr.status, "status_v12": x.status, "target": tgt, "target_kind": kind})
    print(rows[-1], flush=True)
D = pd.DataFrame(rows)
os.makedirs("outputs/review_v15", exist_ok=True)
D.to_csv("outputs/review_v15/turn_failures.csv", index=False)
print(D.groupby(["status", "target_kind"]).size())
