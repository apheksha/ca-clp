#!/usr/bin/env python
"""Execution-aware verification study (no model calls).

Answers the reviewers' point that verification and flight differ: Eq. (3) of the paper is implemented in src/verifier/execution_aware.py and tested in closed loop.

  1. CALIBRATION  every released plan (same plans as the main simulation study) is flown in the built-in simulator, calm air and 4 m/s crosswind, 1 m/s gusts,
                  simulation seeds 0-2. Per flight: the largest vertical tracking error after the band is first reached and the largest lateral (horizontal)
                  distance to the planned polyline, both outside the first/last 60 m. The bounds are the 95th percentiles over flights:
                      e_z = p95(max vertical error),  e_xy = p95(max lateral error);  R = vehicle turn radius.
  2. CHECK        every released plan against Eq. (3): per line (1 band with margin + verified climb, 2 clearance, 3 turns).
  3. CORRECTION   repair_execution(): lift altitudes into the margin band, insert a climb waypoint, re-plan around zones grown by e_xy when (2) fails
                  (visibility-graph planner, as fallback G3); a plan is released only if BOTH verifiers accept it.
  4. TEST         original and corrected plans flown on NEW simulation seeds 3-5 (not used for calibration), same winds; same outcome measures as the main study.

  python scripts/execution_aware_study.py --set airport
  python scripts/execution_aware_study.py --set synthetic
Output: outputs/review_v15/execution_aware/<set>/ (bounds.json, eq3_check.csv, flights.csv, summary.json)."""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from src.utils.io import read_jsonl
from src.models.schemas import Mission, FlightPlan
from src.benchmark.generator import load_scenarios
from src.models.vehicle import get_vehicle
from src.simulator.batch import prepare_mission
from src.simulator.sim import simulate, SimConfig
from src.simulator.study import execution_record, planned_polyline_m
from src.verifier.execution_aware import ExecBounds, verify_execution, repair_execution

SETS = {
    "airport": dict(run="outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct", scen="benchmark/real", vehicle="long_range_fixed_wing", unit=1.0),
    "synthetic": dict(run="outputs/raw/real_20261023-181728_55def8__plus-direct", scen="benchmark/generated", vehicle="generic_quad_large", unit=20.0),
}
CONDS = ("C_full", "C_prescriptive", "E_classical", "G_direct_patch")
WINDS = {"calm": (0.0, 0.0), "crosswind": (0.0, 4.0)}
END_EXEMPT_M = 60.0


def released(run_dir):
    for r in read_jsonl(os.path.join(run_dir, "runs.jsonl")):
        fv = r.get("final_verification") or {}
        if r["condition"] in CONDS and r.get("seed") == 0 and r.get("final_plan") and fv.get("success") and r["metrics"].get("released"):
            yield r


def tracking_errors(m, plan, tr):
    """largest vertical error after the band is first reached and largest lateral distance to the planned polyline (both outside the first/last 60 m)"""
    poly = np.array(planned_polyline_m(m, plan), dtype=float)
    P = np.array(tr.pos, dtype=float)
    if len(P) < 2 or len(poly) < 2:
        return None, None
    s0, d0 = poly[0, :2], poly[-1, :2]
    keep = (np.hypot(*(P[:, :2] - s0).T) > END_EXEMPT_M) & (np.hypot(*(P[:, :2] - d0).T) > END_EXEMPT_M)
    A, B = poly[:-1], poly[1:]
    AB = B[:, :2] - A[:, :2]
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    rel = P[:, None, :2] - A[None, :, :2]
    t = np.clip((rel * AB[None]).sum(2) / L2[None], 0, 1)
    Q = A[None, :, :2] + t[..., None] * AB[None]
    d = np.hypot(*(P[:, None, :2] - Q).transpose(2, 0, 1))
    k = d.argmin(1)
    lat = d[np.arange(len(P)), k]
    zplan = A[k, 2] + t[np.arange(len(P)), k] * (B[k, 2] - A[k, 2])
    vert = np.abs(P[:, 2] - zplan)
    reached = np.argmax(P[:, 2] >= m.min_altitude - 1.0) if m.is_active("altitude") and (P[:, 2] >= m.min_altitude - 1.0).any() else len(P)
    vmask = keep.copy()
    vmask[:reached] = False
    return (float(vert[vmask].max()) if vmask.any() else None), (float(lat[keep].max()) if keep.any() else None)


def fly(job):
    key, md, pd_, veh, unit, wname, seed, variant = job
    m0 = Mission.from_dict(md)
    plan = FlightPlan.from_dict(pd_)
    m = prepare_mission(m0, veh, unit, WINDS[wname])
    pts = planned_polyline_m(m, plan)
    L = sum(math.dist(a[:2], b[:2]) for a, b in zip(pts, pts[1:]))
    dt = max(0.1, L / 12.0 / 20000.0)
    tr = simulate(m, plan, cfg=SimConfig(dt=dt, gust_sigma=1.0, seed=seed, record_every=max(1, int(1.0 / dt))))
    vreq = get_vehicle(veh)
    er = execution_record(m, plan, tr, required_tol_m=max(1.5 * vreq.acceptance_radius_m, 5.0))
    ez, exy = tracking_errors(m, plan, tr)
    return {"key": key, "variant": variant, "wind": wname, "sim_seed": seed, "max_vert_err_m": ez, "max_lat_err_m": exy,
            "route_m": L, **{k: er[k] for k in ("mission_completed", "L2_executed_feasible", "band_violation_m", "band_violation_after_wp1_m", "arrived",
                                                   "all_required_visited", "intrusion_zones", "intrusion_max_penetration_m", "collision", "status",
                                                   "distance_flown_m", "energy_used_wh", "battery_ok")}}


def run_flights(jobs, procs):
    t0 = time.time()
    with Pool(procs) as pool:
        out = []
        for k, r in enumerate(pool.imap_unordered(fly, jobs, chunksize=4), 1):
            out.append(r)
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)} flights ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--calib-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--test-seeds", type=int, nargs="*", default=[3, 4, 5])
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--out", default="outputs/review_v15/execution_aware")
    ap.add_argument("--limit", type=int, default=None, help="first N plans only (dry run)")
    a = ap.parse_args()
    S = SETS[a.set]
    out = os.path.join(a.out, a.set)
    os.makedirs(out, exist_ok=True)
    missions = {x["scenario_id"]: x["mission"] for x in load_scenarios(S["scen"])}
    plans = [(r["run_id"], r["scenario_id"], r["condition"], r["final_plan"]) for r in released(S["run"]) if r["scenario_id"] in missions]
    plans = plans[:a.limit] if a.limit else plans
    print(f"{a.set}: {len(plans)} released plans", flush=True)
    veh = get_vehicle(S["vehicle"])

    # 1. calibration flights (original plans, seeds 0-2)
    cal_jobs = [(rid, missions[sid], p, S["vehicle"], S["unit"], w, sd, "original") for rid, sid, c, p in plans for w in WINDS for sd in a.calib_seeds]
    cal = run_flights(cal_jobs, a.procs)
    cal.to_csv(os.path.join(out, "calibration_flights.csv"), index=False)
    e_z = float(np.nanquantile(cal.max_vert_err_m.astype(float), a.quantile))
    e_xy = float(np.nanquantile(cal.max_lat_err_m.astype(float), a.quantile))
    b = ExecBounds.for_vehicle(veh, e_z=round(e_z, 1), e_xy=round(e_xy, 1))
    json.dump({"set": a.set, "vehicle": S["vehicle"], "unit_m": S["unit"], "calibration_flights": len(cal), "calibration_seeds": a.calib_seeds,
               "quantile": a.quantile, "bounds": b.to_dict(), "e_z_raw": e_z, "e_xy_raw": e_xy}, open(os.path.join(out, "bounds.json"), "w"), indent=1)
    print("bounds:", b.to_dict(), flush=True)

    # 2./3. check and correct
    rows, corrected = [], {}
    for rid, sid, cond, p in plans:
        m = Mission.from_dict(missions[sid])
        plan = FlightPlan.from_dict(p)
        ex = verify_execution(m, plan, b, S["unit"])
        rr = repair_execution(m, plan, b, S["unit"])
        L0 = sum(math.dist(x[:2], y[:2]) for x, y in zip(planned_polyline_m(m, plan), planned_polyline_m(m, plan)[1:])) * S["unit"]
        L1 = sum(math.dist(x[:2], y[:2]) for x, y in zip(planned_polyline_m(m, rr["plan"]), planned_polyline_m(m, rr["plan"])[1:])) * S["unit"]
        ok = rr["valid_exec"] and rr["valid_geom"]
        rows.append({"run_id": rid, "scenario_id": sid, "condition": cond, "eq3_valid": ex["valid"], "line1": ex["per_line"][1] > 0, "line2": ex["per_line"][2] > 0,
                     "line3": ex["per_line"][3] > 0, "types": "+".join(ex["types"]), "corrected_released": ok, "steps": "+".join(rr["steps"]),
                     "remaining": "+".join(rr["exec"]["types"] + rr["geom_violation_types"]), "route_m_before": L0, "route_m_after": L1})
        if ok:
            corrected[rid] = rr["plan"].to_dict()
    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(out, "eq3_check.csv"), index=False)
    print(chk[["eq3_valid", "line1", "line2", "line3", "corrected_released"]].sum().to_dict(), flush=True)

    # 4. test flights on new seeds: original vs corrected
    test_jobs = [(rid, missions[sid], p, S["vehicle"], S["unit"], w, sd, "original") for rid, sid, c, p in plans for w in WINDS for sd in a.test_seeds]
    test_jobs += [(rid, missions[sid], corrected[rid], S["vehicle"], S["unit"], w, sd, "eq3") for rid, sid, c, p in plans if rid in corrected
                  for w in WINDS for sd in a.test_seeds]
    fl = run_flights(test_jobs, a.procs)
    cond_of = {rid: c for rid, sid, c, p in plans}
    fl["condition"] = fl.key.map(cond_of)
    fl.to_csv(os.path.join(out, "flights.csv"), index=False)

    def summ(g):
        n = len(g)
        contact = (g.intrusion_zones > 0) | g.collision.astype(bool)
        return {"flights": n, "completed": int(g.mission_completed.sum()), "band_ok_3m": int((g.band_violation_m <= 3.0).sum()),
                "band_after_wp1_ok_3m": int((g.band_violation_after_wp1_m.fillna(0) <= 3.0).sum()), "zone_contact": int(contact.sum()),
                "L2_feasible": int(g.L2_executed_feasible.sum()), "vert_err_over_ez": int((g.max_vert_err_m > b.e_z).sum()),
                "lat_err_over_exy": int((g.max_lat_err_m > b.e_xy).sum()), "battery_ok": int(g.battery_ok.sum())}
    S_ = {"set": a.set, "plans": len(plans), "bounds": b.to_dict(),
          "eq3_check": {"valid": int(chk.eq3_valid.sum()), "line1": int(chk.line1.sum()), "line2": int(chk.line2.sum()), "line3": int(chk.line3.sum()),
                        "climb": int(chk.types.str.contains("EXEC_CLIMB").sum()), "band_margin": int(chk.types.str.contains("EXEC_BAND_MARGIN").sum()),
                        "band_too_narrow": int(chk.types.str.contains("EXEC_BAND_TOO_NARROW").sum())},
          "correction": {"released": int(chk.corrected_released.sum()), "replanned": int(chk.steps.str.contains("replan").sum()),
                         "not_released_reasons": chk[~chk.corrected_released].remaining.value_counts().to_dict(),
                         "route_increase_pct_median": float(((chk.route_m_after / chk.route_m_before - 1) * 100)[chk.corrected_released].median()),
                         "route_increase_pct_max": float(((chk.route_m_after / chk.route_m_before - 1) * 100)[chk.corrected_released].max())},
          "test_original_all": summ(fl[fl.variant == "original"]),
          "test_original_same_plans": summ(fl[(fl.variant == "original") & fl.key.isin(set(corrected))]),
          "test_eq3": summ(fl[fl.variant == "eq3"]),
          "calibration": {"flights": len(cal), "e_z_raw": e_z, "e_xy_raw": e_xy}}
    json.dump(S_, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(S_, indent=1))


if __name__ == "__main__":
    main()
