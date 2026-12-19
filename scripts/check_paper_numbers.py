#!/usr/bin/env python
"""Independent cross-check of the paper. Recomputes key numbers from the RAW files with code that does not use src/evaluation/*, compares them with
paper/generated/numbers.json, and checks the descriptive facts that appear as plain text in paper.tex (dataset composition, coefficients, budgets).
Exit code 1 on any mismatch.   python scripts/check_paper_numbers.py"""
import glob, json, math, os, re, sys
from collections import Counter, defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
N = {k: v["value"] for k, v in json.load(open("paper/generated/numbers.json")).items()}
TEX = open("paper/paper.tex", encoding="utf-8").read()
bad, ok = [], 0


def check(name, got, want, tol=1e-9):
    global ok
    if isinstance(want, float) or isinstance(got, float):
        good = abs(float(got) - float(want)) <= tol
    else:
        good = got == want
    if good:
        ok += 1
    else:
        bad.append(f"{name}: independent={got!r} paper={want!r}")


def jl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def success(r):
    fv = r.get("final_verification") or {}
    return bool(r["metrics"].get("released")) and bool(fv.get("valid")) and bool(fv.get("success"))


# ---- static runs: per-condition success counted directly ----
for tag, run in (("real", "outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct"), ("syn", "outputs/raw/real_20261023-181728_55def8__plus-direct")):
    k, n = Counter(), Counter()
    unsafe = Counter()
    zone_first = Counter()
    for r in jl(f"{run}/runs.jsonl"):
        if r["scenario_meta"]["feasibility"] != "FEASIBLE":
            continue
        c = r["condition"]
        n[c] += 1
        k[c] += success(r)
        unsafe[c] += bool(r["metrics"].get("released")) and not success(r)
        v0 = r["iterations"][0]["verification"] or {}
        zone_first[c] += any(v["family"] == "no_fly_zone" for v in v0.get("violations", []))
    for c in n:
        check(f"{tag} {c} success", k[c] / n[c], N[f"{tag}{c.replace('_', '')}"])
    check(f"{tag} A unsafe", unsafe["A_llm_only"] / n["A_llm_only"], N[f"{tag}Aunsafe"])
    check(f"{tag} A zone first plans", zone_first["A_llm_only"] / n["A_llm_only"], N[f"{tag}Azone"])
    check(f"{tag} gated unsafe", sum(v for c, v in unsafe.items() if c != "A_llm_only"), 0)
    if tag == "real":
        check("real missions", n["C_full"], N["realMissions"])
    else:
        check("synthetic runs per condition", n["C_full"], N["synRuns"])

# ---- replication runs (5-6 Nov 2026) ----
rk, rn = Counter(), Counter()
pres, g1 = {}, {}
for run in sorted(glob.glob("outputs/raw/real_2026110[56]-*")):
    man = json.load(open(f"{run}/manifest.json"))
    if man.get("provider") != "gemini" or man.get("data_sources") != ["synthetic"]:
        continue
    for r in jl(f"{run}/runs.jsonl"):
        if r["scenario_meta"]["feasibility"] != "FEASIBLE":
            continue
        rn[r["condition"]] += 1
        rk[r["condition"]] += success(r)
        if r["condition"] == "C_prescriptive":
            pres[(r["scenario_id"], r["seed"])] = success(r)
        if r["condition"] == "G_direct_patch":
            g1[(r["scenario_id"], r["seed"])] = success(r)
for c in rn:
    check(f"replication {c}", rk[c] / rn[c], N[f"rep{c.replace('_', '')}"])
check("replication only-LLM", sum(pres[k] and not g1[k] for k in pres), N["repOnlyLLM"])
check("replication only-G1", sum(g1[k] and not pres[k] for k in pres), N["repOnlyDirect"])
check("replication runs per condition", rn["C_full"], 336)

# ---- dynamic audit: re-verify stale plans independently of dynamic_audit.py ----
from src.models.schemas import Mission, FlightPlan
from src.verifier.verifier import verify
for tag, run in (("dr", "dyn-real_20261025-141536_7aae72_seed0-only"), ("ds", "dyn-real_20261025-173134_6d86b6")):
    aff, cases = {}, set()
    succ = defaultdict(lambda: [0, 0])
    recs = list(jl(f"outputs/raw/{run}/runs.jsonl"))
    for r in recs:
        cid = r["scenario_id"]
        if cid not in aff:
            m = Mission.from_dict(r["dynamic"]["mission"])
            p = FlightPlan.from_dict(r["initial_plan"])
            p.mission_id = m.mission_id
            aff[cid] = not verify(m, p).success
    for r in recs:
        if r["scenario_meta"]["feasibility"] == "FEASIBLE" and aff[r["scenario_id"]]:
            s = succ[r["condition"]]
            s[0] += success(r)
            s[1] += 1
    check(f"{tag} cases", len(aff), N[f"{tag}Cases"])
    check(f"{tag} not affected", sum(not v for v in aff.values()), N[f"{tag}NotAffected"])
    for c, (a, b) in succ.items():
        check(f"{tag} affected {c}", a / b, N[f"{tag}Aff{c.replace('_', '')}"])

# ---- simulation ----
import csv
for tag, d in (("simR0", "real_margin0"), ("simR10", "real_margin10")):
    rows = list(csv.DictReader(open(f"outputs/review_v12/simulation/{d}/executions.csv")))
    l2 = sum(r["L2_executed_feasible"] == "True" for r in rows) / len(rows)
    check(f"{tag} L2", l2, N[f"{tag}LTwo"])
    check(f"{tag} flights", len(rows), N[f"{tag}Flights"])
    check(f"{tag} intrusions", sum(int(r["intrusion_zones"]) > 0 or r["collision"] == "True" for r in rows), 0)

rows = list(csv.DictReader(open("outputs/review_v12/simulation/syn_margin0/executions.csv")))
near = [int(r["intrusion_zones"]) > 0 or r["collision"] == "True" for r in rows]
check("synthetic sim flights", len(rows), N["synSimFlights"])
check("synthetic sim near-miss rate", sum(near) / len(rows), N["synSimNear"])
rows = list(csv.DictReader(open("outputs/review_v12/simulation/clearance_study/clearance_executions.csv")))
for c, w in (("0.0", "Default"), ("1.0", "Twenty"), ("2.0", "Forty")):
    fl = [r for r in rows if r["clearance_units"] == c and r["admissible"] == "True"]
    check(f"clearance {w} flights", len(fl), N[f"clr{w}Flights"])
    check(f"clearance {w} near misses", sum(int(float(r["intrusion_zones"])) > 0 or r["collision"] == "True" for r in fl) / len(fl), N[f"clr{w}Near"])
    check(f"clearance {w} L2", sum(r["L2_executed_feasible"] == "True" for r in fl) / len(fl), N[f"clr{w}LTwo"])
    check(f"clearance {w} solvable missions", len({r["scenario_id"] for r in fl}), N[f"clr{w}Adm"])
check("clearance study covers all feasible synthetic missions", len({r["scenario_id"] for r in rows}), N["clrMissions"])
# the 20 m clearance study is superseded in the paper by the execution-aware verifier (Eq. 3), whose clearance e_xy is measured
check("phrase present: execution-aware clearance re-plan", "re-planned around zones grown by $e_{xy}$" in TEX, True)
check("phrase present: climb verified", "so the climb is verified, not exempt" in TEX, True)

# ---- model-free additions, recomputed from the per-flight / per-case files ----
import pandas as _pd
fl = _pd.read_csv("outputs/review_v12/flight_dynamics/airport/flights.csv")
fl = fl[fl.admissible == True]  # noqa: E712
check("FD airport arrived (dynamics)", float(fl[fl["mode"] == "dynamics"].arrived.mean()), N["fdADynArrived"])
check("FD airport arrived (baseline)", float(fl[fl["mode"] == "baseline"].arrived.mean()), N["fdABaseArrived"])
fs = _pd.read_csv("outputs/review_v12/flight_dynamics/synthetic/flights.csv")
fs = fs[fs.admissible == True]  # noqa: E712
check("FD synthetic near (dynamics)", float(fs[fs["mode"] == "dynamics"].near_or_contact.mean()), N["fdSDynNear"])
gs = _pd.read_csv("outputs/review_v12/flight_dynamics/synthetic/smoothed_geometry.csv")
check("FD synthetic smoothed valid", float(gs.smoothed_valid.mean()), N["fdSSmoothValid"])
ed = _pd.read_csv("outputs/review_v12/estimation_delay/estimation_delay.csv")
ed = ed[ed.planned == True]  # noqa: E712
check("estimation delay airport 5 s", float(ed[(ed["set"] == "airport") & (ed.tau_s == 5.0)].valid_from_true_position.mean()), N["edAirFive"])
ve = _pd.read_csv("outputs/review_v12/vehicle_energy/vehicle_energy.csv")
check("vehicle energy: no plan over battery", int((ve.energy_wh > ve.usable_wh).sum()), N["veExceed"])
for c, rr in (("C_full", "real"), ("C_prescriptive", "real")):
    check(f"Table II withheld {c}", 1 - N[f"{rr}{c.replace('_', '')}"] - N[f"{rr}{c.replace('_', '')}unsaferate"], N[f"{rr}{c.replace('_', '')}withheld"], 1e-9)

# ---- third-round results (recomputed from the raw run files) ----
import json as _json
_idx = _json.load(open("outputs/free_run/results_index.json", encoding="utf-8")) if os.path.exists("outputs/free_run/results_index.json") else {}
if _idx.get("spec_second", {}).get("dir"):
    _r2 = _pd.read_json(os.path.join(_idx["spec_second"]["dir"], "records.jsonl"), lines=True)
    check("gpt-oss text-only end-to-end", float(_r2.end_to_end_success.mean()), N["nlTwoendtoendsuccess"])
    check("gpt-oss all fields", float(_r2.all_fields_correct.mean()), N["nlTwoallfieldscorrect"])
for _e in _idx.get("second_models", []):
    if _e.get("complete"):
        _g = [_json.loads(l) for l in open(os.path.join(_e["dir"], "runs.jsonl"), encoding="utf-8") if l.strip()]
        _ok = lambda c: sum(bool(r["metrics"].get("final_success")) for r in _g if r["condition"] == c and r["scenario_meta"]["feasibility"] == "FEASIBLE") / 53
        check("gpt-oss C_prescriptive", _ok("C_prescriptive"), N["xmOneCprescriptive"])
        check("gpt-oss G1", _ok("G_direct_patch"), N["xmOneGdirectpatch"])
if _idx.get("bengaluru", {}).get("dir"):
    _b = [_json.loads(l) for l in open(os.path.join(_idx["bengaluru"]["dir"], "runs.jsonl"), encoding="utf-8") if l.strip()]
    _f = [r for r in _b if r["condition"] in ("C_prescriptive", "G_direct_patch") and not (r.get("final_verification") or {}).get("success")]
    check("Bengaluru: every C_pre/G1 failure is terrain", all(any(v.get("family") == "terrain" for v in r["final_verification"]["violations"]) for r in _f), True)

# ---- oracle / geometry ----
o = json.load(open("outputs/review_v12/oracle_validation/oracle_validation.json"))
check("oracle n", o["n_missions"], N["oracleN"])
check("oracle unsound", len(o["S1_violations_witness_fails_verifier"]) + len(o["S2_violations_infeasible_but_solution_found"]), 0)

# ---- descriptive facts written as plain text in paper.tex ----
real = [json.load(open(f)) for f in sorted(glob.glob("benchmark/real/*.json"))]
syn = [json.load(open(f)) for f in sorted(glob.glob("benchmark/generated/*.json"))]
dc = Counter(s["difficulty"] for s in real)
check("Table I: 18 easy/18 medium/17 hard", (dc["real_easy"], dc["real_medium"], dc["real_hard"]), (18, 18, 17))
check("Table I: zones per airport mission 2-6", (min(len(s["mission"]["no_fly_zones"]) for s in real), max(len(s["mission"]["no_fly_zones"]) for s in real)), (2, 6))
radii = {z["radius"] for s in real for z in s["mission"]["no_fly_zones"]}
check("Table I: zone radii 8/5 km", sorted(radii), [5000.0, 8000.0])
check("regions = 9", len({s["metadata"]["region"] for s in real}), 9)
for reg in ("chicago", "dubai", "tokyo", "london", "sydney"):
    check(f"region {reg} present", reg in {s["metadata"]["region"] for s in real}, True)
sl = {s["difficulty"]: s["metadata"]["distance_slack"] for s in real}
check("distance slack 1.40/1.20/1.08", (sl["real_easy"], sl["real_medium"], sl["real_hard"]), (1.4, 1.2, 1.08))
es = {s["difficulty"]: s["metadata"]["energy_slack"] for s in real}
check("energy slack -/1.30/1.12", (es["real_easy"], es["real_medium"], es["real_hard"]), (None, 1.3, 1.12))
bands = {s["difficulty"]: s["mission"]["max_altitude"] - s["mission"]["min_altitude"] for s in real}
check("altitude bands 100/70/40 m", (bands["real_easy"], bands["real_medium"], bands["real_hard"]), (100.0, 70.0, 40.0))
check("ceiling <= 120 m", max(s["mission"]["max_altitude"] for s in real), 120.0)
check("hard missions >= 2 blocked legs", min(s["metadata"]["n_blocked_legs"] for s in real if s["difficulty"] == "real_hard") >= 2, True)
check("k_v = 30 for airport energy missions", {s["mission"]["energy_k_v"] for s in real if s["mission"].get("max_energy")}, {30.0})
check("k_v = 1 for synthetic missions with an energy budget", {s["mission"]["energy_k_v"] for s in syn if s["mission"].get("max_energy") and "energy" in s["mission"]["active"]}, {1.0})
check("k_w = 0 everywhere", {s["mission"]["energy_k_wp"] for s in real + syn}, {0.0})
sc = Counter(s["difficulty"] for s in syn)
check("synthetic families", (sc["easy"] + sc["medium"] + sc["hard"], sc["corridor"], sc["combo"], sc["infeasible"]), (60, 10, 42, 6))
check("synthetic zones 0-7", (min(len(s["mission"]["no_fly_zones"]) for s in syn), max(len(s["mission"]["no_fly_zones"]) for s in syn)), (0, 6))
dsl = [s["metadata"]["distance_slack"] for s in syn if s["metadata"].get("distance_slack")]
check("synthetic distance slack within 1.04-1.80", (min(dsl) >= 1.04, max(dsl) <= 1.80), (True, True))
check("full-height zones in all experiments", all(z.get("z_min") is None and z.get("z_max") is None for s in real + syn for z in s["mission"]["no_fly_zones"]), True)
m = json.load(open("outputs/raw/real_20261025-194958_3b2644_seed0-only/manifest.json"))
check("prompt plan-v3", m["prompt_version"], "plan-v3")
check("temperature 0", m["planner_config"]["temperature"], 0.0)
check("D temperature 0.7", m["conditions"]["D_resample"]["temperature"], 0.7)
check("3 repair rounds", m["conditions"]["C_full"]["max_iterations"], 3)
from src.benchmark.feasibility import CIRCLE_SIDES, LB_CIRCLE_SIDES
check("12-gon / 24-gon", (CIRCLE_SIDES, LB_CIRCLE_SIDES), (12, 24))
check("2.35% bound stated in the paper", "2.35\\%" in TEX and abs(100 * (math.tan(math.pi / 12) / (math.pi / 12) - 1) - 2.35) < 0.01, True)
dyn = json.load(open("outputs/raw/dyn-real_20261025-141536_7aae72_seed0-only/manifest.json"))["experiment_config"]["dynamic"]
check("dynamic progress 35/65%", dyn["progress"], [0.35, 0.65])
for phrase in ("Ten paired comparisons of \\cfull{} and \\cpre{} with other conditions, one Holm family", "Holm correction", "one Holm family ($p_{\\mathrm{H}}$)", "2000 resamples", "20{,}000 draws", "200 cells", "0.75 cell", "1.8, 1.5 or 1.25 times",
               "1.03 times", "halfway to its minimum (if more than 2\\% above it)", "bands 20--120, 30--100, 40--80~m", "one 20-m map unit",
               "within 2\\% of the shortest route and of the minimum energy", "$10^{-9}$ tolerance", "$6{\\times}6$", "80\\% of capacity",
               "1.5 times that radius", "half a grid cell", "within 150~m", "(the shared first plan)", "reduced by $\\tau(2|R|{+}1)$"):
    check(f"phrase present: {phrase}", phrase in TEX, True)

# corrected mid-flight re-runs, recomputed independently from runs.jsonl (case accounting, exact McNemar, mission-level sign test)
from math import comb as _comb
def _exact_mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(_comb(n, i) for i in range(k + 1)) / 2 ** n)
_idx = json.load(open("outputs/free_run/results_index.json"))
for _key, _pre in (("dynamic", "drr"), ("dynamic_synthetic", "drs")):
    _recs = [json.loads(l) for l in open(os.path.join(_idx[_key]["dir"], "runs.jsonl")) if l.strip()]
    _by = {}
    for _r in _recs:
        _by.setdefault(_r["scenario_id"], {})[_r["condition"]] = _r
    _st = {k: v["E_classical"]["feasibility"]["status"] for k, v in _by.items()}
    check(f"{_pre} cases generated", len(_st), N[f"{_pre}Generated"])
    check(f"{_pre} infeasible after change", sum(v == "INFEASIBLE" for v in _st.values()), N[f"{_pre}Infeasible"])
    check(f"{_pre} undecided after change", sum(v not in ("FEASIBLE", "INFEASIBLE") for v in _st.values()), N[f"{_pre}Unknown"])
    _ok = [k for k, v in _st.items() if v == "FEASIBLE"]
    check(f"{_pre} cases analysed", len(_ok), N[f"{_pre}Cases"])
    _S = lambda k, c: _by[k][c]["final_status"] == "SUCCESS"
    _w = [k for k in _ok if _S(k, "C_prescriptive") and not _S(k, "G_direct_patch")]
    _l = [k for k in _ok if _S(k, "G_direct_patch") and not _S(k, "C_prescriptive")]
    check(f"{_pre} C_pre-only / G1-only", (len(_w), len(_l)), (N[f"{_pre}OnlyLLM"], N[f"{_pre}OnlyDirect"]))
    check(f"{_pre} exact McNemar p", round(_exact_mcnemar(len(_w), len(_l)), 6), round(N[f"{_pre}McNemarPexact"], 6))
    check(f"{_pre} gated releases on infeasible cases", sum(bool(_by[k][c]["metrics"].get("released")) for k, v in _st.items() if v == "INFEASIBLE"
                                                            for c in ("C_full", "C_prescriptive", "G_direct_patch", "E_classical")), 0)
check("early-stopped synthetic McNemar 25:0", round(_exact_mcnemar(25, 0), 10), round(N["dsVCprescriptiveGdirectpatchp"], 10))
import inspect
from src.dynamic import changes
src_ = inspect.getsource(changes)
check("enlarge factors 1.25-1.8", "(1.8, 1.5, 1.25)" in src_, True)
check("distance cut 1.03", "witness_distance * 1.03" in src_, True)
from src.planner import astar
check("A* 200 cells", inspect.signature(astar.astar_plan).parameters["resolution"].default, 200)
check("A* inflation 0.75", "0.75 * cell" in inspect.getsource(astar), True)

# ---- numbers added for the 15-point revision, each recomputed here from the raw files ----
# simulated execution: completion (destination reached after every site in order), zone contact, missed sites
rows = list(csv.DictReader(open("outputs/review_v12/simulation/syn_margin0/executions.csv")))
_done = [r["mission_completed"] == "True" for r in rows]
_contact = [int(r["intrusion_zones"]) > 0 or r["collision"] == "True" for r in rows]
_missed = [r["arrived"] == "True" and r["mission_completed"] != "True" for r in rows]
check("synthetic sim completed", sum(_done) / len(rows), N["synSimCompleted"])
check("synthetic sim zone contact", sum(_contact) / len(rows), N["synSimNear"])
check("synthetic sim missed a site", sum(_missed) / len(rows), N["synSimMissed"])
check("synthetic sim: every flight completed, touched a zone or missed a site", all(d + c + m == 1 for d, c, m in zip(_done, _contact, _missed)), True)
check("synthetic sim: zone entries (0.25 m)", sum(int(r["intrusion_zones"]) > 0 for r in rows), N["synSimEntered"])
rows = list(csv.DictReader(open("outputs/review_v12/simulation/real_margin0/executions.csv")))
check("airport sim: every flight completed the mission", all(r["mission_completed"] == "True" for r in rows), True)
for _t, _s in (("fdA", "airport"), ("fdS", "synthetic")):
    _f = _pd.read_csv(f"outputs/review_v12/flight_dynamics/{_s}/flights.csv")
    _f = _f[_f.admissible == True]  # noqa: E712
    check(f"turn-limit study {_s}: two flights per plan", sorted(_f[_f["mode"] == "baseline"].wind.unique()), ["calm", "crosswind"])
    for _m, _w in (("baseline", "Base"), ("dynamics", "Dyn")):
        check(f"turn-limit study {_s} {_m} completion", float(_f[_f["mode"] == _m].mission_completed.mean()), N[f"{_t}{_w}Completed"])
# gated-run total of the static study, unsafe releases in the further gated runs, unparseable replies
for _tag, _run in (("Real", "outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct"), ("Syn", "outputs/raw/real_20261023-181728_55def8__plus-direct")):
    _rr = list(jl(f"{_run}/runs.jsonl"))
    check(f"gated runs {_tag}", sum(r["condition"] != "A_llm_only" for r in _rr), N[f"gated{_tag}Runs"])
    check(f"unparseable replies {_tag}", sum(r["metrics"]["n_parse_errors"] for r in _rr) / sum(r["metrics"]["n_llm_calls"] for r in _rr), N[f"unparse{_tag}"])
check("6,512 = airport + synthetic gated runs", N["gatedRealRuns"] + N["gatedSynRuns"], 6512)
check("gated conditions", N["gatedRealRuns"] / N["realMissions"], 16)
_dirs = [e["dir"] for e in _idx["second_models"] if e.get("complete") and os.path.exists(e["dir"])] + [_idx["bengaluru"]["dir"], _idx["dynamic"]["dir"],
         _idx["dynamic_synthetic"]["dir"], _idx["dynamic_modelfree"], _idx["dynamic_synthetic_modelfree"]]
_n = _u = 0
for _d in _dirs:
    for r in jl(f"{_d}/runs.jsonl"):
        if r["condition"] == "A_llm_only":
            continue
        _n += 1
        _u += bool(r["metrics"].get("released")) and not (r.get("final_verification") or {}).get("success", False)
check("further gated runs", _n, N["extraGatedRuns"])
check("further gated runs: unsafe releases", _u, 0)
# resampling baseline D: re-requests whose plan differs from the first plan (compared by waypoint coordinates, not by JSON text)
_geo = lambda p: [(round(w["x"], 6), round(w["y"], 6), round(w["altitude"], 6)) for w in (p.get("waypoints") or [])] if p else None
_re = _dif = 0
for r in jl("outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct/runs.jsonl"):
    if r["condition"] != "D_resample":
        continue
    for it in r["iterations"]:
        _re += 1
        _dif += it.get("plan") is not None and _geo(it["plan"]) != _geo(r["initial_plan"])
check("D airport re-requests", _re, N["dRealReRequests"])
check("D airport re-requests that differ", _dif, N["dRealReDifferent"])
# gpt-oss: failures of C_full that end with a zone crossing; no unparseable reply
_g = [e for e in _idx["second_models"] if e.get("complete") and "gpt-oss" in e.get("model", "")][0]["dir"]
_gr = list(jl(f"{_g}/runs.jsonl"))
_cf = [r for r in _gr if r["condition"] == "C_full" and not success(r)]
check("gpt-oss C_full failures", len(_cf), N["xmOneCfullFail"])
check("gpt-oss C_full failures with a zone crossing", sum(any(v["family"] == "no_fly_zone" for v in (r.get("final_verification") or {}).get("violations", [])) for r in _cf), N["xmOneCfullZoneFail"])
check("gpt-oss unparseable replies", sum(r["metrics"]["n_parse_errors"] for r in _gr), 0)
# mid-flight model-free controls: recompute Table IV totals, G2 = G1 case by case, G3 solves every case, A* rates
for _key, _mkey, _pre in (("dynamic", "dynamic_modelfree", "drr"), ("dynamic_synthetic", "dynamic_synthetic_modelfree", "drs")):
    _by = {}
    for r in list(jl(os.path.join(_idx[_key]["dir"], "runs.jsonl"))) + list(jl(os.path.join(_idx[_mkey], "runs.jsonl"))):
        _by.setdefault(r["scenario_id"], {}).setdefault(r["condition"], []).append(r["final_status"] == "SUCCESS")
    check(f"{_pre} model-free G1/VG reproduce the LLM-run results", all(len(set(v[c])) == 1 for v in _by.values() for c in ("G_direct_patch", "E_classical")), True)
    _st = {r["scenario_id"]: r["feasibility"]["status"] for r in jl(os.path.join(_idx[_key]["dir"], "runs.jsonl")) if r["condition"] == "E_classical"}
    _ok = [k for k, s in _st.items() if s == "FEASIBLE"]
    _S = lambda k, c: _by[k][c][0]
    check(f"{_pre} G2 equals G1 on every case", all(_S(k, "G_direct_full") == _S(k, "G_direct_patch") for k in _ok), True)
    check(f"{_pre} G3 solves every case", all(_S(k, "G_direct_full_witness") for k in _ok), True)
    check(f"{_pre} A* rate", sum(_S(k, "F_astar") for k in _ok) / len(_ok), N[f"{_pre}AllFastar"])
    check(f"{_pre} G3 beats C_pre", (sum(_S(k, "G_direct_full_witness") and not _S(k, "C_prescriptive") for k in _ok),
                                     sum(_S(k, "C_prescriptive") and not _S(k, "G_direct_full_witness") for k in _ok)),
          (N[f"{_pre}PreVsGdirectfullwitnessLoss"], N[f"{_pre}PreVsGdirectfullwitnessWin"]))
    for _c in ("C_full", "C_prescriptive", "G_direct_patch"):
        check(f"{_pre} Table IV all {_c}", sum(_S(k, _c) for k in _ok) / len(_ok), N[f"{_pre}All{_c.replace('_', '')}"])
# airport budget cuts: the stale remainder was already within 2 % of the shortest route and of the minimum energy (so no case arose)
import random as _random
from src.dynamic import changes as _C
from src.dynamic.changes import comfortable_plan as _cp, execution_state as _es
_man = json.load(open(os.path.join(_idx["dynamic"]["dir"], "manifest.json")))
def _find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                return v
            r = _find(v, key)
            if r is not None:
                return r
_sel = _find(_man, "selected")
_real = {s["scenario_id"]: s for s in real}
_ratios, _log = [], []
_res0 = _C.resources
_C.resources = lambda p, m: (_log.append(_res0(p, m)["energy"]) or _res0(p, m))
for _sid in _sel:
    _m = Mission.from_dict(_real[_sid]["mission"]); _p = _cp(_m)
    for _pr in (0.35, 0.65):
        _s = _es(_m, _p, _pr)
        _r = _C.build_dynamic_mission(_m, _p, _s, "tighten_distance", _random.Random(f"{_sid}|tighten_distance|{_pr}"))
        if _r is not None:
            _ratios.append(_r[2]["current_remaining_distance"] / (_r[2]["new_remaining_distance_limit"] / 1.03))
            check(f"airport distance cut leaves the stale plan valid ({_sid} {_pr})", verify(_r[0], _r[1]).success, True)
        _log.clear()
        _r = _C.build_dynamic_mission(_m, _p, _s, "reduce_energy", _random.Random(f"{_sid}|reduce_energy|{_pr}"))
        check(f"airport energy cut not applied ({_sid} {_pr})", _r is None, True)
        if len(_log) >= 2:
            _ratios.append(_log[0] / _log[-1])
_C.resources = _res0
check("airport stale remainders within 2% of the minimum", max(_ratios) < 1.02, True)
# Bengaluru: A* fails every mission on terrain clearance; geometry tests in the abstract
_ab = json.load(open("outputs/review_v13/astar_bengaluru.json"))
check("Bengaluru A* success", _ab["n_success"], 0)
check("Bengaluru A*: every mission fails on terrain", _ab["missions_failing_by_family"], {"terrain": 30})
_gs = json.load(open("outputs/review_v12/geometry_selftest.json"))
check("geometry tests total (abstract)", _gs["random_scale_100"]["n_random_cases"] + _gs["random_scale_1e5"]["n_random_cases"] + _gs["exact_crosscheck"]["n_cases"], 7000)
check("geometry: no missed intersection, none beyond tolerance", (_gs["random_scale_100"]["false_negatives"], _gs["random_scale_1e5"]["false_negatives"],
      _gs["random_scale_100"]["false_positives_beyond_grazing"], _gs["random_scale_1e5"]["false_positives_beyond_grazing"],
      _gs["exact_crosscheck"]["float_missed_exact_intersection"]), (0, 0, 0, 0, 0))
# Bengaluru terrain parameters and coarse terrain samples given to the LLM
_blr = [json.load(open(f))["mission"] for f in sorted(glob.glob("benchmark/bengaluru/*.json"))]
check("Bengaluru AGL band 20-120 m, 150 m exemption, tolerance 5 m", {(m["min_agl"], m["max_agl"], m["terrain_exempt_m"], m["position_tolerance"]) for m in _blr}, {(20.0, 120.0, 150.0, 5.0)})
check("Bengaluru k_v = 30 where an energy budget is active", {m["energy_k_v"] for m in _blr if "energy" in m["active"]}, {30.0})
from src.planner import prompts as _prompts
check("coarse terrain grid 6x6", inspect.signature(_prompts._coarse_terrain).parameters["n"].default, 6)
# no personal pronouns and no acknowledgment / repository link in the paper text
_body = re.sub(r"\\begin\{thebibliography\}.*", "", TEX, flags=re.S)
check("no first-person pronouns", re.findall(r"\b(?:[Ww]e|[Oo]urs?|[Uu]s|[Mm]y|[Mm]e)\b|\bI\b", re.sub(r"(?<!\\)%.*", "", _body)), [])
check("no acknowledgment or repository link", [w for w in ("cknowledg", "github", "zenodo", "\\dag") if w in TEX], [])

# ---- counts and parameters added for the second review round ----
_grp = {"Second": [e["dir"] for e in _idx["second_models"] if e.get("complete") and os.path.exists(e["dir"])], "Geo": [_idx["bengaluru"]["dir"]],
        "Mid": [_idx["dynamic"]["dir"], _idx["dynamic_synthetic"]["dir"], _idx["dynamic_modelfree"], _idx["dynamic_synthetic_modelfree"]]}
for _g_, _ds_ in _grp.items():
    check(f"further gated runs: {_g_}", sum(r["condition"] != "A_llm_only" for _d in _ds_ for r in jl(f"{_d}/runs.jsonl")), N[f"extraGated{_g_}"])
rows = list(csv.DictReader(open("outputs/review_v12/simulation/syn_margin0/executions.csv")))
check("synthetic sim completed (count)", sum(r["mission_completed"] == "True" for r in rows), N["synSimCompletedN"])
check("synthetic sim zone contact (count)", sum(int(r["intrusion_zones"]) > 0 or r["collision"] == "True" for r in rows), N["synSimNearN"])
check("synthetic sim missed a site (count)", sum(r["arrived"] == "True" and r["mission_completed"] != "True" for r in rows), N["synSimMissedN"])
for _f_ in ("real_margin0", "syn_margin0"):
    check(f"no battery exhausted without turn limits ({_f_})", sum(r["status"] == "battery_depleted" for r in csv.DictReader(open(f"outputs/review_v12/simulation/{_f_}/executions.csv"))), 0)
rows = list(csv.DictReader(open("outputs/review_v12/simulation/clearance_study/clearance_executions.csv")))
_vg = [r for r in rows if r["clearance_units"] == "0.0" and r["admissible"] == "True"]
check("VG zone contacts, default clearance (count)", sum(int(float(r["intrusion_zones"])) > 0 or r["collision"] == "True" for r in _vg), N["clrDefaultNearN"])
for _t, _s in (("fdA", "airport"), ("fdS", "synthetic")):
    _f = _pd.read_csv(f"outputs/review_v12/flight_dynamics/{_s}/flights.csv")
    _f = _f[_f.admissible == True]  # noqa: E712
    check(f"turn-limit study {_s}: no battery exhausted without turn limits", int((_f[_f["mode"] == "baseline"].status == "battery_depleted").sum()), 0)
    _d = _f[_f["mode"] == "dynamics"]
    check(f"turn-limit study {_s}: completed (count)", int(_d.mission_completed.sum()), N[f"{_t}DynCompletedN"])
    check(f"turn-limit study {_s}: battery exhausted", int((_d.status == "battery_depleted").sum()), N[f"{_t}DynBattery"])
    check(f"turn-limit study {_s}: battery exhausted before all sites", int(((_d.status == "battery_depleted") & ~_d.all_required_visited.astype(bool)).sum()), N[f"{_t}DynBatteryBeforeSites"])
    check(f"turn-limit study {_s}: zone contact", int((_d.status == "collision").sum()), N[f"{_t}DynContact"])
    check(f"turn-limit study {_s}: every failure is battery or zone contact or a missed site", int((~_d.mission_completed.astype(bool) & ~_d.status.isin(["battery_depleted", "collision"]) & _d.arrived.astype(bool) & _d.all_required_visited.astype(bool) & _d.order_ok.astype(bool)).sum()), 0)
from src.models.vehicle import get_vehicle
_fw, _qd = get_vehicle("long_range_fixed_wing"), get_vehicle("generic_quad_large")
check("fixed wing 22 m/s, 25 m acceptance, 3 m/s^2, 161 m", (_fw.v_cruise, _fw.acceptance_radius_m, _fw.max_lateral_accel, round(max(_fw.min_turn_radius_m, _fw.v_cruise ** 2 / _fw.max_lateral_accel))), (22.0, 25.0, 3.0, 161))
check("quadrotor 14 m/s, 4.5 m/s^2, 44 m", (_qd.v_cruise, _qd.max_lateral_accel, round(max(_qd.min_turn_radius_m, _qd.v_cruise ** 2 / _qd.max_lateral_accel))), (14.0, 4.5, 44))
check("usable battery 80% of capacity", (_fw.usable_fraction, _qd.usable_fraction), (0.8, 0.8))
from src.simulator import study as _study
check("site visited within 1.5 x acceptance radius", "1.5 * get_vehicle(vehicle).acceptance_radius_m" in inspect.getsource(_study), True)
_bm = [json.load(open(f))["metadata"] for f in sorted(glob.glob("benchmark/bengaluru/*.json"))]
check("Bengaluru tagged buildings", _bm[0]["n_buildings_total"] - _bm[0]["n_buildings_default_height"], N["geoBldTagged"])
check("Bengaluru band floor 20 m above ground", float(N["geoMinAgl"]), 20.0)
check("Bengaluru obstacles = tall buildings within reach", all(m_["n_obstacles"] <= m_["n_buildings_reaching_band"] for m_ in _bm), True)
_br = list(jl(os.path.join(_idx["bengaluru"]["dir"], "runs.jsonl")))
for _c, _k in (("C_prescriptive", "geoNCprescriptive"), ("G_direct_patch", "geoNGdirectpatch"), ("E_classical", "geoNEclassical")):
    check(f"Bengaluru {_c} solved (count)", sum(success(r) for r in _br if r["condition"] == _c), N[_k])
_sd = [s["metadata"]["distance_slack"] for s in syn if s["metadata"].get("distance_slack")]
_se = [s["metadata"]["energy_slack"] for s in syn if s["metadata"].get("energy_slack")]
check("synthetic distance slack range", (f"{min(_sd):.2f}", f"{max(_sd):.2f}"), (N["synDistSlackMin"], N["synDistSlackMax"]))
check("synthetic energy slack range", (f"{min(_se):.2f}", f"{max(_se):.2f}"), (N["synEnergySlackMin"], N["synEnergySlackMax"]))
check("easy airport missions have no energy budget", all(s["mission"].get("max_energy") is None for s in real if s["difficulty"] == "real_easy"), True)
check("Bengaluru uses the airport multipliers", ({round(m_["distance_slack"], 2) for m_ in _bm}, {round(m_["energy_slack"], 2) for m_ in _bm if m_.get("energy_slack")}), ({1.4, 1.2, 1.08}, {1.3, 1.12}))
check("oracle validation: benchmark missions = airport + synthetic", o["n_missions"] - 300, len(real) + len(syn))
from src.benchmark import feasibility as _fe
_src = inspect.getsource(_fe._assess)
check("oracle (vi) uses the same tolerance reduction", "rlb - m.position_tolerance * (2 * len(m.required_waypoints) + 1)" in _src, True)
check("oracle (v) adds the climb into the band", "max(0.0, lo - m.start_altitude)" in _src, True)
from src.models import terrain as _ter
check("terrain sampled at half a grid cell", "step or self.cell / 2" in inspect.getsource(_ter), True)
check("A4 paper as in the IEEE A4 template", "\\documentclass[conference,a4paper]{IEEEtran}" in TEX, True)

# ---- latency (camera-ready): recomputed from the raw call records, independently of scripts/latency_study.py ----
if "latCallMed" in N:
    import statistics as _stt
    _calls = [c["latency_s"] for r in jl("outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct/runs.jsonl") for it in (r.get("iterations") or []) for c in (it.get("calls") or []) if c.get("latency_s") is not None]
    check("static airport: number of timed calls", len(_calls), N["latCalls"])
    for _c, _k in (("C_full", "realCfullModelTime"), ("C_prescriptive", "realCprescriptiveModelTime")):
        _v = [sum(c.get("latency_s") or 0.0 for it in (r.get("iterations") or []) for c in (it.get("calls") or [])) for r in jl("outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct/runs.jsonl") if r["condition"] == _c and r["scenario_meta"]["feasibility"] == "FEASIBLE"]
        check(f"static airport {_c}: mean model time per mission", round(sum(_v) / len(_v), 6), round(N[_k], 6))
    check("static airport: median call latency", round(_stt.median(_calls), 1), round(N["latCallMed"], 1))
    for _d, _t in (("dyn-real_20261106-223312_3eda31", "R"), ("dyn-real_20261106-232701_338644", "S")):
        _rs = list(jl(f"outputs/raw/{_d}/runs.jsonl"))
        for _c, _k in (("C_prescriptive", "Pre"), ("C_full", "Full")):
            _lat = [sum(c.get("latency_s") or 0.0 for it in (r.get("iterations") or []) for c in (it.get("calls") or [])) for r in _rs if r["condition"] == _c]
            check(f"mid-flight {_t} {_c}: median model latency", round(_stt.median(_lat), 1), round(N[f"lat{_t}{_k}Med"], 1))
            check(f"mid-flight {_t} {_c}: solved cases evaluated", sum(success(r) for r in _rs if r["condition"] == _c), N[f"lat{_t}{_k}Solved"])
        _ver = [it["verification"]["verification_time_s"] for r in _rs for it in (r.get("iterations") or []) if it.get("verification") and it["verification"].get("verification_time_s") is not None]
        check(f"mid-flight {_t}: verifier at most {N['latVerMax']:.1f} ms", max(_ver) * 1e3 <= N["latVerMax"] + 1e-9, True)
    import csv as _csv
    _lc = list(_csv.DictReader(open("outputs/review_v14/latency/latency_cases.csv")))
    for _t, _set in (("R", "airport"), ("S", "synthetic")):
        for _c, _k in (("C_prescriptive", "Pre"), ("C_full", "Full"), ("G_direct_patch", "Gone"), ("E_classical", "VG")):
            _g = [x for x in _lc if x["set"] == _set and x["condition"] == _c]
            check(f"latency cases {_set} {_c}: still valid", sum(x["valid_from_true_position"] == "True" for x in _g), N[f"lat{_t}{_k}Valid"])
            check(f"latency cases {_set} {_c}: intrusion", sum(x["intrusion_during_latency"] == "True" for x in _g), N[f"lat{_t}{_k}Intr"])

# ---- band exits by flight phase: the re-run reproduces the earlier flight-dynamics flights exactly, and the split is recomputed from the raw columns ----
if "simBandTwentyAfterN" in N:
    for _m, _w in ((0, "Zero"), (10, "Ten"), (15, "Fifteen"), (20, "Twenty")):
        _new = {}
        for _f in glob.glob(f"outputs/review_v14/sim_reasons/m{_m}_*/executions.csv"):
            for _r in csv.DictReader(open(_f)):
                _new[(_r["run_id"], _r["wind"], _r["sim_seed"])] = _r
        _old = {(_r["run_id"], _r["wind"], _r["sim_seed"]): _r for _r in csv.DictReader(open(f"outputs/review_v12/simulation/real_margin{_m}/executions.csv"))}
        check(f"margin {_m}: same flights as the flight-dynamics study", set(_new) == set(_old), True)
        check(f"margin {_m}: identical L2 outcome for every flight", all(_new[k]["L2_executed_feasible"] == _old[k]["L2_executed_feasible"] for k in _old), True)
        check(f"margin {_m}: band exits after the first waypoint", sum(float(_r["band_violation_after_wp1_m"]) > 3.0 for _r in _new.values()), N[f"simBand{_w}AfterN"])
        check(f"margin {_m}: every L2 failure is a band exit (no budget, zone, battery or site failure)", all((_r["L2_executed_feasible"] == "True") or float(_r["band_violation_m"]) > 3.0 for _r in _new.values()), True)
        check(f"margin {_m}: no distance overrun", sum(_r["distance_budget_ok"] != "True" for _r in _new.values()), 0)

# ---- execution-aware verifier (Eq. 3): bounds recomputed from the calibration flights, the check and correction re-run from the raw plans,
#      the flight outcomes recounted from the per-flight table ----
for _set, _p in (("airport", "exAir"), ("synthetic", "exSyn")):
    if f"{_p}Plans" not in N:
        continue
    import numpy as _np
    from src.verifier.execution_aware import ExecBounds as _EB, verify_execution as _vx, repair_execution as _rx
    from src.models.schemas import Mission as _M, FlightPlan as _FP
    from src.benchmark.generator import load_scenarios as _ls
    _d = f"outputs/review_v15/execution_aware/{_set}"
    _cal = list(csv.DictReader(open(f"{_d}/calibration_flights.csv")))
    _vz = [float(r["max_vert_err_m"]) for r in _cal if r["max_vert_err_m"] not in ("", "None", "nan")]
    _vl = [float(r["max_lat_err_m"]) for r in _cal if r["max_lat_err_m"] not in ("", "None", "nan")]
    check(f"{_set}: e_z = p95 of the calibration flights", round(float(_np.quantile(_vz, 0.95)), 1), round(N[f"{_p}Ez"], 1))
    check(f"{_set}: e_xy = p95 of the calibration flights", round(float(_np.quantile(_vl, 0.95)), 1), round(N[f"{_p}Exy"], 1))
    check(f"{_set}: calibration flights use seeds 0-2 only", sorted({r["sim_seed"] for r in _cal}), ["0", "1", "2"])
    _bj = json.load(open(f"{_d}/bounds.json"))["bounds"]
    _b = _EB(**_bj)
    _cfg = {"airport": ("outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct", "benchmark/real", 1.0),
            "synthetic": ("outputs/raw/real_20261023-181728_55def8__plus-direct", "benchmark/generated", 20.0)}[_set]
    _ms = {x["scenario_id"]: x["mission"] for x in _ls(_cfg[1])}
    _rs = [r for r in jl(f"{_cfg[0]}/runs.jsonl") if r["condition"] in ("C_full", "C_prescriptive", "E_classical", "G_direct_patch") and r.get("seed") == 0
           and r.get("final_plan") and (r.get("final_verification") or {}).get("success") and r["metrics"].get("released") and r["scenario_id"] in _ms]
    check(f"{_set}: released plans", len(_rs), N[f"{_p}Plans"])
    _n_valid = _n_l1 = _n_l2 = _n_l3 = _n_rel = 0
    for r in _rs:
        _m, _pl = _M.from_dict(_ms[r["scenario_id"]]), _FP.from_dict(r["final_plan"])
        _e = _vx(_m, _pl, _b, _cfg[2])
        _n_valid += _e["valid"]; _n_l1 += _e["per_line"][1] > 0; _n_l2 += _e["per_line"][2] > 0; _n_l3 += _e["per_line"][3] > 0
        _x = _rx(_m, _pl, _b, _cfg[2])
        if _x["valid_exec"] and _x["valid_geom"]:
            _n_rel += 1
            assert verify(_m, _x["plan"]).success and _vx(_m, _x["plan"], _b, _cfg[2])["valid"]
    check(f"{_set}: Eq. 3 valid as released", _n_valid, N[f"{_p}EqValidN"])
    check(f"{_set}: Eq. 3 line 1 failures", _n_l1, N[f"{_p}LineOneN"])
    check(f"{_set}: Eq. 3 line 2 failures", _n_l2, N[f"{_p}ClearN"])
    check(f"{_set}: Eq. 3 line 3 failures", _n_l3, N[f"{_p}TurnN"])
    check(f"{_set}: corrected plans released (both verifiers)", _n_rel, N[f"{_p}RelN"])
    _fl = list(csv.DictReader(open(f"{_d}/flights.csv")))
    check(f"{_set}: test flights use seeds 3-5 only", sorted({r["sim_seed"] for r in _fl}), ["3", "4", "5"])
    for _v, _w in (("original", "Orig"), ("eq3", "Eq")):
        _g = [r for r in _fl if r["variant"] == _v]
        check(f"{_set} {_v}: flights", len(_g), N[f"{_p}{_w}Flights"])
        check(f"{_set} {_v}: within the band (3 m)", sum(float(r["band_violation_m"]) <= 3.0 for r in _g), round(N[f"{_p}{_w}Band"] * len(_g)))
        check(f"{_set} {_v}: completed", sum(r["mission_completed"] == "True" for r in _g), N[f"{_p}{_w}CompletedN"])
        check(f"{_set} {_v}: zone contact", sum(int(float(r["intrusion_zones"])) > 0 or r["collision"] == "True" for r in _g), N[f"{_p}{_w}ContactN"])

# ---- layered airspace: the set is rebuilt from the airport set and compared, the first plans are the stored ones, outcomes recounted ----
if "layN" in N:
    import importlib.util as _ilu, random as _rnd
    _spec = _ilu.spec_from_file_location("_bla", "scripts/build_layered_airspace.py"); _bla = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_bla)
    _rng = _rnd.Random(2027)
    _same = True
    for _f in sorted(glob.glob("benchmark/real/*.json")):
        _d = json.load(open(_f))
        _m = _d["mission"]
        _zs = []
        for _z in _m["no_fly_zones"]:
            _zs += _bla.layered_zones(_z, _m["min_altitude"], _m["max_altitude"], _rng)
        _ld = json.load(open(f"benchmark/layered/{_d['scenario_id'].replace('real_', 'lay_')}.json"))["mission"]["no_fly_zones"]
        _same &= [(_z["id"], _z["vertices"], _z.get("z_min")) for _z in _zs] == [(_z["id"], _z["vertices"], _z.get("z_min")) for _z in _ld]
    check("layered set rebuilt identically from the airport set", _same, True)
    _first = {r["scenario_id"]: r["initial_plan"] for r in jl("outputs/raw/real_20261025-194958_3b2644_seed0-only__plus-direct/runs.jsonl") if r["condition"] == "G_direct_patch" and r["seed"] == 0}
    _ok1 = 0
    for _f in sorted(glob.glob("benchmark/layered/*.json")):
        _d = json.load(open(_f))
        _M = Mission.from_dict(_d["mission"])
        _p = FlightPlan.from_dict(_first[_d["scenario_id"].replace("lay_", "real_")])
        _p.mission_id = _M.mission_id
        _ok1 += verify(_M, _p).success
    check("layered: stored first plans valid as they are", _ok1, N["layFirstValidN"])
    _below = 0
    for _f in sorted(glob.glob("benchmark/layered/*.json")):
        _d = json.load(open(_f)); _mm = _d["mission"]
        _fl = min(_z["z_min"] for _z in _mm["no_fly_zones"] if _z.get("z_min") is not None)
        _pp = _first[_d["scenario_id"].replace("lay_", "real_")]
        _below += max([_w["altitude"] for _w in _pp["waypoints"]] + [_pp["destination"]["altitude"]]) < _fl
    check("layered: all stored first plans fly below every shelf floor (as the paper states)", _below, N["layN"])
    _L = list(csv.DictReader(open("outputs/review_v15/layered/results.csv")))
    for _c, _k in (("G_direct_patch", "GOne"), ("E_classical", "VG"), ("F_astar", "Astar"), ("G_direct_full_witness", "GThree")):
        check(f"layered {_c}: successes", sum(r["success"] == "True" for r in _L if r["condition"] == _c), N[f"lay{_k}N"])
        check(f"layered {_c}: under a shelf", sum(r["under_shelf"] == "True" for r in _L if r["condition"] == _c), N[f"lay{_k}UnderN"])

print(f"{ok} checks passed, {len(bad)} failed")
for b in bad:
    print("  MISMATCH", b)
sys.exit(1 if bad else 0)
