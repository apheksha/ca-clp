"""Execution-aware verification: Eq. (3) of the paper.

The geometric verifier (verifier.py) checks the planned polyline. A vehicle flies a different path: it tracks the plan with vertical and lateral error, it climbs
from the ground into the altitude band, and it cannot turn more sharply than its turn radius. This module adds, as verifier constraints,

  (1) band with margin   h_l + e_z <= h(q) <= h_u - e_z   for every point q of the planned path at path distance s(q) >= s_c,
                         s_c = (h_l + e_z - h_0) / gamma_c   (the climb distance at the climb gradient gamma_c the plan may ask of the vehicle),
                         so the climb into the band is verified instead of exempt;
  (2) clearance          dist(sigma~_i, Z_j) >= e_xy for every leg and zone, where sigma~ is the path with every corner at a non-required waypoint replaced by
                         an arc of radius R (the path the simulator's fly-by smoothing follows), zones taken at the leg's altitudes +- e_z;
  (3) turns              R tan(theta_i/2) + R tan(theta_{i+1}/2) <= |sigma_i| on every leg (the corner arcs fit; theta = 0 at required sites, which are flown
                         over, and at START and DEST).

e_z and e_xy are bounds on vertical and lateral tracking error, measured in simulation (calibration flights, see scripts/execution_aware_study.py); R is the
vehicle's effective turn radius max(min_turn_radius, v_cruise^2 / a_lat). Like the geometric verifier, every violation carries evidence and a prescriptive hint,
and `repair_execution` applies the corrections without any model call. Distances are in metres; plans are in map units (`unit_m` metres per unit).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict
from src.models.schemas import Mission, FlightPlan, Waypoint

BAND_MARGIN, BAND_NARROW, CLIMB = "EXEC_BAND_MARGIN", "EXEC_BAND_TOO_NARROW", "EXEC_CLIMB"
CLEARANCE, TURN_FIT = "EXEC_CLEARANCE", "EXEC_TURN_FIT"
LINE = {BAND_MARGIN: 1, BAND_NARROW: 1, CLIMB: 1, CLEARANCE: 2, TURN_FIT: 3}
HINTS = {
    BAND_MARGIN: "Move the waypoint altitude into the band shrunk by the vertical tracking bound e_z.",
    BAND_NARROW: "The band is narrower than twice the vertical tracking bound: no altitude is execution-safe.",
    CLIMB: "Climb into the band at the start: insert a climb waypoint on the first leg where the vehicle reaches the cruise altitude.",
    CLEARANCE: "Keep every leg (with its corner arcs) e_xy away from the zone: re-plan around the zone grown by e_xy.",
    TURN_FIT: "The corner arcs do not fit on this leg: lengthen the leg or reduce the heading changes at its ends.",
}


@dataclass
class ExecBounds:
    e_z: float              # m, vertical tracking-error bound
    e_xy: float             # m, lateral tracking-error bound
    R: float                # m, effective turn radius
    climb_gradient: float   # climb gradient the plan may ask of the vehicle (fraction of v_climb_max / v_cruise)
    site_tol_m: float       # m, a required site counts as visited within this distance

    @staticmethod
    def for_vehicle(veh, e_z: float, e_xy: float, climb_fraction: float = 0.5, site_tol_m: float | None = None) -> "ExecBounds":
        R = max(veh.min_turn_radius_m, veh.v_cruise ** 2 / veh.max_lateral_accel)
        tol = site_tol_m if site_tol_m is not None else max(1.5 * veh.acceptance_radius_m, 5.0)
        return ExecBounds(e_z, e_xy, R, climb_fraction * veh.v_climb_max / veh.v_cruise, tol)

    def to_dict(self):
        return asdict(self)


def _nodes(mission: Mission, plan: FlightPlan, u: float):
    """[(id, (x_m, y_m, h_m))] from START to DEST"""
    out = [("START", (mission.start[0] * u, mission.start[1] * u, mission.start_altitude))]
    out += [(w.id, (w.x * u, w.y * u, w.altitude)) for w in plan.ordered()]
    d = plan.destination
    out.append(("DEST", (d.x * u, d.y * u, d.altitude)))
    return out


def _heading_change(a, p, b) -> float:
    l1, l2 = math.dist(a[:2], p[:2]), math.dist(p[:2], b[:2])
    if l1 < 1e-9 or l2 < 1e-9:
        return 0.0
    c = ((p[0] - a[0]) * (b[0] - p[0]) + (p[1] - a[1]) * (b[1] - p[1])) / (l1 * l2)
    return math.acos(max(-1.0, min(1.0, c)))


def _seg_zone_dist_m(a, b, z, u: float) -> float:
    """horizontal distance (m) between segment a-b (metres) and zone z (map units); 0 when they intersect"""
    from src.utils import geometry as G
    A, B = (a[0] / u, a[1] / u), (b[0] / u, b[1] / u)
    if z.kind == "circle":
        q = G.closest_on_segment(z.centroid(), A, B)[0]
        return max(0.0, math.dist(q, z.centroid()) - z.radius) * u
    V = z._verts()
    if G.point_in_polygon(A, V) != "outside" or G.point_in_polygon(B, V) != "outside":
        return 0.0
    best = float("inf")
    for i in range(len(V)):
        c, d = V[i], V[(i + 1) % len(V)]
        if G.segments_intersect(A, B, c, d):
            return 0.0
        best = min(best, math.dist(A, G.closest_on_segment(A, c, d)[0]), math.dist(B, G.closest_on_segment(B, c, d)[0]),
                   math.dist(c, G.closest_on_segment(c, A, B)[0]), math.dist(d, G.closest_on_segment(d, A, B)[0]))
    return best * u


def flown_reference(mission: Mission, plan: FlightPlan, b: ExecBounds, u: float):
    """sigma~: the planned path with every non-required corner replaced by an arc of radius R (the simulator's own fillet construction)"""
    from src.simulator.sim import _fillet_path
    return _fillet_path(_nodes(mission, plan, u), b.R, {r.id for r in mission.required_waypoints}, [], 0.0)


def verify_execution(mission: Mission, plan: FlightPlan, b: ExecBounds, u: float = 1.0) -> dict:
    nodes = _nodes(mission, plan, u)
    req = {r.id for r in mission.required_waypoints}
    viol = []

    def add(t, where, value, required, evidence):
        viol.append({"type": t, "line": LINE[t], "where": where, "value": value, "required": required, "evidence": evidence, "hint": HINTS[t]})

    # (1) band with margin, climb verified
    if mission.is_active("altitude"):
        lo, hi = mission.min_altitude + b.e_z, mission.max_altitude - b.e_z
        if lo > hi + 1e-9:
            add(BAND_NARROW, "mission", round(mission.max_altitude - mission.min_altitude, 2), f">= {2 * b.e_z:.1f} m", {"band": [mission.min_altitude, mission.max_altitude]})
        else:
            for nid, p in nodes[1:]:
                if p[2] < lo - 1e-6 or p[2] > hi + 1e-6:
                    add(BAND_MARGIN, f"waypoint {nid}", round(p[2], 2), f"[{lo:.1f}, {hi:.1f}] m", {"margin_band": [round(lo, 2), round(hi, 2)]})
            h0 = nodes[0][1][2]
            if h0 < lo:
                s_c = (lo - h0) / b.climb_gradient
                s, reach = 0.0, None                         # path distance at which the planned profile first reaches lo
                for (_, p), (_, q) in zip(nodes, nodes[1:]):
                    L = math.dist(p[:2], q[:2])
                    if q[2] >= lo - 1e-6 and p[2] < lo:
                        reach = s + (L * (lo - p[2]) / (q[2] - p[2]) if q[2] > p[2] else 0.0)
                        break
                    s += L
                if reach is None or reach > s_c + 1e-6:
                    add(CLIMB, "first leg", None if reach is None else round(reach, 1), f"<= s_c = {s_c:.1f} m",
                        {"s_c_m": round(s_c, 1), "reaches_margin_band_at_m": None if reach is None else round(reach, 1)})
    # (2) clearance of the arc-smoothed path
    zones = mission.no_fly_zones if mission.is_active("no_fly_zone") else []
    if zones and b.e_xy > 0:
        ref = flown_reference(mission, plan, b, u)
        worst = {}
        for (_, p), (_, q) in zip(ref, ref[1:]):
            zlo, zhi = min(p[2], q[2]) - b.e_z, max(p[2], q[2]) + b.e_z
            for z in zones:
                if not z.vertical_overlap(zlo, zhi):
                    continue
                d = _seg_zone_dist_m(p, q, z, u)
                if d < b.e_xy - 1e-6 and d < worst.get(z.id, float("inf")):
                    worst[z.id] = d
        for zid, d in worst.items():
            add(CLEARANCE, f"zone {zid}", round(d, 2), f">= e_xy = {b.e_xy:.1f} m", {"min_distance_m": round(d, 2)})
    # (3) turns
    th = [0.0] * len(nodes)
    for i in range(1, len(nodes) - 1):
        th[i] = _heading_change(nodes[i - 1][1], nodes[i][1], nodes[i + 1][1])
    tang = [0.0 if (nodes[i][0] in req or i in (0, len(nodes) - 1)) else (math.inf if th[i] > math.pi - 1e-6 else b.R * math.tan(th[i] / 2))
            for i in range(len(nodes))]
    for i in range(len(nodes) - 1):
        L = math.dist(nodes[i][1][:2], nodes[i + 1][1][:2])
        if tang[i] + tang[i + 1] > L + 1e-6:
            add(TURN_FIT, f"leg {nodes[i][0]}->{nodes[i + 1][0]}", round(L, 1), f">= {tang[i] + tang[i + 1]:.1f} m", {"tangent_lengths_m": [round(tang[i], 1), round(tang[i + 1], 1)]})
    lines = {k: sum(v["line"] == k for v in viol) for k in (1, 2, 3)}
    return {"valid": not viol, "violations": viol, "per_line": lines, "types": sorted({v["type"] for v in viol})}


# ---------------------------------------------------------------- deterministic corrections (no model calls) -------------------------------------------------
def _plan_from_nodes(plan: FlightPlan, nodes, u: float) -> FlightPlan:
    wps = []
    for k, (nid, p) in enumerate(nodes[1:-1], 1):
        wps.append(Waypoint(nid, p[0] / u, p[1] / u, p[2], k))
    d = nodes[-1][1]
    return FlightPlan(plan.mission_id, wps, Waypoint(plan.destination.id, d[0] / u, d[1] / u, d[2], len(wps) + 1)).validate()


def _lift(mission: Mission, nodes, e_z: float):
    lo, hi = mission.min_altitude + e_z, mission.max_altitude - e_z
    if lo > hi:
        return nodes
    return [nodes[0]] + [(nid, (p[0], p[1], min(max(p[2], lo), hi))) for nid, p in nodes[1:]]


def _climb_waypoint(mission: Mission, nodes, b: ExecBounds):
    """Insert a waypoint on the first leg where a climb at gradient gamma_c from h_0 reaches the first waypoint's altitude."""
    (s_id, S), (n1, P1) = nodes[0], nodes[1]
    L = math.dist(S[:2], P1[:2])
    if P1[2] <= S[2] or L < 1e-9:
        return nodes
    d = (P1[2] - S[2]) / b.climb_gradient
    if d >= L - 1.0:
        return nodes                        # the first leg is too short: the climb uses the whole leg (reported by verify_execution if s_c is exceeded)
    t = d / L
    C = (S[0] + t * (P1[0] - S[0]), S[1] + t * (P1[1] - S[1]), P1[2])
    return [nodes[0], ("CLIMB", C)] + nodes[1:]


def repair_execution(mission: Mission, plan: FlightPlan, b: ExecBounds, u: float = 1.0, replan: bool = True) -> dict:
    """Apply the corrections for (1)-(3); re-plan around grown zones (visibility-graph planner, as fallback G3) when clearance (2) fails.
    Returns {"plan", "valid_exec", "valid_geom", "steps", "exec"}; the plan is released only if BOTH verifiers accept it."""
    from src.verifier.verifier import verify
    steps = []

    def correct(p):
        nodes = _nodes(mission, p, u)
        nodes2 = _lift(mission, nodes, b.e_z)
        if nodes2 != nodes:
            steps.append("lift")
        nodes3 = nodes2
        nodes4 = _climb_waypoint(mission, nodes3, b)
        if len(nodes4) != len(nodes3):
            steps.append("climb")
        return _plan_from_nodes(p, nodes4, u)

    cur = correct(plan)
    ex = verify_execution(mission, cur, b, u)
    if replan and any(v["type"] == CLEARANCE for v in ex["violations"]):
        from src.benchmark.feasibility import assess
        f = assess(mission, edge_clearance=b.e_xy / u)
        if f.status == "FEASIBLE" and f.witness_plan is not None:
            steps.append("replan")
            cur = correct(f.witness_plan)
            ex = verify_execution(mission, cur, b, u)
    g = verify(mission, cur)
    return {"plan": cur, "valid_exec": ex["valid"], "valid_geom": bool(g.success), "steps": steps, "exec": ex,
            "geom_violation_types": sorted({v.type for v in g.violations} | {v.type for v in g.preservation_violations})}
