#!/usr/bin/env python
"""Layered polygonal airspace set (answers the reviewer's point on generalizability beyond modeled circles).

Each airport-anchored mission keeps its start, sites, destination, altitude band and budgets; every circular airport zone (radius r) is replaced by a
layered structure shaped like controlled airspace around an airport:
  * core   : an irregular 10-gon (vertex radii 0.85-1.0 x 0.6 r), from the surface up, unbounded (a control zone);
  * shelves: 8 convex sectors from the core out to 1.25 r (outer vertex radii 0.9-1.0 x 1.25 r), with a FLOOR in the middle of the altitude band
             (rounded to 5 m) and no ceiling: flight below the floor is allowed, as under a terminal-area shelf.
So the airspace is polygonal, layered in altitude, smaller than the circle near the surface and larger above the shelf floor. Fixed seed.

  python scripts/build_layered_airspace.py   ->  benchmark/layered/*.json"""
import glob, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.schemas import Mission
from src.benchmark.feasibility import assess

OUT = "benchmark/layered"
CORE, SHELF, N_CORE, N_SECT = 0.6, 1.25, 10, 8


def layered_zones(z, lo, hi, rng):
    cx, cy = z["center"]
    r = z["radius"]
    rc = CORE * r
    core = [[cx + rc * rng.uniform(0.85, 1.0) * math.cos(2 * math.pi * k / N_CORE), cy + rc * rng.uniform(0.85, 1.0) * math.sin(2 * math.pi * k / N_CORE)]
            for k in range(N_CORE)]
    floor = round((lo + 0.5 * (hi - lo)) / 5.0) * 5.0
    out = [{"id": f"{z['id']}C", "kind": "polygon", "vertices": [[round(x, 1), round(y, 1)] for x, y in core], "category": "nfz",
            "description": f"{z.get('description', '')} -- layered: core, surface to unlimited"}]
    rin = 0.85 * rc * math.cos(math.pi / N_SECT)          # inner chord inside the core: shelves and core overlap, no gap
    for s in range(N_SECT):
        a0, a1 = 2 * math.pi * s / N_SECT, 2 * math.pi * (s + 1) / N_SECT
        ro = [SHELF * r * rng.uniform(0.9, 1.0) for _ in range(3)]
        angs = [a0, (a0 + a1) / 2, a1]
        verts = [[cx + rin * math.cos(a0), cy + rin * math.sin(a0)]]
        verts += [[cx + ro[k] * math.cos(angs[k]), cy + ro[k] * math.sin(angs[k])] for k in range(3)]
        verts += [[cx + rin * math.cos(a1), cy + rin * math.sin(a1)]]
        out.append({"id": f"{z['id']}S{s + 1}", "kind": "polygon", "vertices": [[round(x, 1), round(y, 1)] for x, y in verts], "category": "nfz",
                    "z_min": floor, "z_max": None, "description": f"{z.get('description', '')} -- layered: shelf, floor {floor:g} m"})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(2027)
    n, stats = 0, {}
    for f in sorted(glob.glob("benchmark/real/*.json")):
        d = json.load(open(f))
        m = d["mission"]
        if any(z["kind"] != "circle" for z in m["no_fly_zones"]):
            continue
        zones = []
        for z in m["no_fly_zones"]:
            zones += layered_zones(z, m["min_altitude"], m["max_altitude"], rng)
        mm = {**m, "mission_id": m["mission_id"].replace("real_", "lay_"), "no_fly_zones": zones}
        M = Mission.from_dict(mm)
        fz = assess(M)
        sid = d["scenario_id"].replace("real_", "lay_")
        meta = {**d["metadata"], "source": "layered from " + d["scenario_id"], "feasibility": fz.status,
                "witness_distance": fz.witness_distance, "layered": {"core": CORE, "shelf": SHELF, "n_core": N_CORE, "n_sectors": N_SECT, "seed": 2027}}
        json.dump({"scenario_id": sid, "difficulty": d.get("difficulty"), "mission": M.to_dict(), "metadata": meta}, open(os.path.join(OUT, sid + ".json"), "w"), indent=1)
        stats[fz.status] = stats.get(fz.status, 0) + 1
        n += 1
    print(f"{n} layered missions -> {OUT}: {stats}")


if __name__ == "__main__":
    main()
