"""Execution-aware verifier (Eq. 3) and its deterministic corrections."""
import unittest
from src.models.schemas import NoFlyZone
from src.verifier.execution_aware import ExecBounds, verify_execution, repair_execution, BAND_MARGIN, CLIMB, CLEARANCE, TURN_FIT, BAND_NARROW
from src.verifier.verifier import verify
from tests.helpers import mk_mission, mk_plan, GOOD

# map unit = 10 m: the mission spans 1000 m, band 40-80 m
U = 10.0
B = ExecBounds(e_z=5.0, e_xy=30.0, R=20.0, climb_gradient=0.2, site_tol_m=10.0)


class TestEq3(unittest.TestCase):
    def test_band_margin_and_climb(self):
        m = mk_mission(start_altitude=0)
        ex = verify_execution(m, mk_plan([("A", 30, 0, 40), ("B", 70, 0, 60)]), B, U)
        types = {v["type"] for v in ex["violations"]}
        self.assertIn(BAND_MARGIN, types)          # A at the floor: inside the band, outside the margin band
        self.assertIn(CLIMB, types)                # the planned ramp reaches 45 m only near A (300 m), s_c = 45/0.2 = 225 m
        self.assertTrue(verify(m, mk_plan([("A", 30, 0, 40), ("B", 70, 0, 60)])).success)   # the geometric verifier accepts it

    def test_band_too_narrow(self):
        m = mk_mission(min_altitude=40, max_altitude=48)
        ex = verify_execution(m, mk_plan(GOOD, dest=(100, 0, 44)), B, U)
        self.assertIn(BAND_NARROW, ex["types"])

    def test_clearance_uses_flown_reference(self):
        z = NoFlyZone("Z1", "circle", center=[50, 4], radius=2.0)          # 20 m from the straight route: clear geometrically, inside e_xy = 30 m
        m = mk_mission(no_fly_zones=[z], start_altitude=60)
        p = mk_plan(GOOD)
        self.assertTrue(verify(m, p).success)
        ex = verify_execution(m, p, B, U)
        self.assertIn(CLEARANCE, ex["types"])
        self.assertAlmostEqual(ex["violations"][0]["evidence"]["min_distance_m"], 20.0, places=3)

    def test_turn_fit(self):
        m = mk_mission(required_waypoints=[], ordering=[], start_altitude=60, max_distance=400)
        # a zig-zag of non-required corners 20 m apart with 90 deg turns: arcs of R = 20 m need 2 x 20 m on a 20 m leg
        p = mk_plan([("W1", 50, 0, 60), ("W2", 50, 2, 60), ("W3", 52, 2, 60)], dest=(100, 2, 60))
        ex = verify_execution(m, p, B, U)
        self.assertIn(TURN_FIT, ex["types"])

    def test_repair_releases_only_if_both_verifiers_accept(self):
        m = mk_mission(start_altitude=0)
        rr = repair_execution(m, mk_plan([("A", 30, 0, 40), ("B", 70, 0, 60)]), B, U)
        self.assertTrue(rr["valid_exec"] and rr["valid_geom"])
        self.assertIn("lift", rr["steps"])
        self.assertIn("climb", rr["steps"])
        alts = [w.altitude for w in rr["plan"].ordered()]
        self.assertTrue(all(45 - 1e-9 <= h <= 75 + 1e-9 for h in alts))

    def test_repair_replans_around_grown_zone(self):
        z = NoFlyZone("Z1", "circle", center=[50, 4], radius=2.0)
        m = mk_mission(no_fly_zones=[z], start_altitude=60, max_distance=200)
        rr = repair_execution(m, mk_plan(GOOD), B, U)
        self.assertIn("replan", rr["steps"])
        self.assertTrue(rr["valid_geom"])
        self.assertTrue(rr["valid_exec"], rr["exec"]["violations"])


if __name__ == "__main__":
    unittest.main()
