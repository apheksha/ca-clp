"""Layered polygonal airspace (core from the surface, shelves with a floor) -- the verifier lets a plan pass under a shelf and not through it."""
import random, unittest, importlib.util
from src.models.schemas import NoFlyZone
from src.verifier.verifier import verify
from tests.helpers import mk_mission, mk_plan

_spec = importlib.util.spec_from_file_location("bla", "scripts/build_layered_airspace.py")
bla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bla)


class TestLayered(unittest.TestCase):
    def setUp(self):
        circle = {"id": "Z1", "kind": "circle", "center": [50, -15], "radius": 16.0, "description": "test airport"}
        self.zones = [NoFlyZone(**z).validate() for z in bla.layered_zones(circle, 40, 80, random.Random(1))]

    def test_structure(self):
        core, shelves = self.zones[0], self.zones[1:]
        self.assertTrue(core.z_min is None and core.z_max is None)
        self.assertEqual(len(shelves), 8)
        self.assertTrue(all(z.z_min == 60.0 and z.z_max is None for z in shelves))      # mid-band floor

    def test_under_but_not_through_a_shelf(self):
        m = mk_mission(no_fly_zones=self.zones, start_altitude=50)
        # the straight route at y = 0 passes 15 from the centre: inside the shelf footprint (out to 18-20), outside the core (<= 9.6)
        self.assertTrue(verify(m, mk_plan([("A", 30, 0, 50), ("B", 70, 0, 50)], dest=(100, 0, 50))).success)        # below the 60 m floor
        self.assertFalse(verify(m, mk_plan([("A", 30, 0, 70), ("B", 70, 0, 70)], dest=(100, 0, 70))).success)       # above it: inside the shelf


if __name__ == "__main__":
    unittest.main()
