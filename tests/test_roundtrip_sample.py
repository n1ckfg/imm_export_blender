import os
import unittest

import imm

SAMPLE = os.environ.get(
    "IMM_SAMPLE",
    os.path.join(os.path.expanduser("~"), "GitHub", "IMM", "exampleImmFiles",
                 "sample1.imm"))


@unittest.skipUnless(os.path.isfile(SAMPLE), f"sample file {SAMPLE} not available")
class TestSampleRoundtrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(SAMPLE, "rb") as f:
            cls.data = f.read()

    def test_validation_clean(self):
        self.assertEqual(imm.validate_bytes(self.data), [])

    def test_inspect(self):
        info = imm.inspect_bytes(self.data)
        self.assertEqual(info["version"], 0x00010001)
        self.assertEqual(len(info["restable"]), 38)
        self.assertEqual(len(info["layers"]), 75)
        self.assertEqual(info["initial_spawn_area"], "Root/NewSpawnArea0")

    def test_decode_counts(self):
        seq = imm.read_bytes(self.data)
        self.assertEqual(seq.get_num_layers(), 75)
        paint = [l for l in seq.all_layers() if l.type == imm.LayerType.PAINT]
        elems = sum(len(d.elements) for l in paint for d in l.impl.drawings)
        pts = sum(len(e.points) for l in paint for d in l.impl.drawings
                  for e in d.elements)
        self.assertEqual(elems, 1171)
        self.assertEqual(pts, 58405)

    def test_first_paint_point_dc_guard(self):
        """The DC value of the first point must decode to a sane position
        (inside the element bbox derived from corner + biggestStroke)."""
        seq = imm.read_bytes(self.data)
        layer = seq.get_layer(9)
        el = layer.impl.drawings[0].elements[0]
        (mn, mx) = el.compute_bbox()
        p0 = el.points[0]
        for c in range(3):
            self.assertGreaterEqual(p0.pos[c], mn[c] - 1e-4)
            self.assertLessEqual(p0.pos[c], mx[c] + 1e-4)
        # the stored biggest stroke must match the recomputed one
        self.assertAlmostEqual(layer.impl.drawings[0].find_biggest_stroke(),
                               11.948871612548828, delta=1e-3)

    def test_full_roundtrip(self):
        seq = imm.read_bytes(self.data)
        out = imm.export_to_memory(seq)
        # re-read and compare structure
        back = imm.read_bytes(out)
        self.assertEqual(back.get_num_layers(), 75)
        self.assertEqual(imm.validate_bytes(out), [])
        # paints must keep their element/point counts exactly
        for a, b in zip(seq.all_layers(), back.all_layers()):
            self.assertEqual(a.name, b.name)
            if a.type == imm.LayerType.PAINT:
                ea = [len(e.points) for d in a.impl.drawings for e in d.elements]
                eb = [len(e.points) for d in b.impl.drawings for e in d.elements]
                self.assertEqual(ea, eb, f"point counts differ for {a.name}")


if __name__ == "__main__":
    unittest.main()
