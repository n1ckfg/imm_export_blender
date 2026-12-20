import unittest

import numpy as np

from imm import compression as C


class TestQuantize(unittest.TestCase):
    def test_bits_values(self):
        self.assertEqual(C.bits8(0.0), 0)
        self.assertEqual(C.bits8(1.0), 255)
        self.assertEqual(C.bits10(1.0), 1023)
        self.assertEqual(C.bits12(1.0), 4095)
        self.assertEqual(C.bits15(1.0), 32767)
        self.assertEqual(C.bits8(0.5), int(0.5 + 127.5))
        # C truncation semantics
        self.assertEqual(C.bits8(0.2), int(0.5 + 51.0))  # 51.5 -> 51

    def test_roundtrip(self):
        for v in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            self.assertAlmostEqual(C.ibits8(C.bits8(v)), v, delta=1.5 / 255)
            self.assertAlmostEqual(C.ibits10(C.bits10(v)), v, delta=1.5 / 1023)
            self.assertAlmostEqual(C.ibits15(C.bits15(v)), v, delta=1.5 / 32767)

    def test_vec_helpers(self):
        q = C.bits15_vec3((0.0, 0.5, 1.0))
        self.assertEqual(q, (0, 16384, 32767))
        q = C.bits10_vec3((0.0, 0.5, 1.0))
        self.assertEqual(q, (0, 512, 1023))


class TestZigZag(unittest.TestCase):
    def test_mapping(self):
        pairs = [(0, 0), (1, 1), (-1, 2), (2, 3), (-2, 4), (3, 5), (-3, 6)]
        for v, z in pairs:
            self.assertEqual(C.encode_signed(v), z)
            self.assertEqual(C.decode_signed(z), v)


class TestPredictors(unittest.TestCase):
    def test_size1_roundtrip(self):
        import random
        rng = random.Random(7)
        e, d = C.Size1Order1(), C.Size1Order1()
        for _ in range(200):
            q = rng.randint(0, 60000)
            self.assertEqual(d.decode(e.encode(q)), q)
            self.assertEqual(e.prev, d.prev)
            self.assertEqual(e.m_num, d.m_num)

    def test_size1_first_sample_raw(self):
        e = C.Size1Order1()
        self.assertEqual(e.encode(4242), 4242)  # raw on first call
        self.assertEqual(e.encode(4300), C.encode_signed(4300 - 4242))

    def test_size1_reset(self):
        e = C.Size1Order1()
        e.encode(100)
        e.encode(200)
        e.reset(12345)
        self.assertEqual(e.m_num, 1)
        self.assertEqual(e.encode(13000), C.encode_signed(13000 - 12345))

    def test_size2_roundtrip(self):
        import random
        rng = random.Random(11)
        e, d = C.Size2Order1(), C.Size2Order1()
        for _ in range(200):
            q = (rng.randint(0, 60000), rng.randint(0, 60000))
            self.assertEqual(d.decode(e.encode(q)), q)

    def test_size3_order1_roundtrip(self):
        import random
        rng = random.Random(13)
        e, d = C.Size3Order1(), C.Size3Order1()
        for _ in range(200):
            q = tuple(rng.randint(0, 60000) for _ in range(3))
            self.assertEqual(d.decode(e.encode(q)), q)

    def test_size3_order2_roundtrip(self):
        import random
        rng = random.Random(17)
        e, d = C.Size3Order2(), C.Size3Order2()
        for _ in range(200):
            q = tuple(rng.randint(0, 60000) for _ in range(3))
            self.assertEqual(d.decode(e.encode(q)), q)

    def test_size3_order2_reset_prev2_zero(self):
        e = C.Size3Order2()
        e.encode((1, 1, 1))
        e.encode((10, 10, 10))
        e.encode((30, 30, 30))
        e.reset((5, 6, 7))
        self.assertEqual(e.prev2, (0, 0, 0))
        self.assertEqual(e.prev, (5, 6, 7))
        # next encode predicts prev (order-1 behaviour at mNum==2)
        s = e.encode((9, 9, 9))
        self.assertEqual(s, tuple(C.encode_signed(9 - v) for v in (5, 6, 7)))


class TestPolar(unittest.TestCase):
    def test_roundtrip(self):
        import math
        for _ in range(200):
            theta = 6.2831853 * ((_ * 2654435761) % 1000) / 1000.0
            phi = 3.1415926 * ((_ * 40503) % 997) / 997.0
            v = (math.sin(phi) * math.cos(theta), math.cos(phi),
                 math.sin(phi) * math.sin(theta))
            pv = C.polar(v)
            iv = C.ipolar(pv)
            # angle between original and recovered
            dot = sum(a * b for a, b in zip(v, iv))
            self.assertGreater(dot, 0.9999)

    def test_polar_range(self):
        v = C.polar((0.0, 1.0, 0.0))  # straight up
        self.assertAlmostEqual(v[0], 0.5, delta=1e-6)
        self.assertAlmostEqual(v[1], 0.0, delta=1e-6)
        v = C.polar((0.0, -1.0, 0.0))
        self.assertAlmostEqual(v[1], 1.0, delta=1e-6)


class TestInterlace(unittest.TestCase):
    def test_roundtrip_8(self):
        import random
        rng = random.Random(3)
        for (pts, ch, bits) in [(1, 1, 8), (7, 1, 4), (5, 4, 8), (33, 1, 8)]:
            data = [rng.randint(0, (1 << bits) - 1) for _ in range(pts * ch)]
            packed = C.interlace8(data, pts, ch, bits)
            back = C.deinterlace8(packed, pts, ch, bits)
            self.assertEqual(list(back), data, (pts, ch, bits))

    def test_roundtrip_16(self):
        import random
        rng = random.Random(5)
        for (pts, ch, bits) in [(1, 3, 16), (33, 1, 9), (64, 2, 16), (257, 1, 16), (13, 2, 11)]:
            data = [rng.randint(0, (1 << bits) - 1) for _ in range(pts * ch)]
            packed = C.interlace16(data, pts, ch, bits)
            back = C.deinterlace16(packed, pts, ch, bits)
            self.assertEqual(list(back), data, (pts, ch, bits))

    def test_trailing_zero_stripping(self):
        self.assertEqual(C.interlace16([0] * 300, 100, 3, 16), b"")
        self.assertEqual(C.interlace8([0] * 300, 100, 3, 8), b"")
        # high bits only -> bytes after first are zero-stripped
        packed = C.interlace16([0x8000] * 8, 8, 1, 16)
        # only the last byte plane carries bits -> everything before is zero
        # but trailing (not leading) zeros are stripped, so length is 16
        self.assertEqual(len(packed), 16)
        self.assertEqual(packed[-1], 0xFF)
        self.assertEqual(bytes(packed[:-1]), bytes(15))

    def test_numpy_and_reference_agree(self):
        import random
        rng = random.Random(23)
        for (pts, ch, bits) in [(5, 3, 16), (17, 2, 11), (64, 1, 16)]:
            data = [rng.randint(0, (1 << bits) - 1) for _ in range(pts * ch)]
            self.assertEqual(C.interlace16(data, pts, ch, bits),
                             C.interlace_reference(data, pts, ch, bits))
            packed = C.interlace16(data, pts, ch, bits)
            self.assertEqual(list(C.deinterlace16(packed, pts, ch, bits)),
                             list(C.deinterlace_reference(packed, pts, ch, bits)))

    def test_empty(self):
        self.assertEqual(C.interlace16([], 0, 3, 16), b"")
        self.assertEqual(list(C.deinterlace16(b"", 4, 3, 16)), [0] * 12)


if __name__ == "__main__":
    unittest.main()
