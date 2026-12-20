import unittest

from imm import tick


class TestTick(unittest.TestCase):
    def test_ticks_per_second(self):
        self.assertEqual(tick.TICKS_PER_SECOND, 12600)

    def test_allowed_framerates(self):
        allowed = tick.allowed_framerates()
        self.assertEqual(allowed[0], 1)
        self.assertLessEqual(max(allowed), 511)
        # every entry divides 12600, and every divisor of 12600 <= 511 is present
        for f in allowed:
            self.assertEqual(12600 % f, 0)
        divisors = [i for i in range(1, 512) if 12600 % i == 0]
        self.assertEqual(list(allowed), divisors)
        self.assertIn(24, allowed)
        self.assertIn(30, allowed)
        self.assertIn(60, allowed)
        self.assertNotIn(23, allowed)

    def test_is_framerate_allowed(self):
        self.assertTrue(tick.is_framerate_allowed(24))
        self.assertTrue(tick.is_framerate_allowed(1))
        self.assertFalse(tick.is_framerate_allowed(23))
        self.assertFalse(tick.is_framerate_allowed(512))

    def test_from_frames(self):
        for fps in (24, 25, 30, 60):
            self.assertEqual(tick.from_frames(1, fps), 12600 // fps)
        self.assertEqual(tick.from_frames(24, 24), 12600)
        self.assertEqual(tick.from_frames(10, 25), 5040)
        with self.assertRaises(ValueError):
            tick.from_frames(1, 23)
        with self.assertRaises(ValueError):
            tick.from_frames(1, 0)

    def test_from_one_frame(self):
        self.assertEqual(tick.from_one_frame(24), 525)

    def test_from_seconds_truncation(self):
        self.assertEqual(tick.from_seconds(1.0), 12600)
        self.assertEqual(tick.from_seconds(0.5), 6300)
        # truncation toward zero like the C++ int64_t cast
        self.assertEqual(tick.from_seconds(1.0000001), 12600)
        self.assertEqual(tick.from_seconds(0.9999999), 12599)  # truncation
        self.assertEqual(tick.from_seconds(0.123456789), 1555)
        self.assertEqual(tick.from_seconds(-0.5), -6300)

    def test_to_seconds(self):
        self.assertEqual(tick.to_seconds(12600), 1.0)
        self.assertEqual(tick.to_seconds(525), 525 / 12600.0)

    def test_frame_conversions(self):
        t = tick.from_frames(7, 24)  # 3675
        self.assertEqual(tick.to_frames_floor(t, 24), 7)
        self.assertEqual(tick.to_frames_ceil(t, 24), 7)
        self.assertEqual(tick.to_frames_round(t, 24), 7)
        # non-exact: 1 tick at 24fps
        self.assertEqual(tick.to_frames_floor(1, 24), 0)
        self.assertEqual(tick.to_frames_ceil(1, 24), 1)
        self.assertEqual(tick.to_frames_round(1, 24), 0)
        self.assertEqual(tick.to_frames_round(263, 24), 1)  # 263*24 = 6312 > 6300
        with self.assertRaises(ValueError):
            tick.to_frames_floor(1, 23)


if __name__ == "__main__":
    unittest.main()
