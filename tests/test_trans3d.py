import math
import random
import unittest

import numpy as np

from imm.trans3d import (Flip3, Quat, Trans3d, flip_vector, get_rotation_q,
                       mat3x3d_rotate, quat_rotate)


def rand_quat(rng):
    q = Quat(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1),
             rng.uniform(-1, 1))
    return q.normalized()


def rand_trans(rng):
    return Trans3d(rand_quat(rng), rng.uniform(0.2, 4.0), rng.choice([0, 1, 2, 3]),
                   (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-5, 5)))


def close_quat(a: Quat, b: Quat, tol=1e-9):
    # quaternions q and -q represent the same rotation
    d1 = sum(abs(x - y) for x, y in zip(a.as_tuple(), b.as_tuple()))
    d2 = sum(abs(x + y) for x, y in zip(a.as_tuple(), b.as_tuple()))
    return min(d1, d2) <= tol


class TestQuat(unittest.TestCase):
    def test_identity(self):
        q = Quat.identity()
        v = (0.3, -0.7, 1.1)
        self.assertEqual(q.rotate_vector(v), v)

    def test_normalize(self):
        q = Quat(3, 4, 5, 6).normalized()
        self.assertAlmostEqual(sum(x * x for x in q.as_tuple()), 1.0, delta=1e-12)

    def test_invert(self):
        q = Quat(0.1, 0.2, 0.3, 0.9).normalized()
        v = (1.0, -2.0, 0.5)
        r = q.rotate_vector(v)
        back = q.invert().rotate_vector(r)
        for a, b in zip(v, back):
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_rotate_matches_matrix(self):
        rng = random.Random(1)
        for _ in range(50):
            q = rand_quat(rng)
            m = mat3x3d_rotate(q)
            v = np.array([rng.uniform(-2, 2) for _ in range(3)])
            r1 = np.array(q.rotate_vector(v))
            r2 = m @ v
            self.assertTrue(np.allclose(r1, r2, atol=1e-12))


class TestFlip(unittest.TestCase):
    def test_flip_vectors(self):
        self.assertEqual(flip_vector(Flip3.N), (1.0, 1.0, 1.0))
        self.assertEqual(flip_vector(Flip3.X), (-1.0, 1.0, 1.0))
        self.assertEqual(flip_vector(Flip3.Y), (1.0, -1.0, 1.0))
        self.assertEqual(flip_vector(Flip3.Z), (1.0, 1.0, -1.0))

    def test_quat_flip_conjugation(self):
        q = Quat(0.1, 0.2, 0.3, 0.9)  # component signs, no normalization
        qx = q * Flip3.X
        self.assertEqual((qx.x, qx.y, qx.z, qx.w), (0.1, -0.2, -0.3, 0.9))
        qn = q * Flip3.N
        self.assertEqual(qn.as_tuple(), q.as_tuple())


class TestTrans3d(unittest.TestCase):
    def test_identity(self):
        t = Trans3d.identity()
        self.assertEqual(t.rotation, Quat.identity())
        self.assertEqual(t.scale, 1.0)
        self.assertEqual(t.flip, Flip3.N)
        self.assertEqual(t.translation, (0.0, 0.0, 0.0))
        v = (1.0, 2.0, 3.0)
        self.assertEqual(t.apply(v), v)
        self.assertTrue(np.allclose(t.to_matrix(), np.identity(4)))

    def test_translation_scale(self):
        t = Trans3d.translate((1.0, 2.0, 3.0))
        self.assertEqual(t.apply((0.0, 0.0, 0.0)), (1.0, 2.0, 3.0))
        s = Trans3d.uniform_scale(2.0)
        self.assertEqual(s.apply((1.0, 1.0, 1.0)), (2.0, 2.0, 2.0))
        r = Trans3d.from_axis_angle((0.0, 0.0, 1.0), math.pi / 2)
        p = r.apply((1.0, 0.0, 0.0))
        self.assertAlmostEqual(p[0], 0.0, delta=1e-12)
        self.assertAlmostEqual(p[1], 1.0, delta=1e-12)

    def test_flip_apply(self):
        fx = Trans3d.flip_x()
        self.assertEqual(fx.apply((1.0, 2.0, 3.0)), (-1.0, 2.0, 3.0))

    def test_composition_associativity(self):
        rng = random.Random(2)
        v = (0.37, -1.2, 2.5)
        for _ in range(30):
            a, b, c = rand_trans(rng), rand_trans(rng), rand_trans(rng)
            left = (a * b) * c
            right = a * (b * c)
            # the composite function is associative; the flip *tag* need not
            # match between the two bracketings (e.g. N vs X), so compare the
            # applied transforms instead
            for x, y in zip(left.apply(v), right.apply(v)):
                self.assertAlmostEqual(x, y, delta=1e-9)
            self.assertAlmostEqual(left.scale * (1 if left.flip else 1),
                                   right.scale, delta=1e-9)
            self.assertTrue(np.allclose(left.to_matrix(), right.to_matrix(),
                                        atol=1e-9))

    def test_composition_apply(self):
        rng = random.Random(3)
        for _ in range(30):
            a, b = rand_trans(rng), rand_trans(rng)
            ab = a * b
            v = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3))
            r1 = a.apply(b.apply(v))
            r2 = ab.apply(v)
            for x, y in zip(r1, r2):
                self.assertAlmostEqual(x, y, delta=1e-9)

    def test_involutive_inverse(self):
        rng = random.Random(4)
        for _ in range(30):
            a = rand_trans(rng)
            inv = a.invert()
            # invert(a)*a == identity (up to quaternion sign)
            prod = inv * a
            self.assertAlmostEqual(prod.scale, 1.0, delta=1e-9)
            for x in prod.translation:
                self.assertAlmostEqual(x, 0.0, delta=1e-9)
            self.assertTrue(close_quat(prod.rotation, Quat.identity(), 1e-9))
            self.assertEqual(prod.flip, Flip3.N)
            # a * invert(a) too
            prod2 = a * inv
            self.assertTrue(close_quat(prod2.rotation, Quat.identity(), 1e-9))
            for x in prod2.translation:
                self.assertAlmostEqual(x, 0.0, delta=1e-9)

    def test_to_from_matrix_roundtrip(self):
        rng = random.Random(5)
        for _ in range(50):
            t = rand_trans(rng)
            m = t.to_matrix()
            t2 = Trans3d.from_matrix(m)
            self.assertAlmostEqual(t.scale, t2.scale, delta=1e-9)
            for x, y in zip(t.translation, t2.translation):
                self.assertAlmostEqual(x, y, delta=1e-9)
            # flip tags: fromMatrix can only represent X (like the C++ code);
            # Y/Z mirrors come back tagged X, but the matrix is exact
            if t.flip in (Flip3.N, Flip3.X):
                self.assertEqual(t.flip, t2.flip)
            self.assertTrue(np.allclose(t2.to_matrix(), m, atol=1e-9))
            # applying a point is identical
            v = (0.3, -0.9, 1.4)
            for x, y in zip(t.apply(v), t2.apply(v)):
                self.assertAlmostEqual(x, y, delta=1e-9)

    def test_from_matrix_negative_determinant(self):
        # mirror matrix (flip X): determinant -1
        m = np.identity(4)
        m[0, 0] = -1.0
        t = Trans3d.from_matrix(m)
        self.assertEqual(t.flip, Flip3.X)
        self.assertAlmostEqual(t.scale, 1.0, delta=1e-9)
        self.assertTrue(close_quat(t.rotation, Quat.identity(), 1e-9))
        self.assertTrue(np.allclose(t.to_matrix(), m, atol=1e-9))

        # random negative-determinant TRS matrices
        rng = random.Random(6)
        for _ in range(30):
            good_t = rand_trans(rng)
            good_t.flip = Flip3.N
            good = good_t.to_matrix()
            m = good @ np.diag([-1.0, 1.0, 1.0, 1.0])
            t = Trans3d.from_matrix(m)
            self.assertEqual(t.flip, Flip3.X)
            self.assertTrue(np.allclose(t.to_matrix(), m, atol=1e-9))

    def test_get_scale_average(self):
        # non-uniform scale matrix: scale average = norm of M*(1,1,1)/sqrt(3)
        m = np.diag([2.0, 4.0, 6.0, 1.0])
        t = Trans3d.from_matrix(m)
        expected = math.sqrt((2.0 ** 2 + 4.0 ** 2 + 6.0 ** 2) / 3.0)
        self.assertAlmostEqual(t.scale, expected, delta=1e-9)

    def test_mul_flip_branches(self):
        rng = random.Random(7)
        # a flip N * b flip N keeps b's flip
        a = rand_trans(rng)
        a.flip = Flip3.N
        b = rand_trans(rng)
        b.flip = Flip3.Y
        ab = a * b
        self.assertEqual(ab.flip, Flip3.Y)
        # a flip X * b flip N: rotation is conj(qa, X) * qb, flip = X
        a = rand_trans(rng)
        a.flip = Flip3.X
        b = rand_trans(rng)
        b.flip = Flip3.N
        ab = a * b
        expected_rot = a.rotation * Flip3.X * b.rotation * Flip3.X
        self.assertTrue(close_quat(ab.rotation, expected_rot, 1e-9))
        self.assertEqual(ab.flip, Flip3.X)
        # both flips -> flip N and rotation derived from the comp mult formula
        a = rand_trans(rng)
        a.flip = Flip3.X
        b = rand_trans(rng)
        b.flip = Flip3.Z
        ab = a * b
        self.assertEqual(ab.flip, Flip3.N)
        from imm.trans3d import (mat3x3d_comp_mult, mat3x3d_flip,
                                 mat3x3d_outer)
        fm = mat3x3d_outer(flip_vector(a.flip), flip_vector(b.flip))
        mat = mat3x3d_rotate(a.rotation) @ mat3x3d_comp_mult(
            mat3x3d_rotate(b.rotation), fm)
        self.assertTrue(close_quat(ab.rotation, get_rotation_q(mat), 1e-9))
        # translation composition must still hold for the apply() definition
        v = (0.4, -1.0, 2.0)
        for x, y in zip(ab.apply(v), a.apply(b.apply(v))):
            self.assertAlmostEqual(x, y, delta=1e-9)

    def test_rotation_vec3_operator(self):
        q = Quat.from_axis_angle((0.0, 1.0, 0.0), math.pi)
        v = (1.0, 0.0, 0.0)
        r = q.rotate_vector(v)
        self.assertAlmostEqual(r[0], -1.0, delta=1e-12)
        self.assertAlmostEqual(r[2], 0.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
