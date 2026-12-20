"""Port of the ``trans3d``/``quatd``/``flip3``/``mat3x3d``/``mat4x4d`` subset of
``libImmCore/src/libBasics/piVecTypes.h`` needed by the IMM container format.

Conventions
-----------
* A quaternion is ``(x, y, z, w)`` (double precision).
* ``mat4x4d`` in the C++ header stores its elements so that the standard math
  matrix (column-vector convention, ``v' = M @ v``) has ``M[i][j] == m[4*i+j]``.
  ``piVecTypes.h::vtransform`` implements ``v.x*m[0] + v.y*m[1] + v.z*m[2] + m[3]``
  which is exactly ``M @ v`` under that convention, and ``mat4x4d::operator*``
  is the standard matrix product.  We therefore model matrices with numpy
  arrays in standard row/column form and everything stays consistent.
* A ``trans3d`` transforms a point as ``v' = R @ (s * flip(v)) + t`` where
  ``flip(v)`` negates the X, Y or Z component for ``flip3.X/Y/Z`` (identity
  otherwise) — see ``vtransform`` in piVecTypes.h.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# flip3  (enum class flip3 : int { N, X, Y, Z })


class Flip3:
    N = 0
    X = 1
    Y = 2
    Z = 3


# vec3d::flip(f)
_FLIP_TO_VECTOR = {
    Flip3.N: (1.0, 1.0, 1.0),
    Flip3.X: (-1.0, 1.0, 1.0),
    Flip3.Y: (1.0, -1.0, 1.0),
    Flip3.Z: (1.0, 1.0, -1.0),
}


def flip_vector(f: int) -> Tuple[float, float, float]:
    """``vec3d::flip``: the component sign vector for a flip3."""
    return _FLIP_TO_VECTOR[int(f)]


# ---------------------------------------------------------------------------
# quatd


class Quat:
    __slots__ = ("x", "y", "z", "w")

    def __init__(self, x: float, y: float, z: float, w: float):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.w = float(w)

    @staticmethod
    def identity() -> "Quat":
        return Quat(0.0, 0.0, 0.0, 1.0)

    @staticmethod
    def from_axis_angle(axis: Sequence[float], angle: float) -> "Quat":
        si = math.sin(angle * 0.5)
        co = math.cos(angle * 0.5)
        return Quat(si * axis[0], si * axis[1], si * axis[2], co)

    def copy(self) -> "Quat":
        return Quat(self.x, self.y, self.z, self.w)

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.z, self.w)

    def __mul__(self, other):
        if isinstance(other, Quat):  # quatd operator*(quatd, quatd)
            a, b = self, other
            return Quat(
                a.x * b.w + a.w * b.x + a.y * b.z - a.z * b.y,
                a.y * b.w + a.w * b.y + a.z * b.x - a.x * b.z,
                a.z * b.w + a.w * b.z + a.x * b.y - a.y * b.x,
                a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            )
        if isinstance(other, int) and other in (Flip3.X, Flip3.Y, Flip3.Z, Flip3.N):
            # quatd operator*(quatd, flip3) -- conjugation by a component flip
            if other == Flip3.X:
                return Quat(self.x, -self.y, -self.z, self.w)
            if other == Flip3.Y:
                return Quat(-self.x, self.y, -self.z, self.w)
            if other == Flip3.Z:
                return Quat(-self.x, -self.y, self.z, self.w)
            return self.copy()
        if isinstance(other, (tuple, list)) and len(other) == 3:
            return self.rotate_vector(tuple(other))
        if isinstance(other, np.ndarray) and other.shape == (3,):
            return self.rotate_vector(tuple(float(c) for c in other))
        return NotImplemented

    def rotate_vector(self, v: Sequence[float]) -> Tuple[float, float, float]:
        """``quatd operator*(quatd, vec3d)``: v + 2*(R3*v)."""
        x, y, z, w = self.x, self.y, self.z, self.w
        vx, vy, vz = v[0], v[1], v[2]
        r3 = (
            -y * y - z * z, x * y - z * w, x * z + y * w,
            x * y + z * w, -x * x - z * z, y * z - x * w,
            x * z - y * w, y * z + x * w, -x * x - y * y,
        )
        rx = r3[0] * vx + r3[1] * vy + r3[2] * vz
        ry = r3[3] * vx + r3[4] * vy + r3[5] * vz
        rz = r3[6] * vx + r3[7] * vy + r3[8] * vz
        return (vx + 2.0 * rx, vy + 2.0 * ry, vz + 2.0 * rz)

    def invert(self) -> "Quat":
        """``invert(quatd)``: conjugate / |q|^2."""
        im = 1.0 / (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)
        return Quat(-self.x * im, -self.y * im, -self.z * im, self.w * im)

    def normalized(self) -> "Quat":
        n = math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)
        if n == 0.0:
            return Quat.identity()
        return Quat(self.x / n, self.y / n, self.z / n, self.w / n)

    def __repr__(self) -> str:
        return f"Quat({self.x!r}, {self.y!r}, {self.z!r}, {self.w!r})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Quat):
            return NotImplemented
        return (self.x, self.y, self.z, self.w) == (other.x, other.y, other.z, other.w)


# ---------------------------------------------------------------------------
# mat3x3d / mat4x4d helpers (standard math matrices, row = index 0)


def mat3x3d_rotate(q: Quat) -> np.ndarray:
    """``mat3x3d::rotate(quatd)`` as a standard 3x3 matrix."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ], dtype=np.float64)


def mat3x3d_flip(f: int) -> np.ndarray:
    """``mat3x3d::flip(flip3)``: diagonal sign matrix."""
    sx, sy, sz = flip_vector(f)
    return np.diag([sx, sy, sz]).astype(np.float64)


def mat3x3d_outer(q: Sequence[float], p: Sequence[float]) -> np.ndarray:
    """``mat3x3d::outer(q, p)``: M[r][c] = q[r] * p[c]."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return np.outer(q, p)


def mat3x3d_comp_mult(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``matrixCompMult(mat3x3d, mat3x3d)``: element-wise product."""
    return a * b


def mat4x4d_translate(t: Sequence[float]) -> np.ndarray:
    """``mat4x4d::translate`` (standard math translation matrix)."""
    m = np.identity(4, dtype=np.float64)
    m[0, 3] = float(t[0])
    m[1, 3] = float(t[1])
    m[2, 3] = float(t[2])
    return m


def mat4x4d_rotate(q: Quat) -> np.ndarray:
    """``mat4x4d::rotate(quatd)``."""
    m = np.identity(4, dtype=np.float64)
    m[:3, :3] = mat3x3d_rotate(q)
    return m


def mat4x4d_scale(s: Sequence[float]) -> np.ndarray:
    """``mat4x4d::scale(vec3d)``."""
    return np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])


def mat4x4d_flip_x() -> np.ndarray:
    """``mat4x4d::flipX()``."""
    return np.diag([-1.0, 1.0, 1.0, 1.0])


def vtransform4(m: np.ndarray, v: Sequence[float], w: float = 1.0) -> Tuple[float, float, float]:
    """``vtransform(mat4x4d, vec4d)`` on the xyz part."""
    r = m @ np.array([v[0], v[1], v[2], w], dtype=np.float64)
    return (float(r[0]), float(r[1]), float(r[2]))


# ---------------------------------------------------------------------------
# trans3d


class Trans3d:
    """``trans3d``: rotation quaternion + uniform scale + flip + translation.

    ``v' = R * (s * flip(v)) + t``
    """

    __slots__ = ("rotation", "scale", "translation", "flip")

    def __init__(self, rotation: Quat, scale: float, flip: int, translation: Sequence[float]):
        self.rotation = rotation
        self.scale = float(scale)
        self.flip = int(flip)
        self.translation = (
            float(translation[0]), float(translation[1]), float(translation[2]))

    @staticmethod
    def identity() -> "Trans3d":
        return Trans3d(Quat.identity(), 1.0, Flip3.N, (0.0, 0.0, 0.0))

    @staticmethod
    def flip_x() -> "Trans3d":
        return Trans3d(Quat.identity(), 1.0, Flip3.X, (0.0, 0.0, 0.0))

    @staticmethod
    def flip_y() -> "Trans3d":
        return Trans3d(Quat.identity(), 1.0, Flip3.Y, (0.0, 0.0, 0.0))

    @staticmethod
    def flip_z() -> "Trans3d":
        return Trans3d(Quat.identity(), 1.0, Flip3.Z, (0.0, 0.0, 0.0))

    @staticmethod
    def translate(t: Sequence[float]) -> "Trans3d":
        return Trans3d(Quat.identity(), 1.0, Flip3.N, t)

    @staticmethod
    def uniform_scale(s: float) -> "Trans3d":
        return Trans3d(Quat.identity(), s, Flip3.N, (0.0, 0.0, 0.0))

    @staticmethod
    def from_axis_angle(axis: Sequence[float], angle: float) -> "Trans3d":
        return Trans3d(Quat.from_axis_angle(axis, angle), 1.0, Flip3.N, (0.0, 0.0, 0.0))

    def copy(self) -> "Trans3d":
        return Trans3d(self.rotation.copy(), self.scale, self.flip, self.translation)

    def apply(self, v: Sequence[float]) -> Tuple[float, float, float]:
        """``vtransform(trans3d, vec3d)``."""
        fv = flip_vector(self.flip)
        sv = (self.scale * fv[0] * v[0], self.scale * fv[1] * v[1], self.scale * fv[2] * v[2])
        rv = self.rotation.rotate_vector(sv)
        return (rv[0] + self.translation[0],
                rv[1] + self.translation[1],
                rv[2] + self.translation[2])

    def to_matrix(self) -> np.ndarray:
        """``toMatrix(trans3d)`` = T * R * S(flip), standard 4x4 math matrix."""
        f = flip_vector(self.flip)
        m = (mat4x4d_translate(self.translation)
             @ mat4x4d_rotate(self.rotation)
             @ mat4x4d_scale((self.scale * f[0], self.scale * f[1], self.scale * f[2])))
        return m

    @staticmethod
    def from_matrix(mat: np.ndarray) -> "Trans3d":
        """``fromMatrix(mat4x4d)``.

        Negative determinant -> flip X (and the matrix is pre-multiplied by
        flipX before extracting rotation).  Scale is ``getScaleAverage``:
        the length of M * (1/sqrt(3), 1/sqrt(3), 1/sqrt(3), 0).  Rotation is
        ``getRotationQ`` of the 3x3 part of M/scale.
        """
        m = np.array(mat, dtype=np.float64)
        f = Flip3.N
        if _determinant4(m) < 0.0:
            m = m @ mat4x4d_flip_x()
            f = Flip3.X
        t = (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))
        s = _get_scale_average(m)
        r3 = (m[:3, :3] / s) if s != 0.0 else np.identity(3)
        q = get_rotation_q(r3)
        return Trans3d(q, s, f, t)

    def __mul__(self, other: "Trans3d") -> "Trans3d":
        """``operator*(trans3d, trans3d)`` -- port of the three branches.

        a * b means "apply b first, then a".
        """
        a, b = self, other
        common_t = _compose_translation(a, b)
        s = a.scale * b.scale
        if a.flip == Flip3.N:
            return Trans3d(a.rotation * b.rotation, s, b.flip, common_t)
        elif b.flip == Flip3.N:
            rot = a.rotation * a.flip * b.rotation * a.flip
            return Trans3d(rot, s, a.flip, common_t)
        else:
            fm = mat3x3d_outer(flip_vector(a.flip), flip_vector(b.flip))
            mat = mat3x3d_rotate(a.rotation) @ mat3x3d_comp_mult(mat3x3d_rotate(b.rotation), fm)
            rot = get_rotation_q(mat)
            return Trans3d(rot, s, Flip3.N, common_t)

    def invert(self) -> "Trans3d":
        """``invert(trans3d)``."""
        qi = self.rotation.invert()
        si = 1.0 / self.scale
        f = flip_vector(self.flip)
        # ti = -flip(f) * si * (qi * t)
        qit = qi.rotate_vector(self.translation)
        ti = (-f[0] * si * qit[0], -f[1] * si * qit[1], -f[2] * si * qit[2])
        if self.flip == Flip3.X:
            qi = Quat(qi.x, -qi.y, -qi.z, qi.w)
        elif self.flip == Flip3.Y:
            qi = Quat(-qi.x, qi.y, -qi.z, qi.w)
        elif self.flip == Flip3.Z:
            qi = Quat(-qi.x, -qi.y, qi.z, qi.w)
        return Trans3d(qi, si, self.flip, ti)

    def __repr__(self) -> str:
        return (f"Trans3d(rot={self.rotation!r}, scale={self.scale!r}, "
                f"flip={self.flip!r}, trans={self.translation!r})")

    def __eq__(self, other) -> bool:
        if not isinstance(other, Trans3d):
            return NotImplemented
        return (self.rotation == other.rotation and self.scale == other.scale
                and self.flip == other.flip and self.translation == other.translation)


def _compose_translation(a: Trans3d, b: Trans3d) -> Tuple[float, float, float]:
    """``a.mTranslation + a.mRotation * (a.mScale * vec3d::flip(a.mFlip) * b.mTranslation)``"""
    f = flip_vector(a.flip)
    sv = (a.scale * f[0] * b.translation[0],
          a.scale * f[1] * b.translation[1],
          a.scale * f[2] * b.translation[2])
    rv = a.rotation.rotate_vector(sv)
    return (a.translation[0] + rv[0], a.translation[1] + rv[1], a.translation[2] + rv[2])


def _determinant4(m: np.ndarray) -> float:
    return float(np.linalg.det(m))


def _get_scale_average(m: np.ndarray) -> float:
    """``getScaleAverage(mat4x4d)``: || M * (0.577..., 0.577..., 0.577..., 0) || (xyz)."""
    v = m[:3, :3] @ np.array([0.57735026919, 0.57735026919, 0.57735026919], dtype=np.float64)
    return float(math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2))


def get_rotation_q(m3: np.ndarray) -> Quat:
    """``getRotationQ(mat3x3d)`` (Shepperd's method branch selection)."""
    m = np.asarray(m3, dtype=np.float64)
    m0, m1, m2 = m[0, 0], m[0, 1], m[0, 2]
    m3, m4, m5 = m[1, 0], m[1, 1], m[1, 2]
    m6, m7, m8 = m[2, 0], m[2, 1], m[2, 2]
    if m0 + m4 + m8 > 0.0:
        s = 2.0 * math.sqrt(1.0 + m0 + m4 + m8)
        return Quat((m7 - m5) / s, (m2 - m6) / s, (m3 - m1) / s, 0.25 * s)
    if m0 > m4 and m0 > m8:
        s = 2.0 * math.sqrt(1.0 + m0 - m4 - m8)
        return Quat(0.25 * s, (m1 + m3) / s, (m2 + m6) / s, (m7 - m5) / s)
    if m4 > m8:
        s = 2.0 * math.sqrt(1.0 + m4 - m0 - m8)
        return Quat((m1 + m3) / s, 0.25 * s, (m5 + m7) / s, (m2 - m6) / s)
    s = 2.0 * math.sqrt(1.0 + m8 - m0 - m4)
    return Quat((m2 + m6) / s, (m5 + m7) / s, 0.25 * s, (m3 - m1) / s)


def quat_rotate(q: Quat, v: Sequence[float]) -> Tuple[float, float, float]:
    return q.rotate_vector(v)


def quat_invert(q: Quat) -> Quat:
    return q.invert()


def quat_normalize(q: Quat) -> Quat:
    return q.normalized()


def trans_mix(a: Trans3d, b: Trans3d, f: float) -> Trans3d:
    """``mix(trans3d, trans3d, double)`` (component-wise lerp; rotation lerped linearly)."""
    rot = Quat(a.rotation.x * (1.0 - f) + f * b.rotation.x,
               a.rotation.y * (1.0 - f) + f * b.rotation.y,
               a.rotation.z * (1.0 - f) + f * b.rotation.z,
               a.rotation.w * (1.0 - f) + f * b.rotation.w)
    t = tuple(a.translation[i] * (1.0 - f) + f * b.translation[i] for i in range(3))
    return Trans3d(rot, a.scale * (1.0 - f) + f * b.scale, a.flip, t)
