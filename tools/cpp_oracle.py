#!/usr/bin/env python3
"""Builds and runs tools/oracle/oracle.cpp against the C++ compression core
and compares the emitted vectors with the Python port.

Skips gracefully (exit 0) when g++ is unavailable.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from imm import compression as C  # noqa: E402
from imm import trans3d as M  # noqa: E402

IMM_CODE = os.path.join(os.path.expanduser("~"), "GitHub", "IMM", "code")


def build(tmpdir: str) -> str:
    cc = shutil.which("g++")
    if cc is None:
        return ""
    out = os.path.join(tmpdir, "oracle")
    basic = os.path.join(IMM_CODE, "libImmCore", "src", "libCompression", "basic")
    cmd = [
        cc, "-std=c++11", "-O2",
        f"-include{os.path.join(HERE, 'oracle', 'compat.h')}",
        f"-I{IMM_CODE}",
        os.path.join(HERE, "oracle", "oracle.cpp"),
        os.path.join(basic, "piPredictors.cpp"),
        os.path.join(basic, "piBitInterlacer.cpp"),
        os.path.join(basic, "piTransforms.cpp"),
        # piQuantize.cpp is empty (header-only), included for completeness
        os.path.join(basic, "piQuantize.cpp"),
        "-o", out,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise RuntimeError("oracle build failed")
    return out


class Reader:
    def __init__(self, text: str):
        self.lines = text.splitlines()
        self.i = 0

    def next_line(self) -> list:
        self.i += 1
        return self.lines[self.i - 1].split()


failures: list[str] = []


def check_ints(tag: str, got: list, want: list) -> None:
    if got != want:
        failures.append(f"{tag}: {got} != {want}")


def check_floats(tag: str, got: list, want: list, rtol: float = 1e-9) -> None:
    if len(got) != len(want):
        failures.append(f"{tag}: length {len(got)} != {len(want)}")
        return
    for g, w in zip(got, want):
        if abs(g - w) > rtol * max(1.0, abs(w)):
            failures.append(f"{tag}: {g} != {w} (rtol {rtol})")
            return


def main() -> int:
    if shutil.which("g++") is None:
        print("g++ not found — skipped")
        return 0
    if not os.path.isdir(IMM_CODE):
        print(f"IMM sources not found at {IMM_CODE} — skipped")
        return 0
    with tempfile.TemporaryDirectory() as td:
        exe = build(td)
        r = subprocess.run([exe], capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr)
            raise RuntimeError("oracle run failed")
        lines = r.stdout

    rd = Reader(lines)
    total = 0

    # ---- quantize scalars ----
    hdr = rd.next_line()  # Q <sizeof(void*)>
    assert hdr[0] == "Q"

    # deterministic RNG mirror
    state = 123456789

    def frand() -> float:
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return (state & 0xFFFFFF) / 0xFFFFFF

    def ival(lo, hi) -> int:
        return int(lo + frand() * (hi - lo))

    def f32(x: float) -> float:
        return float(np.float32(x))

    def q32(v: float, scale: float) -> int:
        # piQuantize uses float32 math throughout: int(0.5f + scale*v)
        return int(f32(0.5) + f32(f32(scale) * f32(v)))

    def qs8(v: float) -> int:
        return q32(v, 255.0)

    def qs10(v: float) -> int:
        return q32(v, 1023.0)

    def qs12(v: float) -> int:
        return q32(v, 4095.0)

    def qs15(v: float) -> int:
        return q32(v, 32767.0)

    while rd.lines[rd.i].startswith("Qs "):
        parts = rd.next_line()
        v = f32(frand() * 1.4 - 0.2)
        want = [qs8(v), qs10(v), qs12(v), qs15(v)]
        got = [int(x) for x in parts[2:]]
        check_ints(" ".join(parts[:2]), got, want)
        total += 1
    while rd.lines[rd.i].startswith("Qv "):
        parts = rd.next_line()
        v = [f32(frand() * 1.2 - 0.1) for _ in range(3)]
        want = ([qs12(c) for c in v] + [qs15(c) for c in v] + [qs10(c) for c in v])
        got = [int(x) for x in parts[2:]]
        check_ints(" ".join(parts[:2]), got, want)
        total += 1
    while rd.lines[rd.i].startswith("Qv2 "):
        parts = rd.next_line()
        v = [f32(frand() * 1.2 - 0.1) for _ in range(2)]
        want = [qs10(c) for c in v]
        got = [int(x) for x in parts[2:]]
        check_ints(" ".join(parts[:2]), got, want)
        total += 1

    # ---- polar / ipolar ----
    def f32trig(x: float) -> float:
        return float(np.sin(np.float32(x)))

    def f32cos(x: float) -> float:
        return float(np.cos(np.float32(x)))

    while rd.lines[rd.i].startswith("P"):
        parts = rd.next_line()
        if parts[0] == "Pz":
            continue  # handled inside the P branch
        t = frand() * 6.2831853
        p = frand() * 3.1415926
        # C++ builds the vector in float32
        vx = f32(f32trig(p) * f32cos(t))
        vy = f32(f32cos(p))
        vz = f32(f32trig(p) * f32trig(t))
        pv = C.polar((vx, vy, vz))
        iv = C.ipolar(pv)
        want = [pv[0], pv[1], iv[0], iv[1]]
        got = [float(x) for x in parts[2:]]
        check_floats(" ".join(parts[:2]), got, want, rtol=1e-5)
        # the following Pz line carries iv.z
        pz = rd.next_line()
        check_floats("Pz " + pz[1], [float(pz[2])], [iv[2]], rtol=1e-5)
        total += 1

    # ---- predictors ----
    def rnd_vec3():
        return (ival(0, 60000), ival(0, 60000), ival(0, 60000))

    def rnd_vec2():
        return (ival(0, 60000), ival(0, 60000))

    parts = rd.next_line()  # E1 encode sequence
    want = []
    e = C.Size1Order1()
    for _ in range(40):
        want.append(e.encode(ival(0, 60000)))
    check_ints("E1", [int(x) for x in parts[1:]], want)
    total += 1
    parts = rd.next_line()  # D1 (0..39 echo)
    check_ints("D1", [int(x) for x in parts[1:]], list(range(40)))
    total += 1
    parts = rd.next_line()  # R1 decode roundtrip
    want = []
    e2 = C.Size1Order1()
    d2 = C.Size1Order1()
    for _ in range(40):
        q = ival(0, 60000)
        want.append(d2.decode(e2.encode(q)))
    check_ints("R1rt", [int(x) for x in parts[1:]], want)
    total += 1
    parts = rd.next_line()  # S1 reset semantics
    want = []
    e3 = C.Size1Order1()
    for _ in range(5):
        want.append(e3.encode(ival(0, 60000)))
    e3.reset(12345)
    for _ in range(3):
        want.append(e3.encode(ival(0, 60000)))
    check_ints("S1", [int(x) for x in parts[1:]], want)
    total += 1

    parts = rd.next_line()  # R2 decode roundtrip (30 pairs)
    want = []
    e = C.Size2Order1()
    d = C.Size2Order1()
    for _ in range(30):
        want.extend(d.decode(e.encode(rnd_vec2())))
    check_ints("R2", [int(x) for x in parts[1:]], want)
    total += 1
    parts = rd.next_line()  # S2
    want = []
    e3 = C.Size2Order1()
    for _ in range(4):
        want.extend(e3.encode(rnd_vec2()))
    e3.reset((777, 888))
    for _ in range(3):
        want.extend(e3.encode(rnd_vec2()))
    check_ints("S2", [int(x) for x in parts[1:]], want)
    total += 1

    parts = rd.next_line()  # R3
    want = []
    e = C.Size3Order1()
    d = C.Size3Order1()
    for _ in range(30):
        want.extend(d.decode(e.encode(rnd_vec3())))
    check_ints("R3", [int(x) for x in parts[1:]], want)
    total += 1
    parts = rd.next_line()  # S3
    want = []
    e3 = C.Size3Order1()
    for _ in range(4):
        want.extend(e3.encode(rnd_vec3()))
    e3.reset((111, 222, 333))
    for _ in range(3):
        want.extend(e3.encode(rnd_vec3()))
    check_ints("S3", [int(x) for x in parts[1:]], want)
    total += 1

    parts = rd.next_line()  # R4 (Order_2)
    want = []
    e = C.Size3Order2()
    d = C.Size3Order2()
    for _ in range(30):
        want.extend(d.decode(e.encode(rnd_vec3())))
    check_ints("R4", [int(x) for x in parts[1:]], want)
    total += 1
    parts = rd.next_line()  # S4
    want = []
    e3 = C.Size3Order2()
    for _ in range(4):
        want.extend(e3.encode(rnd_vec3()))
    e3.reset((444, 555, 666))
    for _ in range(3):
        want.extend(e3.encode(rnd_vec3()))
    check_ints("S4", [int(x) for x in parts[1:]], want)
    total += 1

    # ---- interlace ----
    cases = [(1, 1, 8), (1, 3, 16), (7, 1, 4), (13, 2, 11), (100, 3, 16),
             (33, 1, 9), (64, 2, 16), (5, 4, 8), (2, 3, 15), (257, 1, 16)]
    for ci in range(len(cases)):
        pts, ch, bits = cases[ci]
        parts = rd.next_line()  # I8 ci len data...
        n8 = int(parts[2])
        data8 = [ival(0, 256) for _ in range(pts * ch)]
        got = [int(x) for x in parts[3:]]
        want = list(C.interlace8(data8, pts, ch, bits))
        check_ints(f"I8[{ci}]", got, want)
        total += 1
        parts = rd.next_line()  # I16 ci len data...
        n16 = int(parts[2])
        data16 = [ival(0, 65536) for _ in range(pts * ch)]
        got = [int(x) for x in parts[3:]]
        want = list(C.interlace16(data16, pts, ch, bits))
        check_ints(f"I16[{ci}]", got, want)
        total += 1
    parts = rd.next_line()  # I0
    check_ints("I0", [int(parts[1])], [0])
    total += 1

    # ---- trans3d ----
    while rd.i < len(rd.lines) and rd.lines[rd.i].startswith("T "):
        i = int(rd.next_line()[1])
        a = read_trans3d(rd.next_line(), "Ta")
        b = read_trans3d(rd.next_line(), "Tb")
        ab = read_trans3d(rd.next_line(), "Tab")
        ia = read_trans3d(rd.next_line(), "Tia")
        iaa = read_trans3d(rd.next_line(), "Tiaa")
        parts = rd.next_line()  # Tm 16 floats
        ma = np.array([float(x) for x in parts[1:]], dtype=np.float64).reshape(4, 4)
        fa = read_trans3d(rd.next_line(), "Tfa")
        vv = tuple(float(x) for x in rd.next_line()[1:])  # Tv
        vb = tuple(float(x) for x in rd.next_line()[1:])  # Tvb
        vavb = tuple(float(x) for x in rd.next_line()[1:])  # Tvavb
        qf = tuple(float(x) for x in rd.next_line()[1:])  # Tqf
        qv = tuple(float(x) for x in rd.next_line()[1:])  # Tqv

        # mirror the RNG to get the same inputs
        # (a: q randQuat, s, flip, t; b: q, s, flip, t; v)
        qa = rand_quat_py(frand)
        s = 0.25 + frand() * 3.0
        fl = ival(0, 4)
        t = (frand() * 10 - 5, frand() * 10 - 5, frand() * 10 - 5)
        qb = rand_quat_py(frand)
        sb = 1.0 + frand() * 2.0
        flb = ival(0, 4)
        tb = (frand() * 10 - 5, frand() * 10 - 5, frand() * 10 - 5)
        v = (frand() * 4 - 2, frand() * 4 - 2, frand() * 4 - 2)

        pa = M.Trans3d(qa, s, fl, t)
        pb = M.Trans3d(qb, sb, flb, tb)
        check_trans("Ta", pa, a)
        check_trans("Tb", pb, b)
        check_trans("Tab", pa * pb, ab)
        check_trans("Tia", pa.invert(), ia)
        check_trans("Tiaa", pa.invert() * pa, iaa)
        check_mat("Tm", pa.to_matrix(), ma)
        check_trans("Tfa", M.Trans3d.from_matrix(ma), fa)
        check_vec("Tv", pa.apply(v), vv)
        check_vec("Tvb", (pa * pb).apply(v), vb)
        check_vec("Tvavb", pb.apply(v), vavb)
        # quat * flip
        got_qf = (qa * fl).as_tuple()
        check_floats(f"Tqf[{i}]", list(got_qf), list(qf))
        # quat rotate vector
        check_vec("Tqv", qa.rotate_vector(v), qv)
        total += 1

    print(f"oracle: compared {total} vectors, {len(failures)} failures")
    if failures:
        for f in failures[:20]:
            print("  FAIL", f)
        return 1
    print("CPP ORACLE OK")
    return 0


def rand_quat_py(frand) -> M.Quat:
    q = M.Quat(frand() * 2 - 1, frand() * 2 - 1, frand() * 2 - 1, frand() * 2 - 1)
    l = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if l < 0.1:
        return M.Quat.identity()
    return M.Quat(q.x / l, q.y / l, q.z / l, q.w / l)


def read_trans3d(parts, tag) -> M.Trans3d:
    assert parts[0] == tag, f"expected {tag}, got {parts[0]}"
    vals = [float(x) for x in parts[1:]]
    q = M.Quat(vals[0], vals[1], vals[2], vals[3])
    return M.Trans3d(q, vals[4], int(vals[5]), (vals[6], vals[7], vals[8]))


def check_trans(tag: str, got: M.Trans3d, want: M.Trans3d) -> None:
    check_floats(f"{tag}.rot", list(got.rotation.as_tuple()),
                 list(want.rotation.as_tuple()), rtol=1e-9)
    check_floats(f"{tag}.scale", [got.scale], [want.scale], rtol=1e-9)
    check_floats(f"{tag}.trans", list(got.translation), list(want.translation),
                 rtol=1e-9)
    if got.flip != want.flip:
        failures.append(f"{tag}.flip: {got.flip} != {want.flip}")


def check_mat(tag: str, got: np.ndarray, want: np.ndarray) -> None:
    # piVecTypes stores m[4*i+j]; standard math matrix (i, j) matches
    check_floats(tag, list(got.reshape(-1)), list(want.reshape(-1)), rtol=1e-9)


def check_vec(tag: str, got, want) -> None:
    check_floats(tag, list(got), list(want), rtol=1e-9)


if __name__ == "__main__":
    sys.exit(main())
