#!/usr/bin/env python3
"""Decode an IMM file, rebuild the document, re-export it, re-decode and
compare the two decoded trees.

Usage: python3 tools/imm_roundtrip.py SAMPLE_PATH [--out PATH]

Exits non-zero on any failure.  Structural, timeline and paint comparisons
follow the Phase A acceptance tolerances.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import imm  # noqa: E402
from imm import AnimProperty, LayerType  # noqa: E402


def _angle_deg(a, b) -> float:
    la = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    lb = math.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    if la == 0.0 or lb == 0.0:
        return 0.0 if la == lb else 180.0
    d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb)
    d = max(-1.0, min(1.0, d))
    return math.degrees(math.acos(d))


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.notes: list[str] = []

    def fail(self, msg: str) -> None:
        self.failures.append(msg)

    def ok(self, msg: str) -> None:
        self.notes.append(msg)


def _cmp(name: str, a, b, tol: float, rep: Report) -> None:
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            rep.fail(f"{name}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _cmp(f"{name}[{i}]", x, y, tol, rep)
        return
    if isinstance(a, float) or isinstance(b, float):
        if abs(float(a) - float(b)) > tol:
            rep.fail(f"{name}: {a} != {b} (tol {tol})")
    elif a != b:
        rep.fail(f"{name}: {a!r} != {b!r}")


def compare_trans3d(name: str, a, b, rep: Report, tol: float = 1e-9) -> None:
    _cmp(f"{name}.rotation", a.rotation.as_tuple(), b.rotation.as_tuple(), tol, rep)
    _cmp(f"{name}.scale", a.scale, b.scale, tol, rep)
    _cmp(f"{name}.translation", a.translation, b.translation, tol, rep)
    if a.flip != b.flip:
        rep.fail(f"{name}.flip: {a.flip} != {b.flip}")


def compare_timelines(name: str, la, lb, rep: Report) -> None:
    for prop in AnimProperty:
        ka = la.keys.get(prop, [])
        kb = lb.keys.get(prop, [])
        if len(ka) != len(kb):
            rep.fail(f"{name} prop {prop.name}: key count {len(ka)} != {len(kb)}")
            continue
        for j, (x, y) in enumerate(zip(ka, kb)):
            if x.time != y.time:
                rep.fail(f"{name} prop {prop.name} key {j}: time {x.time} != {y.time}")
            if x.interpolation != y.interpolation:
                rep.fail(f"{name} prop {prop.name} key {j}: interp "
                         f"{x.interpolation} != {y.interpolation}")
            va, vb = x.value, y.value
            if prop == AnimProperty.VISIBILITY or prop == AnimProperty.LOOP:
                if bool(va) != bool(vb):
                    rep.fail(f"{name} prop {prop.name} key {j}: value "
                             f"{va} != {vb}")
            elif prop == AnimProperty.OPACITY:
                _cmp(f"{name} prop {prop.name} key {j}", float(va), float(vb), 1e-7, rep)
            elif prop == AnimProperty.TRANSFORM:
                compare_trans3d(f"{name} prop {prop.name} key {j}", va, vb, rep)
            else:  # Action / Offset / DrawInTime
                _cmp(f"{name} prop {prop.name} key {j}", va, vb, 1e-9, rep)


def compare_paint(layer_name: str, pa, pb, rep: Report) -> None:
    """pa/pb: LayerPaint implementations."""
    if len(pa.drawings) != len(pb.drawings):
        rep.fail(f"{layer_name}: drawing count {len(pa.drawings)} != {len(pb.drawings)}")
        return
    if pa.frame_to_drawing != pb.frame_to_drawing:
        rep.fail(f"{layer_name}: frames map {pa.frame_to_drawing[:8]} != "
                 f"{pb.frame_to_drawing[:8]}")
    max_pos_err = max_nor_deg = max_col_err = max_alp_err = max_wid_err = 0.0
    for di, (da, db) in enumerate(zip(pa.drawings, pb.drawings)):
        if len(da.elements) != len(db.elements):
            rep.fail(f"{layer_name} drawing {di}: element count "
                     f"{len(da.elements)} != {len(db.elements)}")
            continue
        for ei, (ea, eb) in enumerate(zip(da.elements, db.elements)):
            if ea.brush != eb.brush:
                rep.fail(f"{layer_name} d{di} e{ei}: brush {ea.brush} != {eb.brush}")
            if ea.visible != eb.visible:
                rep.fail(f"{layer_name} d{di} e{ei}: visible {ea.visible} != "
                         f"{eb.visible}")
            if len(ea.points) != len(eb.points):
                rep.fail(f"{layer_name} d{di} e{ei}: point count "
                         f"{len(ea.points)} != {len(eb.points)}")
                continue
            biggest = da.find_biggest_stroke()
            tol_pos = 4.0 * biggest / 32767.0 + 1e-4
            tol_wid = max(4.0 * 1.7 * biggest / 32767.0, 1e-6)
            tol_col = 0.02
            tol_alp = 3.0 / 255.0
            for pi, (pta, ptb) in enumerate(zip(ea.points, eb.points)):
                for c in range(3):
                    err = abs(pta.pos[c] - ptb.pos[c])
                    max_pos_err = max(max_pos_err, err)
                    if err > tol_pos:
                        rep.fail(f"{layer_name} d{di} e{ei} p{pi} pos[{c}]: "
                                 f"{pta.pos[c]} != {ptb.pos[c]} (tol {tol_pos})")
                deg = _angle_deg(pta.nor, ptb.nor)
                max_nor_deg = max(max_nor_deg, deg)
                if deg > 2.0:
                    rep.fail(f"{layer_name} d{di} e{ei} p{pi} nor: {deg:.3f} deg")
                if ea.visible != 1:  # dir only stored for non-Always elements
                    deg = _angle_deg(pta.dir, ptb.dir)
                    max_nor_deg = max(max_nor_deg, deg)
                    if deg > 2.0:
                        rep.fail(f"{layer_name} d{di} e{ei} p{pi} dir: {deg:.3f} deg")
                for c in range(3):
                    err = abs(pta.col[c] - ptb.col[c])
                    max_col_err = max(max_col_err, err)
                    if err > tol_col:
                        rep.fail(f"{layer_name} d{di} e{ei} p{pi} col[{c}]: "
                                 f"{pta.col[c]} != {ptb.col[c]}")
                err = abs(pta.tra - ptb.tra)
                max_alp_err = max(max_alp_err, err)
                if err > tol_alp:
                    rep.fail(f"{layer_name} d{di} e{ei} p{pi} alpha: "
                             f"{pta.tra} != {ptb.tra}")
                err = abs(pta.wid - ptb.wid)
                max_wid_err = max(max_wid_err, err)
                if err > tol_wid:
                    rep.fail(f"{layer_name} d{di} e{ei} p{pi} wid: "
                             f"{pta.wid} != {ptb.wid} (tol {tol_wid})")
    rep.ok(f"  {layer_name}: drawings={len(pa.drawings)} "
           f"elements={sum(len(d.elements) for d in pa.drawings)} "
           f"points={sum(len(e.points) for d in pa.drawings for e in d.elements)} "
           f"max_pos_err={max_pos_err:.2e} max_nor_err={max_nor_deg:.3f}deg "
           f"max_col_err={max_col_err:.2e} max_alp_err={max_alp_err:.2e} "
           f"max_wid_err={max_wid_err:.2e}")


def compare_assets(a, b, name: str, rep: Report) -> None:
    ta, tb = a.type, b.type
    if ta != tb:
        rep.fail(f"{name}: asset layer type mismatch")
        return
    ia, ib = a.impl, b.impl
    if ta == LayerType.PICTURE:
        if ia.image_bytes != ib.image_bytes:
            rep.fail(f"{name}: picture blob bytes differ")
        if int(ia.asset_format) != int(ib.asset_format):
            rep.fail(f"{name}: picture format {ia.asset_format} != {ib.asset_format}")
    elif ta == LayerType.SOUND:
        if ia.audio_bytes != ib.audio_bytes:
            rep.fail(f"{name}: sound blob bytes differ")
        if int(ia.asset_format) != int(ib.asset_format):
            rep.fail(f"{name}: sound format {ia.asset_format} != {ib.asset_format}")
    elif ta == LayerType.SPAWNAREA:
        ba = ia.thumbnail_bytes or b""
        bb = ib.thumbnail_bytes or b""
        if ba != bb:
            rep.fail(f"{name}: spawn thumbnail bytes differ")
    elif ta == LayerType.PAINT:
        compare_paint(name, ia, ib, rep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    data = open(args.sample, "rb").read()
    rep = Report()

    seq_a = imm.read_bytes(data)
    out = imm.export_to_memory(seq_a)
    if args.out:
        with open(args.out, "wb") as f:
            f.write(out)
    seq_b = imm.read_bytes(out)

    # --- structure ----------------------------------------------------------
    la_all, lb_all = seq_a.all_layers(), seq_b.all_layers()
    if len(la_all) != len(lb_all):
        rep.fail(f"layer count {len(la_all)} != {len(lb_all)}")
    ta, ha, na = seq_a.get_info()
    tb, hb, nb = seq_b.get_info()
    if ta != tb:
        rep.fail(f"category type {ta} != {tb}")
    # caps are recomputed on export (hasSound bit)
    if ha != hb:
        rep.fail(f"hasSound {ha} != {hb}")
    _cmp("background", seq_a.background_color, seq_b.background_color, 1e-6, rep)
    spawn_a = seq_a.initial_spawn_area.full_name() if seq_a.initial_spawn_area else ""
    spawn_b = seq_b.initial_spawn_area.full_name() if seq_b.initial_spawn_area else ""
    if spawn_a != spawn_b:
        rep.fail(f"initial spawn area {spawn_a!r} != {spawn_b!r}")

    num_assets_a = sum(1 for l in la_all if l.type != LayerType.GROUP)
    num_assets_b = sum(1 for l in lb_all if l.type != LayerType.GROUP)
    if num_assets_a != num_assets_b:
        rep.fail(f"asset count {num_assets_a} != {num_assets_b}")

    for a, b in zip(la_all, lb_all):
        name = f"layer[{a.id}] {a.full_name()!r}"
        if a.name != b.name:
            rep.fail(f"{name}: name mismatch")
        # Quill.Viewpoint == SpawnArea
        ta_norm = "SPAWNAREA" if a.type == LayerType.SPAWNAREA else a.type.name
        tb_norm = "SPAWNAREA" if b.type == LayerType.SPAWNAREA else b.type.name
        if ta_norm != tb_norm:
            rep.fail(f"{name}: type {ta_norm} != {tb_norm}")
        _cmp(f"{name}.opacity", a.opacity, b.opacity, 1e-6, rep)
        if a.is_timeline != b.is_timeline:
            rep.fail(f"{name}: is_timeline mismatch")
        if a.duration != b.duration:
            rep.fail(f"{name}: duration {a.duration} != {b.duration}")
        if a.max_repeat_count != b.max_repeat_count:
            rep.fail(f"{name}: max_repeat {a.max_repeat_count} != {b.max_repeat_count}")
        compare_trans3d(f"{name}.transform", a.transform, b.transform, rep)
        compare_trans3d(f"{name}.pivot", a.pivot, b.pivot, rep)
        compare_timelines(name, a, b, rep)
        if a.type != LayerType.GROUP:
            compare_assets(a, b, name, rep)

    dt = time.time() - t0
    print("=" * 72)
    for line in rep.notes:
        print(line)
    print("=" * 72)
    print(f"layers: {len(la_all)}  assets: {num_assets_a}  time: {dt:.1f}s")
    print(f"file sizes: original {len(data)}, re-exported {len(out)} "
          f"({(len(out) - len(data)) / max(1, len(data)) * 100.0:+.2f}%)")
    if rep.failures:
        print(f"FAILURES ({len(rep.failures)}):")
        for f in rep.failures[:50]:
            print("  -", f)
        if len(rep.failures) > 50:
            print(f"  ... and {len(rep.failures) - 50} more")
        return 1
    print("ROUNDTRIP OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
