#!/usr/bin/env python3
"""IMM file inspector.

Usage: python3 tools/imm_inspect.py FILE [--json] [--paint] [--limit N]

Prints a chunk table, asset table and layer tree with key counts and paint
stats.  Exits non-zero if validation reports problems.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import imm  # noqa: E402
from imm.import_imm import decode_paint_drawing  # noqa: E402

_SIG_ORDER = ["Immersiv", "Category", "CoordSys", "Performa", "Sequence",
              "Restable", "Resource"]


def _chunk_table(info) -> list[str]:
    out = []
    out.append(f"file size: {info['file_size']}")
    out.append("chunks:")
    for ch in info["chunks"]:
        out.append(f"  {ch['signature']:<9} @ {ch['offset']:>9}  {ch['size']:>9} bytes")
    out.append(f"version: {info['version']:#010x}")
    if info["category"]:
        out.append(f"category: type={info['category']['type']} "
                   f"caps={info['category']['caps']:#04x}")
    if info["coordsys"]:
        out.append(f"coordsys: units={info['coordsys']['units']} "
                   f"axes={info['coordsys']['axes']}")
    if info["performance"]:
        out.append(f"performance: {info['performance']}")
    if info["background"] is not None:
        out.append(f"background: ({', '.join(f'{v:.6g}' for v in info['background'])})")
    out.append(f"initial spawn area: {info['initial_spawn_area']!r}")
    out.append(f"resource chunk: {info['resource']}")
    return out


def _asset_table(info, limit: int) -> list[str]:
    out = []
    out.append(f"restable: {len(info['restable'])} assets")
    for e in info["restable"][:limit]:
        out.append(f"  [{e['index']:>2}] layerID {e['layer_id']:>3}  "
                   f"offset {e['offset']:>9}  size {e['size']:>9}")
    if len(info["restable"]) > limit:
        out.append(f"  ... {len(info['restable']) - limit} more")
    return out


def _layer_tree(info, limit: int, paint: bool) -> list[str]:
    out = []

    def walk(rec, depth):
        if depth > limit:
            return
        pad = "  " * depth
        tl = rec["timeline"]
        keys = " ".join(
            f"{p['id']}:{p['num_keys']}" for p in tl["properties"] if p["num_keys"])
        extra = ""
        if rec["type"] != 0 and rec.get("inline"):
            extra = f" asset={rec['asset_id']} inline={_inline_summary(rec['inline'])}"
        out.append(f"{pad}[{rec.get('layer_id', '?'):>2}] {rec['name']} "
                   f"({rec['type_name']}){extra} tl_v{tl['version']} keys[{keys}]")
        for ch in (rec.get("children") or []):
            walk(ch, depth + 1)

    child_ids = {id(ch) for rec in info["layers"] for ch in (rec.get("children") or [])}
    for rec in info["layers"]:
        if id(rec) not in child_ids:
            walk(rec, 0)
    return out


def _inline_summary(inline: dict) -> str:
    if "num_drawings" in inline:
        return (f"paint v{inline['version']} fps={inline['fps']} "
                f"drawings={inline['num_drawings']} frames={inline['num_frames']}")
    if "picture_type" in inline:
        return f"picture type={inline['picture_type']} locked={inline['is_viewer_locked']}"
    if "spatial_type" in inline:
        return (f"sound type={inline['spatial_type']} gain={inline['gain']:.3g} "
                f"loop={inline['is_looping']} "
                f"atten={inline['attenuation']} modifier={inline['modifier']}")
    if "volume_type" in inline:
        vol = inline.get("sphere") or inline.get("box")
        return (f"spawn v{inline['version']} vol={inline['volume_type']} {vol} "
                f"floor={inline['tracking'] == 0}")
    return str(inline)


def _asset_summaries(info, limit: int, paint: bool, data: bytes) -> list[str]:
    out = []
    out.append(f"assets: {len(info['assets'])}")
    for a in info["assets"][:limit]:
        head = (f"  [{a['index']:>2}] {a['layer']!r} "
                f"off={a['offset']} size={a['size']}")
        if a.get("error"):
            out.append(f"{head} ERROR: {a['error']}")
            continue
        t = a.get("type")
        detail = ""
        if t == 1:  # paint
            nd = len(a.get("drawings", []))
            te = sum(d.get("num_elements", 0) for d in a.get("drawings", []))
            tp = sum(d.get("tot_points", 0) or 0 for d in a.get("drawings", []))
            detail = f"paint drawings={nd} elements={te} points={tp}"
            if paint and data is not None:
                detail += " " + _decoded_paint_stats(a, data)
        elif t == 4:
            detail = f"picture format={_ASSET_FORMATS.get(a.get('format'))}"
        elif t == 5:
            detail = (f"sound format={_ASSET_FORMATS.get(a.get('format'))}"
                      + (f" channels={a['num_channels']}" if "num_channels" in a else ""))
        elif t == 8:
            detail = f"spawn format={_ASSET_FORMATS.get(a.get('format'))}"
        out.append(f"{head} {detail}")
    if len(info["assets"]) > limit:
        out.append(f"  ... {len(info['assets']) - limit} more")
    return out


_ASSET_FORMATS = {0: "NONE", 1: "PNG", 2: "JPG", 3: "WAV", 4: "OGG", 5: "OPUS", None: "-"}


def _decoded_paint_stats(asset: dict, data: bytes) -> str:
    """Decode each drawing (bounding box + points) for a paint asset."""
    offs = asset["offset"]
    size = asset["size"]
    blob = data[offs:offs + size]
    version = asset.get("_version", 1)
    parts = []
    for d in asset.get("drawings", []):
        if d.get("num_elements", 0) == 0:
            parts.append(f"d{d['drawing']}:empty")
            continue
        try:
            dr = decode_paint_drawing(blob, d["offset_in_asset"] - offs, version)
        except Exception as e:  # noqa: BLE001
            parts.append(f"d{d['drawing']}:ERR({e})")
            continue
        bbox = dr.compute_bounding_box()
        npts = sum(len(e.points) for e in dr.elements)
        parts.append(f"d{d['drawing']}:elems={len(dr.elements)} pts={npts} "
                     f"bbox={_fmt_bbox(bbox)}")
    return "decoded[" + " ".join(parts) + "]"


def _fmt_bbox(bbox) -> str:
    if bbox is None:
        return "none"
    (mn, mx) = bbox
    return ("(" + ",".join(f"{v:.3f}" for v in mn) + ")..("
            + ",".join(f"{v:.3f}" for v in mx) + ")")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file")
    ap.add_argument("--json", action="store_true", help="print inspect_bytes JSON")
    ap.add_argument("--paint", action="store_true",
                    help="decode paint drawings (bounding boxes)")
    ap.add_argument("--limit", type=int, default=1000,
                    help="max entries per section")
    args = ap.parse_args()

    with open(args.file, "rb") as f:
        data = f.read()

    info = imm.inspect_bytes(data)
    if args.paint:
        # attach paint version for the decoder
        for a in info["assets"]:
            for lr in info["layers"]:
                if lr.get("full_name") == a["layer"] and lr.get("inline"):
                    a["_version"] = lr["inline"].get("version", 1)
                    break

    if args.json:
        print(json.dumps(info, indent=2, default=str))
    else:
        for line in _chunk_table(info):
            print(line)
        print()
        for line in _asset_table(info, args.limit):
            print(line)
        print()
        for line in _layer_tree(info, args.limit, args.paint):
            print(line)
        print()
        for line in _asset_summaries(info, args.limit, args.paint, data):
            print(line)

    problems = imm.validate_bytes(data)
    if problems:
        print()
        print(f"VALIDATION PROBLEMS ({len(problems)}):")
        for p in problems:
            print("  -", p)
        return 1
    if not args.json:
        print()
        print(f"validation: 0 problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
