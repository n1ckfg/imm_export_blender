"""Port of ``libImmExporter/src/toImmersive``: serializes a
``imm.document.Sequence`` into the IMM binary container.

Top-level chunk order: Immersiv, Category, CoordSys, Performa, Sequence,
Restable, Resource.
"""

from __future__ import annotations

import zlib
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import compression as C
from .document import (AnimProperty, AssetFormat, BrushSectionType, Drawing,
                       Layer, LayerPaint, LayerPicture, LayerSound,
                       LayerSpawnArea, LayerType, Sequence, VisibilityType)
from .stream import ByteWriter
from .trans3d import Trans3d

# chunk signatures are written as plain ASCII (8 bytes)
SIG_IMMERSIV = b"Immersiv"
SIG_CATEGORY = b"Category"
SIG_COORDSYS = b"CoordSys"
SIG_PERFORMA = b"Performa"
SIG_SEQUENCE = b"Sequence"
SIG_RESTABLE = b"Restable"
SIG_RESOURCE = b"Resource"
SIG_LAYERDES = b"Layerdes"
SIG_TIMELINE = b"Timeline"

FILE_VERSION = 0x00010001

ASSET_ID_NONE = 0xFFFFFFFF

# (numChannels, interlaceBits) per stream, in wire order.  Stream 3 (box
# corner) is raw f32 and handled separately.
_STREAM_LAYOUT = [
    (1, 8),    # 0 brush
    (1, 4),    # 1 visible
    (1, 16),   # 2 numPoints
    None,      # 3 boxCorner (raw)
    (3, 16),   # 4 posDC
    (2, 11),   # 5 norDC
    (2, 11),   # 6 dirDC
    (3, 11),   # 7 colDC
    (1, 9),    # 8 alpDC
    (1, 16),   # 9 widDC
    (3, 16),   # 10 pos
    (2, 11),   # 11 nor
    (2, 11),   # 12 dir
    (3, 11),   # 13 col
    (1, 9),    # 14 alp
    (1, 16),   # 15 wid
]

# descriptor bytes as written by the C++ exporter (note posDC/pos say 15 but
# are interlaced at 16; nor/dir/col say 10 but interlaced at 11; alp says 8
# but interlaced at 9)
_COMPRESSION_DESCRIPTORS = (8, 4, 16, 8, 15, 10, 10, 10, 8, 15, 15, 10, 10, 10, 8, 15)


def _write_chunk_header(w: ByteWriter, sig: bytes) -> int:
    w.write_bytes(sig)
    return w.write_forward64()


def _write_trans3d(w: ByteWriter, t: Trans3d) -> None:
    w.write_double_array((t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w))
    w.write_double(t.scale)
    w.write_double_array(t.translation)
    w.write_uint8(t.flip)


def _write_timeline(w: ByteWriter, layer: Layer) -> None:
    off = _write_chunk_header(w, SIG_TIMELINE)
    version = 2
    w.write_uint32(version)
    # version 2 exposes all ten properties; obsolete Position/Rotation/Scale
    # are always written with zero keys
    obsolete = (AnimProperty.POSITION, AnimProperty.ROTATION, AnimProperty.SCALE)
    for prop in AnimProperty:
        keys = layer.keys.get(prop, [])
        num_keys = 0 if prop in obsolete else len(keys)
        w.write_uint16(int(prop))
        w.write_uint64(num_keys)
        if prop in obsolete:
            continue
        for key in keys:
            w.write_uint64(key.time)
            w.write_uint8(int(key.interpolation))
            if prop == AnimProperty.ACTION or prop == AnimProperty.OFFSET:
                w.write_uint32(int(key.value))
            elif prop == AnimProperty.DRAWINTIME:
                w.write_double(float(key.value))
            elif prop == AnimProperty.OPACITY:
                w.write_float(float(key.value))
            elif prop == AnimProperty.VISIBILITY or prop == AnimProperty.LOOP:
                w.write_uint8(1 if key.value else 0)
            elif prop == AnimProperty.TRANSFORM:
                _write_trans3d(w, key.value)
            else:
                raise ValueError(f"unsupported timeline property {prop}")
    w.patch64(off, w.tell() - off - 8)


def _write_paint_inline(w: ByteWriter, impl: LayerPaint, sequence: Sequence) -> None:
    w.write_uint32(impl.version)
    w.write_uint16(sequence.frame_rate)
    w.write_uint16(1)
    w.write_uint32(impl.max_repeat_count)
    w.write_uint32(len(impl.drawings))
    w.write_uint32(len(impl.frame_to_drawing))


def _write_picture_inline(w: ByteWriter, impl: LayerPicture) -> None:
    w.write_uint32(0)
    w.write_uint16(int(impl.picture_type))
    w.write_uint8(1 if impl.is_viewer_locked else 0)
    w.write_uint8(0)


def _write_sound_inline(w: ByteWriter, impl: LayerSound) -> None:
    w.write_uint32(1)
    w.write_uint8(int(impl.spatial_type))
    w.write_float(0.0)  # reserved duration
    w.write_float(impl.gain)
    w.write_uint8(1 if impl.is_looping else 0)
    w.write_uint8(0)
    w.write_uint8(int(impl.attenuation[0]))
    w.write_float(impl.attenuation[1])
    w.write_float(impl.attenuation[2])
    w.write_uint8(int(impl.modifier.type))
    if impl.modifier.type == 1:  # DirectionalCone
        w.write_float_array(impl.modifier.cone)
    elif impl.modifier.type == 2:  # DirectionalFrus
        w.write_float_array(impl.modifier.frus)


def _write_spawnarea_inline(w: ByteWriter, impl: LayerSpawnArea) -> None:
    w.write_uint32(2)
    w.write_uint8(0)
    w.write_uint8(0)
    w.write_uint8(0)
    w.write_uint8(impl.volume_type)
    if impl.volume_type == 0:
        w.write_float_array(impl.sphere)
    elif impl.volume_type == 1:
        w.write_float_array(impl.box)
    else:
        raise ValueError(f"unknown spawn area volume type {impl.volume_type}")
    flags = ((1 if impl.translate[0] else 0)
             | (2 if impl.translate[1] else 0)
             | (4 if impl.translate[2] else 0))
    w.write_uint32(flags)
    w.write_uint8(1 if impl.thumbnail_bytes else 0)
    w.write_uint8(1)
    w.write_uint8(1 if impl.tracking == 0 else 0)  # Floor -> 1


def _make_fallback_png() -> bytes:
    """Minimal valid 16x16 opaque black PNG (stdlib only)."""
    import struct as _struct
    width = height = 16
    raw = b"".join(b"\x00" + b"\x00" * (width * 3) for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        c = _struct.pack(">I", len(data)) + tag + data
        return c + _struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = _struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _quant_pos(pos, corner, biggest):
    f = ((pos[0] - corner[0]) / biggest,
         (pos[1] - corner[1]) / biggest,
         (pos[2] - corner[2]) / biggest)
    f = (min(1.0, max(0.0, f[0])), min(1.0, max(0.0, f[1])), min(1.0, max(0.0, f[2])))
    return C.bits15_vec3(f)


def _assert_range(values: Tuple[int, ...], bits: int, what: str) -> None:
    limit = 1 << bits
    for v in values:
        if v < 0 or v >= limit:
            raise ValueError(f"paint encoding: {what} value {v} does not fit in {bits} bits "
                             f"(invalid input data)")


def _encode_drawing(drawing: Drawing):
    """Port of ``tiLayerPaint::ExportAsset`` per-drawing encoding.

    Returns the 16 stream payload arrays, or None for an empty drawing.
    """
    num_elements = len(drawing.elements)
    if num_elements < 1:
        return None

    biggest = drawing.find_biggest_stroke()
    if biggest <= 0.0:
        biggest = 1.0

    brush_arr: List[int] = []
    vis_arr: List[int] = []
    npts_arr: List[int] = []
    corner_arr: List[float] = []
    pos_dc: List[int] = []
    nor_dc: List[int] = []
    dir_dc: List[int] = []
    col_dc: List[int] = []
    alp_dc: List[int] = []
    wid_dc: List[int] = []
    pos_d: List[int] = []
    nor_d: List[int] = []
    dir_d: List[int] = []
    col_d: List[int] = []
    alp_d: List[int] = []
    wid_d: List[int] = []

    enc_pos_dc = C.Size3Order1()
    enc_nor_dc = C.Size2Order1()
    enc_dir_dc = C.Size2Order1()
    enc_col_dc = C.Size3Order1()
    enc_alp_dc = C.Size1Order1()
    enc_wid_dc = C.Size1Order1()

    tot_elements = 0
    tot_points = 0

    for ele in drawing.elements:
        if len(ele.points) < 2:
            continue  # invalid stroke, skipped
        visible = VisibilityType(ele.visible)
        brush = BrushSectionType(ele.brush)
        (bmn, bmx) = ele.compute_bbox()
        corner = (float(bmn[0]), float(bmn[1]), float(bmn[2]))
        num_points = len(ele.points)

        # dedup: prevent consecutive identical quantized vertices, always
        # keeping first and last
        keep: List[int] = []
        prev_q = (-1, -1, -1)
        for i, p in enumerate(ele.points):
            qpos = _quant_pos(p.pos, corner, biggest)
            if i == 0 or qpos != prev_q or i == num_points - 1:
                keep.append(i)
            prev_q = qpos
        if len(keep) < 2:
            continue

        tot_elements += 1
        tot_points += len(keep)

        brush_arr.append(int(brush))
        vis_arr.append(int(visible))
        npts_arr.append(len(keep))
        corner_arr.extend(corner)

        enc_pos = C.Size3Order2()
        enc_nor = C.Size2Order1()
        enc_dir = C.Size2Order1()
        enc_col = C.Size3Order1()
        enc_alp = C.Size1Order1()
        enc_wid = C.Size1Order1()

        for j, idx in enumerate(keep):
            p = ele.points[idx]
            # position (15 bits)
            qdat = _quant_pos(p.pos, corner, biggest)
            _assert_range(qdat, 15, "position")
            if j == 0:
                enc_pos.reset(qdat)
                rdat = enc_pos_dc.encode(qdat)  # raw for first element of the drawing
                _assert_range(rdat, 16, "posDC")
                pos_dc.extend(rdat)
            else:
                edat = enc_pos.encode(qdat)
                _assert_range(edat, 16, "pos delta")
                pos_d.extend(edat)
            # normal (10 bits via polar)
            qdat = C.bits10_vec2(C.polar(p.nor))
            if j == 0:
                enc_nor.reset(qdat)
                rdat = enc_nor_dc.encode(qdat)
                _assert_range(rdat, 11, "norDC")
                nor_dc.extend(rdat)
            else:
                edat = enc_nor.encode(qdat)
                _assert_range(edat, 11, "nor delta")
                nor_d.extend(edat)
            # view direction (only for non-Always elements)
            if visible != VisibilityType.ALWAYS:
                qdat = C.bits10_vec2(C.polar(p.dir))
                if j == 0:
                    enc_dir.reset(qdat)
                    rdat = enc_dir_dc.encode(qdat)
                    _assert_range(rdat, 11, "dirDC")
                    dir_dc.extend(rdat)
                else:
                    edat = enc_dir.encode(qdat)
                    _assert_range(edat, 11, "dir delta")
                    dir_d.extend(edat)
            # color (10 bits of sqrt)
            col = p.col
            fdat = (min(1.0, max(0.0, math_sqrt_safe(col[0]))),
                    min(1.0, max(0.0, math_sqrt_safe(col[1]))),
                    min(1.0, max(0.0, math_sqrt_safe(col[2]))))
            qdat = C.bits10_vec3(fdat)
            if j == 0:
                enc_col.reset(qdat)
                rdat = enc_col_dc.encode(qdat)
                _assert_range(rdat, 11, "colDC")
                col_dc.extend(rdat)
            else:
                edat = enc_col.encode(qdat)
                _assert_range(edat, 11, "col delta")
                col_d.extend(edat)
            # alpha (8 bits)
            tra = min(1.0, max(0.0, float(p.tra)))
            qdat = C.bits8(tra)
            if j == 0:
                enc_alp.reset(qdat)
                rdat = enc_alp_dc.encode(qdat)
                _assert_range((rdat,), 9, "alpDC")
                alp_dc.append(rdat)
            else:
                edat = enc_alp.encode(qdat)
                _assert_range((edat,), 9, "alp delta")
                alp_d.append(edat)
            # width (15 bits of wid / (1.7*biggest))
            if p.wid_norm is not None:
                qdat = int(p.wid_norm)  # decoded point: reuse raw quantized width
            else:
                denom = 1.7 * biggest
                fdat = min(1.0, max(0.0, float(p.wid) / denom)) if denom > 0.0 else 0.0
                qdat = C.bits15(fdat)
            if j == 0:
                enc_wid.reset(qdat)
                rdat = enc_wid_dc.encode(qdat)
                _assert_range((rdat,), 16, "widDC")
                wid_dc.append(rdat)
            else:
                edat = enc_wid.encode(qdat)
                _assert_range((edat,), 16, "wid delta")
                wid_d.append(edat)

    assert len(brush_arr) == tot_elements
    assert len(npts_arr) == tot_elements
    assert len(pos_dc) == tot_elements * 3
    assert len(pos_d) == (tot_points - tot_elements) * 3

    streams = [
        brush_arr, vis_arr, npts_arr, corner_arr,
        pos_dc, nor_dc, dir_dc, col_dc, alp_dc, wid_dc,
        pos_d, nor_d, dir_d, col_d, alp_d, wid_d,
    ]
    return (tot_elements, tot_points, biggest, streams)


def math_sqrt_safe(v: float) -> float:
    if v < 0.0:
        return 0.0
    return v ** 0.5


def _write_stream(w: ByteWriter, values, num_points: int, num_channels: int,
                  num_bits: int) -> None:
    """Interlaced + zlib compressed stream with u32 length prefix."""
    if num_points == 0 or len(values) == 0:
        w.write_uint32(0)
        return
    data = np.asarray(values, dtype=np.uint16)
    packed = C.interlace(data, num_points, num_channels, num_bits)
    comp = zlib.compress(packed, 9)
    w.write_uint32(len(comp))
    w.write_bytes(comp)


def _write_stream_raw_f32(w: ByteWriter, values) -> None:
    if len(values) == 0:
        w.write_uint32(0)
        return
    data = np.asarray(values, dtype="<f4").tobytes()
    comp = zlib.compress(data, 9)
    w.write_uint32(len(comp))
    w.write_bytes(comp)


def _write_paint_asset(w: ByteWriter, impl: LayerPaint) -> None:
    w.write_uint32_array(impl.frame_to_drawing)
    for drawing in impl.drawings:
        encoded = _encode_drawing(drawing)
        if encoded is None:
            w.write_uint32(0)
            continue
        tot_elements, tot_points, biggest, streams = encoded
        w.write_uint32(tot_elements)
        w.write_uint32(tot_points)
        w.write_float(biggest)
        w.write_uint32(1)  # compression type: zlib
        for d in _COMPRESSION_DESCRIPTORS:
            w.write_uint8(d)
        for si, stream in enumerate(streams):
            if si == 3:
                _write_stream_raw_f32(w, stream)
            else:
                num_channels, num_bits = _STREAM_LAYOUT[si]
                count = tot_elements if si < 10 else tot_points - tot_elements
                _write_stream(w, stream, count, num_channels, num_bits)


def _write_picture_asset(w: ByteWriter, impl: LayerPicture) -> None:
    if not impl.image_bytes:
        raise ValueError("picture layer has no image bytes")
    fmt = int(impl.asset_format)
    if fmt not in (1, 2):
        raise ValueError(f"unsupported picture asset format {fmt}")
    w.write_uint32(fmt)
    w.write_blob(impl.image_bytes)


def _write_sound_asset(w: ByteWriter, impl: LayerSound) -> None:
    if not impl.audio_bytes:
        raise ValueError("sound layer has no audio bytes")
    fmt = int(impl.asset_format)
    if fmt not in (3, 4, 5):
        raise ValueError(f"unsupported sound asset format {fmt}")
    w.write_uint32(fmt)
    if fmt == 5:  # OPUS
        if impl.num_channels is None:
            raise ValueError("OPUS sound asset requires num_channels")
        w.write_uint32(int(impl.num_channels))
    w.write_blob(impl.audio_bytes)


def _write_spawnarea_asset(w: ByteWriter, impl: LayerSpawnArea) -> None:
    if impl.thumbnail_bytes:
        fmt = int(impl.thumbnail_format)
        if fmt not in (1, 2):
            raise ValueError(f"unsupported spawn area thumbnail format {fmt}")
        w.write_uint32(fmt)
        w.write_blob(impl.thumbnail_bytes)
    else:
        w.write_uint32(int(AssetFormat.PNG))
        w.write_blob(_make_fallback_png())


def _export_layer(w: ByteWriter, layer: Layer, delayed: List[Tuple[Layer, int]],
                  sequence: Sequence) -> None:
    layer_off = _write_chunk_header(w, SIG_LAYERDES)
    w.write_uint32(1)  # version
    _write_trans3d(w, layer.transform)
    _write_trans3d(w, layer.pivot)
    w.write_float(layer.opacity)
    w.write_uint8(1 if layer.is_timeline else 0)
    w.write_uint64(layer.duration)
    w.write_uint32(layer.max_repeat_count)
    w.write_string(layer.name)

    from .document import LAYER_TYPE_NAMES
    if layer.type not in LAYER_TYPE_NAMES:
        raise ValueError(f"unknown layer type {layer.type}")
    w.write_string(LAYER_TYPE_NAMES[layer.type])

    asset_id_off = w.write_forward32(ASSET_ID_NONE)

    _write_timeline(w, layer)

    lt = layer.type
    if lt == LayerType.GROUP:
        num_off = w.write_forward32(len(layer.children))
        for child in layer.children:
            _export_layer(w, child, delayed, sequence)
        w.patch32(num_off, len(layer.children))
    elif lt in (LayerType.PAINT, LayerType.PICTURE, LayerType.SOUND, LayerType.SPAWNAREA):
        if lt == LayerType.PAINT:
            _write_paint_inline(w, layer.impl, sequence)
        elif lt == LayerType.PICTURE:
            _write_picture_inline(w, layer.impl)
        elif lt == LayerType.SOUND:
            _write_sound_inline(w, layer.impl)
        else:
            _write_spawnarea_inline(w, layer.impl)
        asset_id = len(delayed)
        w.patch32(asset_id_off, asset_id)
        delayed.append((layer, -1))  # table offset patched in the Restable pass
    else:
        raise NotImplementedError(
            f"layer type {LAYER_TYPE_NAMES.get(lt, lt)} is not supported by the "
            f"IMM exporter (Model/Effect/Reference/Instance)")

    w.patch64(layer_off, w.tell() - layer_off - 8)


def export_to_memory(sequence: Sequence) -> bytes:
    if not isinstance(sequence, Sequence):
        raise TypeError("export_to_memory expects a Sequence")
    w = ByteWriter()

    # --- Immersiv -----------------------------------------------------------
    w.write_bytes(SIG_IMMERSIV)
    w.write_uint64(4)
    w.write_uint32(FILE_VERSION)

    # --- Category -----------------------------------------------------------
    sq_type, has_sound, _num_sa = sequence.get_info()
    w.write_bytes(SIG_CATEGORY)
    w.write_uint64(4)
    w.write_uint8(int(sq_type))
    w.write_uint8(2 if has_sound else 0)
    w.write_uint16(0)

    # --- CoordSys -----------------------------------------------------------
    w.write_bytes(SIG_COORDSYS)
    w.write_uint64(2)
    w.write_uint8(0)  # units: meters
    w.write_uint8(0)  # axes: Y up

    # --- Performa -----------------------------------------------------------
    w.write_bytes(SIG_PERFORMA)
    w.write_uint64(32)
    reqs = sequence.requirements
    if len(reqs) != 4:
        raise ValueError("requirements must have 4 entries")
    for r in reqs:
        w.write_uint64(r)

    # --- Sequence -----------------------------------------------------------
    seq_size_off = _write_chunk_header(w, SIG_SEQUENCE)
    spawn = sequence.initial_spawn_area
    w.write_string(sequence.full_name(spawn) if spawn is not None else "")
    w.write_float_array(sequence.background_color)
    delayed: List[Tuple[Layer, int]] = []
    _export_layer(w, sequence.root, delayed, sequence)
    w.patch64(seq_size_off, w.tell() - seq_size_off - 8)

    # --- Restable -----------------------------------------------------------
    num = len(delayed)
    w.write_bytes(SIG_RESTABLE)
    w.write_uint64(num * 20 + 4)
    w.write_uint32(num)
    table_offsets: List[int] = []
    for layer, _ in delayed:
        w.write_uint32(layer.id)
        table_offsets.append(w.write_forward64())  # file offset
        w.write_forward64()  # byte size

    # --- Resource -----------------------------------------------------------
    res_size_off = _write_chunk_header(w, SIG_RESOURCE)
    for i, (layer, _) in enumerate(delayed):
        asset_offset = w.tell()
        lt = layer.type
        if lt == LayerType.PAINT:
            _write_paint_asset(w, layer.impl)
        elif lt == LayerType.PICTURE:
            _write_picture_asset(w, layer.impl)
        elif lt == LayerType.SOUND:
            _write_sound_asset(w, layer.impl)
        elif lt == LayerType.SPAWNAREA:
            _write_spawnarea_asset(w, layer.impl)
        else:
            raise NotImplementedError(f"no asset serializer for layer type {lt}")
        asset_size = w.tell() - asset_offset
        w.patch64(table_offsets[i], asset_offset)
        w.patch64(table_offsets[i] + 8, asset_size)
    w.patch64(res_size_off, w.tell() - res_size_off - 8)

    return w.getvalue()


def export_to_file(sequence: Sequence, path: str,
                   on_progress: Optional[Callable[[float], None]] = None) -> None:
    data = export_to_memory(sequence)
    with open(path, "wb") as f:
        f.write(data)
    if on_progress:
        on_progress(100.0)
