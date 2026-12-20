"""Port of ``libImmImporter/src/fromImmersive``: decodes IMM container files
into ``imm.document.Sequence`` objects, plus a lightweight structural
inspector and a never-crashing validator.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import compression as C
from .document import (AnimKey, AnimProperty, AssetFormat, AttenuationType,
                       BrushSectionType, Drawing, Element, Interpolation,
                       Layer, LayerPaint, LayerPicture, LayerSound,
                       LayerSpawnArea, LayerType, ModifierType, PictureType,
                       Point, Sequence, SequenceType, SoundModifier,
                       SpatialType, SpawnTracking, TYPE_NAME_TO_LAYER_TYPE,
                       VisibilityType)
from .stream import ByteReader
from .tick import is_framerate_allowed
from .trans3d import Quat, Trans3d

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

# per-stream (channels, interlaceBits, scope) in wire order;
# scope 0 = per element, 1 = per delta point, 2 = raw f32 box corner
_PAINT_STREAMS_V1 = [
    (1, 8, 0), (1, 4, 0), (1, 16, 0), (0, 0, 2),
    (3, 16, 0), (2, 11, 0), (2, 11, 0), (3, 11, 0), (1, 9, 0), (1, 16, 0),
    (3, 16, 1), (2, 11, 1), (2, 11, 1), (3, 11, 1), (1, 9, 1), (1, 16, 1),
]
_PAINT_DESCRIPTORS_V1 = (8, 4, 16, 8, 15, 10, 10, 10, 8, 15, 15, 10, 10, 10, 8, 15)
_PAINT_STREAMS_V0 = [
    (1, 8, 0), (1, 4, 0), (1, 16, 0), (0, 0, 2),
    (3, 13, 0), (2, 11, 0), (2, 11, 0), (3, 11, 0), (1, 9, 0), (1, 16, 0),
    (3, 14, 1), (2, 11, 1), (2, 11, 1), (3, 11, 1), (1, 9, 1), (1, 16, 1),
]
_PAINT_DESCRIPTORS_V0 = (8, 4, 16, 8, 12, 10, 10, 10, 8, 15, 12, 10, 10, 10, 8, 15)


class ImmParseError(ValueError):
    pass


# ---------------------------------------------------------------------------
# trans3d helpers


def _read_trans3d(r: ByteReader) -> Trans3d:
    qx, qy, qz, qw = r.read_double_array(4)
    scale = r.read_double()
    tx, ty, tz = r.read_double_array(3)
    flip = r.read_uint8()
    if flip > 3:
        raise ImmParseError(f"trans3d flip value {flip} out of range")
    return Trans3d(Quat(qx, qy, qz, qw), scale, flip, (tx, ty, tz))


def _trans3d_to_dict(t: Trans3d) -> Dict[str, Any]:
    return {
        "rotation": list(t.rotation.as_tuple()),
        "scale": t.scale,
        "translation": list(t.translation),
        "flip": int(t.flip),
    }


def _maxprop_count(version: int) -> int:
    if version == 0:
        return 7
    if version == 1:
        return 9
    return 10


class _KeySink:
    """Collects timeline keys without owning them (inspect mode)."""

    def __init__(self) -> None:
        self.transform = Trans3d.identity()
        self.keys: Dict[int, List[AnimKey]] = {}


def _read_timeline(r: ByteReader, sink, collect_keys: List[Dict[str, Any]]) -> int:
    """``fiLayer::ReadTimeline``.

    ``sink`` is either a real Layer (keys are added, legacy Position/Rotation/
    Scale keys are merged into Transform keys) or a ``_KeySink`` (inspect).
    """
    sig = r.read_bytes(8)
    if sig != SIG_TIMELINE:
        raise ImmParseError(f"expected Timeline chunk, got {sig!r}")
    size = r.read_uint64()
    end = r.tell() + size
    version = r.read_uint32()
    if version > 2:
        raise ImmParseError(f"timeline version {version} not supported")

    legacy: Dict[int, List[Tuple[int, Any, Interpolation]]] = {2: [], 3: [], 4: []}
    merge = not isinstance(sink, _KeySink)

    max_props = _maxprop_count(version)
    for i in range(max_props):
        aid = r.read_uint16()
        num_keys = r.read_uint64()
        if aid != i:
            raise ImmParseError(f"timeline property id {aid} out of order (expected {i})")
        if num_keys > 1000000:
            raise ImmParseError(f"timeline property {i} has absurd key count {num_keys}")
        entry: Dict[str, Any] = {"id": int(i), "num_keys": int(num_keys), "keys": []}
        collect_keys.append(entry)
        for _ in range(num_keys):
            time = r.read_uint64()
            interp_raw = r.read_uint8()
            if interp_raw > 6:
                raise ImmParseError(f"interpolation {interp_raw} out of range")
            interp = Interpolation(interp_raw)
            if i == AnimProperty.VISIBILITY or i == AnimProperty.LOOP:
                value = (r.read_uint8() == 1)
            elif i == AnimProperty.OPACITY:
                value = r.read_float()
            elif i == AnimProperty.DRAWINTIME:
                value = r.read_double()
            elif i == AnimProperty.ACTION or i == AnimProperty.OFFSET:
                value = r.read_uint32()
            elif i == AnimProperty.TRANSFORM:
                value = _read_trans3d(r)
            elif i in (AnimProperty.POSITION, AnimProperty.ROTATION):
                value = tuple(float(v) for v in r.read_double_array(3 if i == 2 else 4))
            elif i == AnimProperty.SCALE:
                value = r.read_double()
            else:
                raise ImmParseError(f"unknown timeline property {i}")

            kd = {"time": int(time), "interpolation": int(interp)}
            if isinstance(value, Trans3d):
                kd["value"] = _trans3d_to_dict(value)
            elif isinstance(value, tuple):
                kd["value"] = list(value)
            else:
                kd["value"] = value
            entry["keys"].append(kd)

            if merge:
                if i in legacy and version < 2:
                    legacy[i].append((int(time), value, interp))
                else:
                    sink.add_key(int(time), AnimProperty(i), value, interp)
            else:
                sink.keys.setdefault(int(i), []).append(AnimKey(time, value, interp))
        if num_keys == 0 and i == AnimProperty.VISIBILITY:
            # importer behavior: default Visibility=true key at time 0
            if merge:
                sink.add_key(0, AnimProperty.VISIBILITY, True, Interpolation.NONE)
            else:
                sink.keys.setdefault(int(i), []).append(
                    AnimKey(0, True, Interpolation.NONE))

    if merge:
        _merge_legacy_transform_keys(sink, legacy)
    if r.tell() != end:
        raise ImmParseError(f"timeline payload not fully consumed "
                            f"({end - r.tell()} bytes left)")
    return version


def _merge_legacy_transform_keys(layer: Layer, legacy) -> None:
    for time, value, interp in legacy[AnimProperty.POSITION]:
        t = layer.transform.copy()
        t.translation = tuple(value)
        layer.add_key(time, AnimProperty.TRANSFORM, t, interp)
    for time, value, interp in legacy[AnimProperty.ROTATION]:
        existing = layer.get_anim_key_at(AnimProperty.TRANSFORM, time)
        if existing is None:
            t = layer.transform.copy()
            t.rotation = Quat(*value)
            layer.add_key(time, AnimProperty.TRANSFORM, t, interp)
        else:
            t = existing.value
            t.rotation = Quat(*value)
            existing.interpolation = interp
    for time, value, interp in legacy[AnimProperty.SCALE]:
        existing = layer.get_anim_key_at(AnimProperty.TRANSFORM, time)
        if existing is None:
            t = layer.transform.copy()
            t.scale = float(value)
            layer.add_key(time, AnimProperty.TRANSFORM, t, interp)
        else:
            t = existing.value
            t.scale = float(value)
            existing.interpolation = interp


# ---------------------------------------------------------------------------
# paint decoding


def decode_paint_drawing(asset: bytes, offset: int, version: int,
                         problems: Optional[List[str]] = None,
                         collect: Optional[Dict[str, Any]] = None) -> Drawing:
    """Port of ``fiLayerPaint::ReadDrawing``.

    ``asset`` is the paint asset payload and ``offset`` the drawing's start
    inside it.  ``problems`` collects non-fatal issues (when given, out-of-
    range problems are appended instead of raised where sensible).
    """
    r = ByteReader(asset, offset)
    num_elements = r.read_uint32()
    drawing = Drawing()
    if collect is not None:
        collect["num_elements"] = int(num_elements)
    if num_elements == 0:
        if collect is not None:
            collect["tot_points"] = 0
            collect["biggest_stroke"] = None
        return drawing
    tot_points = r.read_uint32()
    biggest = r.read_float()
    if collect is not None:
        collect["tot_points"] = int(tot_points)
        collect["biggest_stroke"] = float(biggest)

    if version == 1:
        streams_spec, desc = _PAINT_STREAMS_V1, _PAINT_DESCRIPTORS_V1
        pos_bits = 15
        ibits_pos = C.ibits15_vec3
    elif version == 0:
        streams_spec, desc = _PAINT_STREAMS_V0, _PAINT_DESCRIPTORS_V0
        pos_bits = 12
        ibits_pos = C.ibits12_vec3
    else:
        raise ImmParseError(f"paint version {version} not supported")

    comp_type = r.read_uint32()
    if comp_type != 1:
        raise ImmParseError(f"paint compression type {comp_type} != 1 (zlib)")
    raw_desc = tuple(r.read_uint8() for _ in range(16))
    if raw_desc != desc:
        raise ImmParseError(f"paint descriptor bytes {raw_desc} != expected {desc}")

    num_delta = tot_points - num_elements

    def read_stream(si: int) -> np.ndarray:
        ch, bits, per = streams_spec[si]
        nb = r.read_uint32()
        npts = num_elements if per == 0 else num_delta
        if nb == 0:
            if per == 2:
                return np.zeros(num_elements * 3, dtype=np.float64)
            return np.zeros(npts * ch, dtype=np.uint16)
        comp = r.read_bytes(nb)
        try:
            raw = zlib.decompress(comp)
        except zlib.error as e:
            raise ImmParseError(f"paint stream zlib error: {e}") from None
        if per == 2:
            if len(raw) != num_elements * 12:
                raise ImmParseError(f"corner stream decompressed to {len(raw)} bytes, "
                                    f"expected {num_elements * 12}")
            return np.frombuffer(raw, dtype="<f4").astype(np.float64)
        return C.deinterlace16(raw, npts, ch, bits, np.uint16)

    s = [read_stream(si) for si in range(16)]

    if int(s[2].sum(dtype=np.int64)) != int(tot_points):
        raise ImmParseError(f"paint drawing: sum(numPoints)={int(s[2].sum())} "
                            f"!= totPoints={tot_points}")

    s_brush, s_vis, s_npts, s_corner = s[0], s[1], s[2], s[3]
    s_posdc, s_nordc, s_dirdc, s_coldc, s_alpdc, s_widdc = s[4], s[5], s[6], s[7], s[8], s[9]
    s_pos, s_nor, s_dir, s_col, s_alp, s_wid = s[10], s[11], s[12], s[13], s[14], s[15]

    # DC decoders persist across elements (first element stores raw values);
    # delta decoders are reset at the first point of every element
    dec_pos_dc = C.Size3Order1()
    dec_nor_dc = C.Size2Order1()
    dec_dir_dc = C.Size2Order1()
    dec_col_dc = C.Size3Order1()
    dec_alp_dc = C.Size1Order1()
    dec_wid_dc = C.Size1Order1()
    # delta decoders (reset with the first point's value of every element,
    # matching fiLayerPaint::ReadDrawing's encoderPos.reset(qdat) call)
    dec_pos = C.Size3Order2()
    dec_nor = C.Size2Order1()
    dec_dir = C.Size2Order1()
    dec_col = C.Size3Order1()
    dec_alp = C.Size1Order1()
    dec_wid = C.Size1Order1()

    p_idx = 0        # index into the per-point delta streams
    dir_dc_idx = 0   # index into dirDC (non-Always elements only)
    dir_d_idx = 0    # index into the dir delta stream (non-Always elements only)

    for e in range(num_elements):
        npts = int(s_npts[e])
        brush = int(s_brush[e])
        visible = int(s_vis[e])
        if brush > 4:
            raise ImmParseError(f"paint brush type {brush} out of range (element {e})")
        if visible > 1:
            raise ImmParseError(f"paint visibility {visible} out of range (element {e})")
        corner = (float(s_corner[e * 3]), float(s_corner[e * 3 + 1]),
                  float(s_corner[e * 3 + 2]))
        points: List[Point] = []
        for k in range(npts):
            d = p_idx  # delta stream index for this point (valid when k > 0)
            # position
            if k == 0:
                sdat = (int(s_posdc[e * 3]), int(s_posdc[e * 3 + 1]), int(s_posdc[e * 3 + 2]))
                q = dec_pos_dc.decode(sdat)
                dec_pos.reset(q)
            else:
                q = dec_pos.decode((int(s_pos[d * 3]), int(s_pos[d * 3 + 1]),
                                    int(s_pos[d * 3 + 2])))
            for c in range(3):
                if q[c] < 0 or q[c] >= (1 << pos_bits):
                    raise ImmParseError(
                        f"paint position quantized value {q[c]} outside {pos_bits} bits "
                        f"(element {e}, point {k}, channel {c})")
            fpos = ibits_pos(q)
            pos = (corner[0] + biggest * fpos[0],
                   corner[1] + biggest * fpos[1],
                   corner[2] + biggest * fpos[2])
            # normal
            if k == 0:
                sdat = (int(s_nordc[e * 2]), int(s_nordc[e * 2 + 1]))
                qn = dec_nor_dc.decode(sdat)
                dec_nor.reset(qn)
            else:
                qn = dec_nor.decode((int(s_nor[d * 2]), int(s_nor[d * 2 + 1])))
            for c in range(2):
                if qn[c] < 0 or qn[c] >= (1 << 10):
                    raise ImmParseError(
                        f"paint normal quantized value {qn[c]} outside 10 bits "
                        f"(element {e}, point {k})")
            nor = C.ipolar(C.ibits10_vec2(qn))
            # view direction (only non-Always elements carry dir streams)
            if visible != int(VisibilityType.ALWAYS):
                if k == 0:
                    sdat = (int(s_dirdc[dir_dc_idx * 2]), int(s_dirdc[dir_dc_idx * 2 + 1]))
                    dir_dc_idx += 1
                    qd = dec_dir_dc.decode(sdat)
                    dec_dir.reset(qd)
                else:
                    qd = dec_dir.decode((int(s_dir[dir_d_idx * 2]),
                                         int(s_dir[dir_d_idx * 2 + 1])))
                    dir_d_idx += 1
                for c in range(2):
                    if qd[c] < 0 or qd[c] >= (1 << 10):
                        raise ImmParseError(
                            f"paint direction quantized value {qd[c]} outside 10 bits "
                            f"(element {e}, point {k})")
                dr = C.ipolar(C.ibits10_vec2(qd))
            else:
                dr = (0.0, 0.0, -1.0)
            # color
            if k == 0:
                sdat = (int(s_coldc[e * 3]), int(s_coldc[e * 3 + 1]), int(s_coldc[e * 3 + 2]))
                qc = dec_col_dc.decode(sdat)
                dec_col.reset(qc)
            else:
                qc = dec_col.decode((int(s_col[d * 3]), int(s_col[d * 3 + 1]),
                                     int(s_col[d * 3 + 2])))
            for c in range(3):
                if qc[c] < 0 or qc[c] >= (1 << 10):
                    raise ImmParseError(
                        f"paint color quantized value {qc[c]} outside 10 bits "
                        f"(element {e}, point {k})")
            fc = C.ibits10_vec3(qc)
            col = (fc[0] * fc[0], fc[1] * fc[1], fc[2] * fc[2])
            # alpha
            if k == 0:
                qa = dec_alp_dc.decode(int(s_alpdc[e]))
                dec_alp.reset(qa)
            else:
                qa = dec_alp.decode(int(s_alp[d]))
            if qa < 0 or qa >= (1 << 8):
                raise ImmParseError(
                    f"paint alpha quantized value {qa} outside 8 bits (element {e})")
            tra = C.ibits8(qa)
            # width (stored as raw quantized int; the float width is derived)
            if k == 0:
                qw = dec_wid_dc.decode(int(s_widdc[e]))
                dec_wid.reset(qw)
            else:
                qw = dec_wid.decode(int(s_wid[d]))
            if qw < 0 or qw >= (1 << 15):
                raise ImmParseError(
                    f"paint width quantized value {qw} outside 15 bits (element {e})")
            wid = C.ibits15(qw) * (1.7 * biggest)
            points.append(Point(pos, nor, dr, col, tra, wid, wid_norm=qw))
            if k > 0:
                p_idx += 1
        drawing.elements.append(Element(points, BrushSectionType(brush),
                                        VisibilityType(visible)))
    return drawing


def _apply_inline(impl, inline: Dict[str, Any], lt: LayerType) -> None:
    """Fill the inline (non-asset) fields of a freshly created implementation."""
    if lt == LayerType.PICTURE:
        impl.picture_type = PictureType(inline["picture_type"])
        impl.is_viewer_locked = bool(inline["is_viewer_locked"])
    elif lt == LayerType.SOUND:
        impl.spatial_type = SpatialType(inline["spatial_type"])
        impl.gain = float(inline["gain"])
        impl.is_looping = bool(inline["is_looping"])
        att = inline["attenuation"]
        impl.attenuation = (AttenuationType(int(att[0])), float(att[1]), float(att[2]))
        mod = inline["modifier"]
        impl.modifier = SoundModifier(
            ModifierType(int(mod["type"])),
            cone=tuple(mod.get("cone", (0.0, 0.0, 0.0))),
            frus=tuple(mod.get("frus", (0.0, 0.0, 0.0, 0.0))))
    elif lt == LayerType.SPAWNAREA:
        impl.version = int(inline["version"])
        impl.volume_type = int(inline["volume_type"])
        if "sphere" in inline:
            impl.sphere = tuple(inline["sphere"])
        if "box" in inline:
            impl.box = tuple(inline["box"])
        impl.translate = tuple(bool(v) for v in inline["translate"])
        impl.tracking = SpawnTracking(int(inline["tracking"]))


def _load_paint_asset(asset: bytes, impl: LayerPaint,
                      problems: Optional[List[str]] = None,
                      collect: Optional[List[Dict[str, Any]]] = None) -> None:
    """Port of ``fiLayerPaint::ReadAsset`` followed by a ``ReadDrawing`` pass
    over every drawing."""
    r = ByteReader(asset)
    frames = r.read_uint32_array(impl.get_num_frames())
    impl.frame_to_drawing = [int(f) for f in frames]
    version = impl.version
    streams_spec = _PAINT_STREAMS_V1 if version == 1 else _PAINT_STREAMS_V0
    for drawing_id in range(impl.get_num_drawings()):
        offset = r.tell()
        c: Optional[Dict[str, Any]] = None
        if collect is not None:
            collect.append({"drawing": drawing_id, "offset": offset})
            c = collect[-1]
        drawing = decode_paint_drawing(asset, offset, version, problems, c)
        impl.drawings[drawing_id] = drawing
        # skip through the drawing's binary payload to reach the next one
        r.seek(offset)
        ne = r.read_uint32()
        if ne == 0:
            continue
        r.read_uint32()   # totPoints
        r.read_float()    # biggestStroke
        r.read_uint32()   # compression type
        r.read_bytes(16)  # descriptors
        for (ch, bits, per) in streams_spec:
            nb = r.read_uint32()
            r.seek(r.tell() + nb)


def _read_blob_clamped(r: ByteReader, notes: Optional[List[str]] = None,
                       what: str = "blob") -> Tuple[bytes, int]:
    """Reads a u64-length blob, clamped to the reader's end.

    Some Quill-authored files declare blob lengths that overrun the asset's
    restable size (e.g. sample1.imm's picture asset); the restable bounds are
    authoritative, so the read is clamped and the declared value kept for
    reporting.
    """
    declared = r.read_uint64()
    avail = r.remaining()
    if declared > avail:
        if notes is not None:
            notes.append(f"{what} length field {declared} exceeds asset bounds "
                         f"by {declared - avail} bytes; clamped")
        data = r.read_bytes(avail)
    else:
        data = r.read_bytes(declared)
    return data, declared


def _read_asset_picture(r: ByteReader, impl: LayerPicture) -> None:
    fmt = r.read_uint32()
    if fmt not in (1, 2):
        raise ImmParseError(f"picture asset format {fmt} not supported")
    blob, _declared = _read_blob_clamped(r, what="picture image")
    impl.asset_format = AssetFormat(fmt)
    impl.image_bytes = blob


def _read_asset_sound(r: ByteReader, impl: LayerSound) -> None:
    fmt = r.read_uint32()
    if fmt not in (3, 4, 5):
        raise ImmParseError(f"sound asset format {fmt} not supported")
    impl.asset_format = AssetFormat(fmt)
    if fmt == 5:
        impl.num_channels = r.read_uint32()
    blob, _declared = _read_blob_clamped(r, what="sound data")
    impl.audio_bytes = blob


def _read_asset_spawnarea(r: ByteReader, impl: LayerSpawnArea) -> None:
    if impl.version == 0:
        return
    fmt = r.read_uint32()
    if fmt not in (1, 2):
        # legacy file with no thumbnail; no blob present
        impl.thumbnail_format = AssetFormat.NONE
        impl.thumbnail_bytes = None
        return
    blob, _declared = _read_blob_clamped(r, what="spawn area thumbnail")
    impl.thumbnail_format = AssetFormat(fmt)
    impl.thumbnail_bytes = blob


# ---------------------------------------------------------------------------
# main parser


class _Parser:
    def __init__(self, data: bytes, decode: bool = False):
        self.data = data
        self.decode = decode
        self.problems: List[str] = []
        self.chunks: List[Dict[str, Any]] = []
        self.layer_records: List[Dict[str, Any]] = []
        self.restable: List[Dict[str, Any]] = []
        self.asset_summaries: List[Dict[str, Any]] = []
        self.asset_layer_names: List[str] = []
        self._next_layer_id = 0
        self.document: Optional[Sequence] = None
        self.version: Optional[int] = None
        self.category: Optional[Dict[str, int]] = None
        self.coordsys: Optional[Dict[str, int]] = None
        self.performance: Optional[List[int]] = None
        self.background: Optional[Tuple[float, float, float]] = None
        self.initial_spawn_area: Optional[str] = None
        self.resource_chunk: Optional[Tuple[int, int]] = None

    # -- top level -----------------------------------------------------------
    def parse(self) -> None:
        r = ByteReader(self.data)
        first = True
        while r.remaining() > 0:
            off = r.tell()
            try:
                sig = r.read_bytes(8)
                size = r.read_uint64()
            except EOFError:
                self.problems.append(f"truncated chunk header at offset {off}")
                return
            if first:
                if sig != SIG_IMMERSIV:
                    self.problems.append(
                        f"first chunk signature {sig!r} is not Immersiv")
                    return
                first = False
            self.chunks.append({"signature": sig.decode("ascii", "replace"),
                                "offset": off, "size": size})
            payload_start = off + 16
            payload_end = payload_start + size
            if payload_end > len(self.data):
                self.problems.append(
                    f"chunk {sig!r} at {off} truncated: payload {size} bytes "
                    f"exceeds file size {len(self.data)}")
                return
            try:
                self._parse_chunk(sig, payload_start, payload_end)
            except (ImmParseError, EOFError, struct.error, ValueError, zlib.error) as e:
                self.problems.append(f"error parsing chunk {sig!r} at {off}: {e}")
                return
            r.seek(payload_end)
        if self.decode and self.document is not None:
            self._finish_document()

    def _parse_chunk(self, sig: bytes, start: int, end: int) -> None:
        r = ByteReader(self.data, start, end)
        if sig == SIG_IMMERSIV:
            self.version = r.read_uint32()
            if self.version != FILE_VERSION:
                self.problems.append(f"file version {self.version:#010x} "
                                     f"!= {FILE_VERSION:#010x}")
            if r.remaining():
                self.problems.append(f"Immersiv payload has {r.remaining()} extra bytes")
        elif sig == SIG_CATEGORY:
            t = r.read_uint8()
            caps = r.read_uint8()
            r.read_uint16()
            if t > 2:
                self.problems.append(f"category type {t} out of range")
            self.category = {"type": t, "caps": caps}
        elif sig == SIG_COORDSYS:
            units = r.read_uint8()
            axes = r.read_uint8()
            self.coordsys = {"units": units, "axes": axes}
            if units > 1 or axes > 1:
                self.problems.append(f"coordsys values units={units} axes={axes} unknown")
        elif sig == SIG_PERFORMA:
            self.performance = [r.read_uint64() for _ in range(4)]
            if r.remaining():
                self.problems.append(f"Performa payload has {r.remaining()} extra bytes")
        elif sig == SIG_SEQUENCE:
            self.initial_spawn_area = r.read_string()
            self.background = tuple(float(v) for v in r.read_float_array(3))
            if self.decode:
                cat = self.category or {}
                self.document = Sequence(
                    type_=SequenceType(cat.get("type", 0)),
                    background_color=self.background or (0.0, 0.0, 0.0))
                self._parse_layerdes_read(r, None)
            else:
                self._parse_layerdes_inspect(r, None)
            if r.remaining():
                self.problems.append(f"Sequence payload has {r.remaining()} extra bytes")
        elif sig == SIG_RESTABLE:
            num = r.read_uint32()
            for i in range(num):
                layer_id = r.read_uint32()
                offset = r.read_uint64()
                size = r.read_uint64()
                self.restable.append({"index": i, "layer_id": layer_id,
                                      "offset": offset, "size": size})
            if r.remaining():
                self.problems.append(f"Restable payload has {r.remaining()} extra bytes")
        elif sig == SIG_RESOURCE:
            self.resource_chunk = (start, end - start)
            self._parse_assets(r)
            # per-asset readers validate consumption; the shared reader is not
            # advanced by design
            if self.restable:
                last = self.restable[-1]
                if last["offset"] + last["size"] != end:
                    self.problems.append(
                        f"Resource payload not fully covered by assets: last asset "
                        f"ends at {last['offset'] + last['size']}, chunk ends at {end}")
        else:
            self.problems.append(f"unknown top-level chunk {sig!r} at offset {start - 16}")

    # -- layer tree ----------------------------------------------------------
    def _parse_layerdes_inspect(self, r: ByteReader, parent: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        off = r.tell()
        sig = r.read_bytes(8)
        if sig != SIG_LAYERDES:
            raise ImmParseError(f"expected Layerdes chunk at {off}, got {sig!r}")
        size = r.read_uint64()
        end = off + 16 + size
        version = r.read_uint32()
        if version > 1:
            raise ImmParseError(f"layerdes version {version} not supported")
        transform = _read_trans3d(r)
        pivot = _read_trans3d(r) if version >= 1 else Trans3d.identity()
        opacity = r.read_float()
        is_timeline = (r.read_uint8() == 1)
        duration = r.read_uint64()
        max_repeat = r.read_uint32()
        name = r.read_string()
        type_name = r.read_string()
        asset_id = r.read_uint32()

        if type_name not in TYPE_NAME_TO_LAYER_TYPE:
            raise ImmParseError(f"unknown layer type name {type_name!r}")
        lt = TYPE_NAME_TO_LAYER_TYPE[type_name]

        full_name = (parent["full_name"] + "/" + name) if parent else name
        layer_id = self._next_layer_id
        self._next_layer_id += 1

        record: Dict[str, Any] = {
            "name": name, "type_name": type_name, "type": int(lt),
            "asset_id": asset_id if asset_id != ASSET_ID_NONE else None,
            "full_name": full_name, "layer_id": layer_id,
            "transform": _trans3d_to_dict(transform),
            "pivot": _trans3d_to_dict(pivot),
            "opacity": opacity, "is_timeline": is_timeline,
            "duration": duration, "max_repeat_count": max_repeat,
            "timeline": None, "inline": None,
        }
        self.layer_records.append(record)

        keys: List[Dict[str, Any]] = []
        tver = _read_timeline(r, _KeySink(), keys)
        record["timeline"] = {"version": tver, "properties": keys}

        if lt == LayerType.GROUP:
            n = r.read_uint32()
            record["children"] = [self._parse_layerdes_inspect(r, record)
                                  for _ in range(n)]
        else:
            record["children"] = None
            record["inline"] = self._parse_inline(r, lt)
            self.asset_layer_names.append(full_name)
        if r.tell() != end:
            raise ImmParseError(f"layerdes payload not fully consumed "
                                f"({end - r.tell()} bytes left) at {off}")
        return record

    def _parse_layerdes_read(self, r: ByteReader, layer: Optional[Layer]) -> None:
        off = r.tell()
        sig = r.read_bytes(8)
        if sig != SIG_LAYERDES:
            raise ImmParseError(f"expected Layerdes chunk at {off}, got {sig!r}")
        size = r.read_uint64()
        end = off + 16 + size
        version = r.read_uint32()
        if version > 1:
            raise ImmParseError(f"layerdes version {version} not supported")
        transform = _read_trans3d(r)
        pivot = _read_trans3d(r) if version >= 1 else Trans3d.identity()
        opacity = r.read_float()
        is_timeline = (r.read_uint8() == 1)
        duration = r.read_uint64()
        max_repeat = r.read_uint32()
        name = r.read_string()
        type_name = r.read_string()
        asset_id = r.read_uint32()

        if type_name not in TYPE_NAME_TO_LAYER_TYPE:
            raise ImmParseError(f"unknown layer type name {type_name!r}")
        lt = TYPE_NAME_TO_LAYER_TYPE[type_name]

        seq = self.document
        if layer is None:
            layer = seq.root
            layer.transform = transform
            layer.pivot = pivot
            layer.opacity = opacity
            layer.is_timeline = is_timeline
            layer.duration = duration
            layer.max_repeat_count = max_repeat
            layer.name = name
        else:
            # importer creates the layer (assigning the sequential id) before
            # filling it in
            layer = seq.create_layer(layer, lt, name, transform, pivot,
                                     opacity, is_timeline, duration, max_repeat)
        layer._type_name = type_name  # remember legacy name (e.g. Quill.Viewpoint)

        if lt != LayerType.GROUP:
            layer._asset_id = asset_id if asset_id != ASSET_ID_NONE else None
            if layer._asset_id is None:
                self.problems.append(f"layer {layer.full_name()!r} ({type_name}) "
                                     f"has no asset id")

        record = {
            "name": name, "type_name": type_name, "type": int(lt),
            "asset_id": asset_id if asset_id != ASSET_ID_NONE else None,
            "full_name": layer.full_name(), "layer_id": layer.id,
            "transform": _trans3d_to_dict(transform),
            "pivot": _trans3d_to_dict(pivot),
            "opacity": opacity, "is_timeline": is_timeline,
            "duration": duration, "max_repeat_count": max_repeat,
            "timeline": None, "inline": None, "children": None,
        }
        self.layer_records.append(record)

        keys: List[Dict[str, Any]] = []
        tver = _read_timeline(r, layer, keys)
        record["timeline"] = {"version": tver, "properties": keys}

        if lt == LayerType.GROUP:
            n = r.read_uint32()
            for _ in range(n):
                self._parse_layerdes_read(r, layer)
        else:
            record["inline"] = self._parse_inline(r, lt)
            self.asset_layer_names.append(layer.full_name())
        if r.tell() != end:
            raise ImmParseError(f"layerdes payload not fully consumed "
                                f"({end - r.tell()} bytes left) at {off}")

    def _parse_inline(self, r: ByteReader, lt: LayerType) -> Dict[str, Any]:
        if lt == LayerType.PAINT:
            version = r.read_uint32()
            if version > 1:
                raise ImmParseError(f"paint version {version} not supported")
            fps = r.read_uint16()
            r.read_uint16()  # fps denominator, unused
            max_repeat = r.read_uint32()
            num_drawings = r.read_uint32()
            num_frames = r.read_uint32()
            while not is_framerate_allowed(fps) and fps < 511:
                fps += 1
            if num_drawings > 1000000 or num_frames > 1000000:
                raise ImmParseError("paint drawing/frame counts absurd")
            return {"version": version, "fps": fps, "max_repeat_count": max_repeat,
                    "num_drawings": num_drawings, "num_frames": num_frames}
        if lt == LayerType.PICTURE:
            version = r.read_uint32()
            if version != 0:
                raise ImmParseError(f"picture version {version} not supported")
            ptype = r.read_uint16()
            locked = (r.read_uint8() == 1)
            r.read_uint8()
            return {"version": version, "picture_type": ptype,
                    "is_viewer_locked": locked}
        if lt == LayerType.SOUND:
            version = r.read_uint32()
            if version == 0:
                r.read_float()  # duration (unused)
                gain = r.read_float()
                amin = r.read_float()
                amax = r.read_float()
                atype = r.read_uint8()
                looping = (r.read_uint8() == 1)
                stype = r.read_uint8()
                r.read_uint8()  # isPlaying (unused)
                return {"version": version, "gain": gain,
                        "attenuation": [atype, amin, amax], "is_looping": looping,
                        "spatial_type": stype, "modifier": {"type": 0}}
            if version == 1:
                stype = r.read_uint8()
                r.read_float()  # reserved duration
                gain = r.read_float()
                looping = (r.read_uint8() == 1)
                r.read_uint8()  # isPlaying (unused)
                atype = r.read_uint8()
                amin = r.read_float()
                amax = r.read_float()
                mtype = r.read_uint8()
                modifier: Dict[str, Any] = {"type": mtype}
                if mtype == 1:
                    modifier["cone"] = [float(v) for v in r.read_float_array(3)]
                elif mtype == 2:
                    modifier["frus"] = [float(v) for v in r.read_float_array(4)]
                return {"version": version, "spatial_type": stype, "gain": gain,
                        "is_looping": looping, "attenuation": [atype, amin, amax],
                        "modifier": modifier}
            raise ImmParseError(f"sound version {version} not supported")
        if lt == LayerType.SPAWNAREA:
            version = r.read_uint32()
            if version > 2:
                raise ImmParseError(f"spawnarea version {version} not supported")
            if version == 0:
                return {"version": 0, "volume_type": 0, "sphere": [0.0, 1.0, 0.0, 2.0],
                        "translate": [False, False, False], "tracking": 1,
                        "has_screenshot": False}
            r.read_uint8()
            r.read_uint8()
            r.read_uint8()
            vtype = r.read_uint8()
            if vtype == 0:
                sph = [float(v) for v in r.read_float_array(4)]
                entry = {"version": version, "volume_type": 0, "sphere": sph}
            elif vtype == 1:
                box = [float(v) for v in r.read_float_array(6)]
                entry = {"version": version, "volume_type": 1, "box": box}
            else:
                raise ImmParseError(f"spawn area volume type {vtype} unknown")
            flags = r.read_uint32()
            entry["translate"] = [bool(flags & 1), bool(flags & 2), bool(flags & 4)]
            has_ss = r.read_uint8()
            r.read_uint8()
            floor_level = r.read_uint8()
            entry["has_screenshot"] = (has_ss != 0)
            entry["tracking"] = (0 if floor_level else 1)
            return entry
        raise ImmParseError(f"no inline parser for layer type {lt}")

    # -- assets --------------------------------------------------------------
    def _parse_assets(self, r: ByteReader) -> None:
        res_start, res_size = self.resource_chunk
        res_end = res_start + res_size
        if len(self.restable) != len(self.asset_layer_names):
            self.problems.append(
                f"asset table has {len(self.restable)} rows but "
                f"{len(self.asset_layer_names)} non-group layers were found")
        for entry in self.restable:
            offset, size = entry["offset"], entry["size"]
            # the inline assetID indexes the restable rows; legacy files may
            # order row layerIDs differently from pre-order creation
            asset_id_to_rec = {lr.get("asset_id"): lr for lr in self.layer_records
                               if lr.get("asset_id") is not None
                               and lr["type"] != int(LayerType.GROUP)}
            rec = asset_id_to_rec.get(entry["index"])
            name = rec["full_name"] if rec else (
                self.asset_layer_names[entry["index"]]
                if entry["index"] < len(self.asset_layer_names) else "?")
            if offset < res_start or offset + size > res_end:
                self.problems.append(
                    f"asset {entry['index']} ({name}) offset {offset} size {size} "
                    f"outside Resource chunk [{res_start}, {res_end})")
                continue
            if offset + size > len(self.data):
                self.problems.append(
                    f"asset {entry['index']} ({name}) extends past end of file")
                continue
            summary: Dict[str, Any] = {"index": entry["index"], "layer": name,
                                       "offset": offset, "size": size}
            ltype = rec["type"] if rec else None
            summary["type"] = ltype
            ar = ByteReader(self.data, offset, offset + size)
            try:
                if ltype == int(LayerType.PAINT):
                    self._inspect_paint_asset(ar, rec["inline"], summary)
                elif ltype == int(LayerType.PICTURE):
                    summary["format"] = ar.read_uint32()
                    blob, declared = _read_blob_clamped(ar, what="picture image")
                    summary["blob_len"] = declared
                    if declared > len(blob):
                        summary["blob_len_stored"] = len(blob)
                elif ltype == int(LayerType.SOUND):
                    fmt = ar.read_uint32()
                    summary["format"] = fmt
                    if fmt == 5:
                        summary["num_channels"] = ar.read_uint32()
                    blob, declared = _read_blob_clamped(ar, what="sound data")
                    summary["blob_len"] = declared
                    if declared > len(blob):
                        summary["blob_len_stored"] = len(blob)
                elif ltype == int(LayerType.SPAWNAREA):
                    fmt = ar.read_uint32()
                    summary["format"] = fmt
                    if fmt in (1, 2):
                        blob, declared = _read_blob_clamped(ar, what="thumbnail")
                        summary["blob_len"] = declared
                        if declared > len(blob):
                            summary["blob_len_stored"] = len(blob)
                else:
                    summary["error"] = "unknown layer type for asset"
            except (ImmParseError, EOFError, struct.error, zlib.error) as e:
                summary["error"] = str(e)
                self.problems.append(f"asset {entry['index']} ({name}): {e}")
            self.asset_summaries.append(summary)

    def _inspect_paint_asset(self, r: ByteReader, inline: Dict[str, Any],
                             summary: Dict[str, Any]) -> None:
        version = inline["version"]
        nf = inline["num_frames"]
        nd = inline["num_drawings"]
        frames = r.read_uint32_array(nf)
        bad = [f for f in frames if f >= nd]
        if bad:
            raise ImmParseError(f"frame->drawing map has out-of-range drawing ids "
                                f"{bad[:4]}")
        summary["frames"] = list(frames)
        summary["drawings"] = []
        streams_spec = _PAINT_STREAMS_V1 if version == 1 else _PAINT_STREAMS_V0
        for did in range(nd):
            off = r.tell()
            ne = r.read_uint32()
            dentry: Dict[str, Any] = {"drawing": did, "num_elements": ne,
                                      "offset_in_asset": off}
            if ne > 0:
                tp = r.read_uint32()
                biggest = r.read_float()
                ct = r.read_uint32()
                if ct != 1:
                    raise ImmParseError(f"drawing {did} compression type {ct} != 1")
                desc = tuple(r.read_uint8() for _ in range(16))
                exp = _PAINT_DESCRIPTORS_V1 if version == 1 else _PAINT_DESCRIPTORS_V0
                if desc != exp:
                    raise ImmParseError(f"drawing {did} descriptor bytes {desc} "
                                        f"!= expected {exp}")
                dentry["tot_points"] = tp
                dentry["biggest_stroke"] = biggest
                dentry["stream_bytes"] = []
                for (ch, bits, per) in streams_spec:
                    nb = r.read_uint32()
                    dentry["stream_bytes"].append(nb)
                    r.seek(r.tell() + nb)
            summary["drawings"].append(dentry)
        if r.remaining():
            self.problems.append(
                f"paint asset for {summary['layer']!r} has {r.remaining()} "
                f"trailing bytes")

    # -- document assembly (decode mode) -------------------------------------
    def _finish_document(self) -> None:
        seq = self.document
        # assets
        by_layer_id = {lr.get("layer_id"): lr for lr in self.layer_records
                       if "layer_id" in lr}
        for layer in seq.all_layers():
            if layer.type == LayerType.GROUP:
                continue
            asset_id = getattr(layer, "_asset_id", None)
            if asset_id is None:
                continue
            if asset_id >= len(self.restable):
                self.problems.append(f"layer {layer.full_name()!r} asset id "
                                     f"{asset_id} out of range")
                continue
            entry = self.restable[asset_id]
            blob = self.data[entry["offset"]:entry["offset"] + entry["size"]]
            inline = by_layer_id[layer.id]["inline"]
            try:
                if layer.type == LayerType.PAINT:
                    impl = LayerPaint(version=inline["version"], fps_num=inline["fps"],
                                      fps_den=1,
                                      max_repeat_count=inline["max_repeat_count"])
                    # pre-size like LayerPaintStatic::Init(numDrawings, numFrames, ...)
                    impl.drawings = [Drawing() for _ in range(inline["num_drawings"])]
                    impl.frame_to_drawing = [0] * inline["num_frames"]
                    coll: List[Dict[str, Any]] = []
                    _load_paint_asset(blob, impl, self.problems, coll)
                    layer.impl = impl
                    summary = next((s for s in self.asset_summaries
                                    if s["index"] == asset_id), None)
                    if summary is not None:
                        summary["decoded"] = coll
                elif layer.type == LayerType.PICTURE:
                    _apply_inline(layer.impl, inline, layer.type)
                    _read_asset_picture(ByteReader(blob), layer.impl)
                elif layer.type == LayerType.SOUND:
                    _apply_inline(layer.impl, inline, layer.type)
                    _read_asset_sound(ByteReader(blob), layer.impl)
                elif layer.type == LayerType.SPAWNAREA:
                    _apply_inline(layer.impl, inline, layer.type)
                    _read_asset_spawnarea(ByteReader(blob), layer.impl)
            except (ImmParseError, EOFError, struct.error, zlib.error,
                    ValueError, KeyError, IndexError) as e:
                self.problems.append(f"asset {asset_id} for layer "
                                     f"{layer.full_name()!r}: {e}")
        # initial spawn area
        if self.initial_spawn_area:
            la = seq.find_layer_by_full_name(self.initial_spawn_area)
            if la is not None and la.type == LayerType.SPAWNAREA:
                if la.impl is not None and la.impl.version >= 1:
                    seq.set_initial_spawn_area(la)
        # Note: the exact layerID-vs-inline-assetID correspondence is only
        # guaranteed for files written by this exporter; legacy Quill files
        # order their ids differently (sample1.imm even references a layerID
        # one past its layer count), and the C++ reader never uses the row's
        # layerID, so no check is performed here.

    # -- report --------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_size": len(self.data),
            "chunks": self.chunks,
            "version": self.version,
            "category": self.category,
            "coordsys": self.coordsys,
            "performance": self.performance,
            "background": list(self.background) if self.background else None,
            "initial_spawn_area": self.initial_spawn_area,
            "restable": self.restable,
            "resource": ({"offset": self.resource_chunk[0], "size": self.resource_chunk[1]}
                         if self.resource_chunk else None),
            "layers": self.layer_records,
            "assets": self.asset_summaries,
            "problems": self.problems,
        }


# ---------------------------------------------------------------------------
# public API


def inspect_bytes(data: bytes) -> Dict[str, Any]:
    """Lightweight structural parse (no paint point decoding)."""
    p = _Parser(data, decode=False)
    p.parse()
    return p.to_dict()


def read_bytes(data: bytes) -> Sequence:
    """Full parse into a document model (paint included)."""
    p = _Parser(data, decode=True)
    p.parse()
    if p.problems:
        raise ImmParseError("failed to parse: " + "; ".join(p.problems[:5]))
    return p.document


def read_file(path: str) -> Sequence:
    with open(path, "rb") as f:
        return read_bytes(f.read())


def validate_bytes(data: bytes) -> List[str]:
    """Full decode + structural validation; returns problem strings
    (empty list == valid)."""
    p = _Parser(data, decode=True)
    p.parse()
    # trailing bytes check: the last chunk must end at EOF
    if p.chunks:
        last = p.chunks[-1]
        end = last["offset"] + 16 + last["size"]
        if end != len(data):
            p.problems.append(f"trailing bytes after last chunk ({len(data) - end} bytes)")
    seen = set()
    out = []
    for pr in p.problems:
        if pr not in seen:
            seen.add(pr)
            out.append(pr)
    return out
